import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from ops_pilot.graph.ops_pilot_graph import action_executor_node
from ops_pilot.graph.state import make_initial_ops_state
from ops_pilot.mcp.industrial_server import create_industrial_mcp_server
from ops_pilot.tools.gateway import _parse_mcp_result, aexecute_tool
from ops_pilot.tools.industrial_tools import ToolCallRecord
from ops_pilot.tools.mes_client import MesHttpClient
from ops_pilot.tools.security import validate_readonly_sql, validate_tool_args


def test_validate_tool_args_allows_valid_and_blocks_injections() -> None:
    # 正常工业参数（含正常斜杠 L/min、P1/P2 等）必须全部放行
    validate_tool_args("query_scada_metrics", {"device_model": "mtr-300"})
    validate_tool_args("list_active_alerts", {"device_model": None})
    validate_tool_args(
        "create_work_order",
        {
            "device_model": "VFD-800",
            "priority": "P2",
            "summary": "VFD-800 流量 6.8 L/min 告警，P1/P2 夜班更换制动电阻",
            "action_plan": "停机更换制动电阻并复测直流母线电压（800V 阈值）",
        },
    )

    # 各类非法/注入载荷必须抛 ValueError
    with pytest.raises(ValueError):
        validate_tool_args("query_scada_metrics", {"device_model": "MTR-300; DROP TABLE x"})
    with pytest.raises(ValueError):
        validate_tool_args("read_plc_channel", {"plc_model": "PLC-S7-1500", "channel": "../AI-02"})
    with pytest.raises(ValueError):
        validate_tool_args("create_work_order", {"device_model": "VFD-800", "priority": "P9"})
    with pytest.raises(ValueError):
        validate_tool_args(
            "create_work_order",
            {
                "device_model": "VFD-800",
                "priority": "P1",
                "summary": "正常标题; DROP TABLE mes_work_orders",
                "action_plan": "ok",
            },
        )
    with pytest.raises(ValueError):
        validate_tool_args(
            "switch_backup_pump",
            {
                "device_model": "MTR-300",
                "target_pump": "PMP-900",
                "reason": "执行 $(rm -rf /)",
            },
        )
    with pytest.raises(ValueError):
        validate_tool_args(
            "switch_backup_pump",
            {
                "device_model": "MTR-300",
                "target_pump": "PMP-900",
                "reason": "读取 ../secrets.env",
            },
        )


def test_validate_readonly_sql_allows_select_and_blocks_writes() -> None:
    validate_readonly_sql("SELECT device_model, status FROM mes_work_orders LIMIT 10;")
    validate_readonly_sql(
        "WITH recent AS (SELECT * FROM mes_work_orders) SELECT count(*) FROM recent"
    )

    with pytest.raises(ValueError):
        validate_readonly_sql("   ")
    with pytest.raises(ValueError):
        validate_readonly_sql("DELETE FROM mes_work_orders WHERE id = 1")
    with pytest.raises(ValueError):
        validate_readonly_sql("SELECT 1; DROP TABLE mes_work_orders")
    with pytest.raises(ValueError):
        # PostgreSQL CTE 隐蔽写攻击
        validate_readonly_sql(
            "WITH del AS (DELETE FROM mes_work_orders RETURNING *) SELECT * FROM del"
        )


@pytest.mark.asyncio
async def test_mes_http_client_sends_auth_and_idempotency_headers() -> None:
    captured: list[tuple[str, str, dict[str, str], dict[str, Any] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        captured.append(
            (request.method, str(request.url), dict(request.headers), body),
        )
        if request.headers.get("x-mes-api-key") != "secret-key":
            return httpx.Response(401, json={"error": "UNAUTHORIZED"})
        if request.url.path.endswith("/work-orders"):
            return httpx.Response(
                200,
                json={
                    "work_order_id": "WO-123456",
                    "status": "CREATED",
                    "idempotent_replay": False,
                },
            )
        return httpx.Response(200, json={"found": True, "device_model": "MTR-300"})

    transport = httpx.MockTransport(handler)
    client = MesHttpClient(
        base_url="http://mes.local",
        api_key="secret-key",
        transport=transport,
    )

    scada = await client.query_scada_metrics("mtr-300")
    assert scada["found"] is True
    assert captured[-1][1] == "http://mes.local/api/mes/v1/scada/MTR-300"
    assert captured[-1][2]["x-mes-api-key"] == "secret-key"

    wo = await client.create_work_order(
        device_model="vfd-800",
        priority="p2",
        summary="夜班检修",
        action_plan="更换制动电阻",
        idempotency_key="thr-99:action_executor",
    )
    assert wo["work_order_id"] == "WO-123456"
    assert captured[-1][2]["idempotency-key"] == "thr-99:action_executor"
    assert captured[-1][3] is not None
    assert captured[-1][3]["device_model"] == "VFD-800"
    assert captured[-1][3]["priority"] == "P2"

    # 错误 API Key 必须触发 raise_for_status() 抛异常
    bad_client = MesHttpClient(base_url="http://mes.local", api_key="wrong", transport=transport)
    with pytest.raises(httpx.HTTPStatusError):
        await bad_client.query_scada_metrics("MTR-300")


def test_industrial_mcp_server_registers_all_five_tools() -> None:
    server = create_industrial_mcp_server(mes_client=MesHttpClient(base_url="http://mes.local"))
    tool_names = {t.name for t in server._tool_manager.list_tools()}
    assert tool_names == {
        "query_scada_metrics",
        "read_plc_channel",
        "list_active_alerts",
        "create_work_order",
        "switch_backup_pump",
    }


@pytest.mark.asyncio
async def test_aexecute_tool_security_approval_and_dual_backends() -> None:
    # 1. 未经人工审批调用高危写操作 -> 物理 PermissionError 拦截
    with pytest.raises(PermissionError):
        await aexecute_tool(
            "create_work_order",
            {
                "device_model": "VFD-800",
                "priority": "P1",
                "summary": "test",
                "action_plan": "test",
            },
            approved=False,
            backend="local",
        )

    # 2. 注入参数在发网络前即被 ValueError 拦截（不会触发 HTTP 请求）
    called = False

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    client = MesHttpClient(
        base_url="http://mes.local",
        api_key="k",
        transport=httpx.MockTransport(fail_if_called),
    )
    with pytest.raises(ValueError):
        await aexecute_tool(
            "query_scada_metrics",
            {"device_model": "MTR-300;DROP"},
            backend="mes_http",
            mes_client=client,
        )
    assert called is False

    # 3. local 后端返回 (dict, ToolCallRecord)
    local_res, local_rec = await aexecute_tool(
        "query_scada_metrics", {"device_model": "MTR-300"}, backend="local"
    )
    assert local_res["found"] is True
    assert isinstance(local_rec, ToolCallRecord)

    # 4. mes_http 后端透传 Idempotency-Key 并返回标准审计记录
    seen_idem: list[str] = []

    def mes_handler(request: httpx.Request) -> httpx.Response:
        seen_idem.append(request.headers.get("idempotency-key", ""))
        return httpx.Response(
            200,
            json={"command_id": "CMD-AA1122", "status": "SWITCHED", "idempotent_replay": False},
        )

    mes_client = MesHttpClient(
        base_url="http://mes.local",
        api_key="k",
        transport=httpx.MockTransport(mes_handler),
    )
    res, rec = await aexecute_tool(
        "switch_backup_pump",
        {"device_model": "MTR-300", "target_pump": "PMP-900", "reason": "流量偏低切换备用泵"},
        approved=True,
        idempotency_key="thr-pump-77:action_executor",
        backend="mes_http",
        mes_client=mes_client,
    )
    assert res["command_id"] == "CMD-AA1122"
    assert seen_idem == ["thr-pump-77:action_executor"]
    assert "[mes_http]" in rec.summary


@pytest.mark.asyncio
async def test_action_executor_node_forwards_deterministic_idempotency_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_keys: list[str | None] = []

    async def fake_aexecute_tool(
        tool_name: str,
        args: dict[str, Any],
        *,
        approved: bool = False,
        idempotency_key: str | None = None,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], ToolCallRecord]:
        captured_keys.append(idempotency_key)
        return (
            {"work_order_id": "WO-999999", "status": "CREATED"},
            ToolCallRecord(
                tool_name=tool_name,
                risk_level="high_risk_write",
                args=args,
                status="success",
                summary="ok",
                latency_ms=1,
            ),
        )

    monkeypatch.setattr("ops_pilot.graph.ops_pilot_graph.aexecute_tool", fake_aexecute_tool)

    state = make_initial_ops_state("VFD-800 跳闸")
    state["approval_status"] = "approved"
    state["proposed_action"] = {
        "tool_name": "create_work_order",
        "risk_level": "high_risk_write",
        "args": {
            "device_model": "VFD-800",
            "priority": "P2",
            "summary": "检修",
            "action_plan": "更换制动电阻",
        },
    }

    out = await action_executor_node(state, config={"configurable": {"thread_id": "thr-hitl-42"}})
    assert captured_keys == ["thr-hitl-42:action_executor"]
    assert "WO-999999" in out["execution_result"]


def test_parse_mcp_result_handles_structured_text_and_error() -> None:
    structured = SimpleNamespace(is_error=False, structured_content={"found": True}, content=[])
    assert _parse_mcp_result("query_scada_metrics", structured) == {"found": True}

    text_only = SimpleNamespace(
        is_error=False,
        structured_content=None,
        content=[SimpleNamespace(text='{"count": 2}')],
    )
    assert _parse_mcp_result("list_active_alerts", text_only) == {"count": 2}

    errored = SimpleNamespace(is_error=True, structured_content=None, content=[])
    with pytest.raises(RuntimeError):
        _parse_mcp_result("query_scada_metrics", errored)


@pytest.mark.asyncio
async def test_aexecute_tool_routes_mcp_http_and_passes_url_and_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, dict[str, Any], str | None, str | None]] = []

    async def fake_call_mcp_http(
        tool_name: str,
        args: dict[str, Any],
        *,
        idempotency_key: str | None = None,
        server_url: str | None = None,
    ) -> dict[str, Any]:
        seen.append((tool_name, args, idempotency_key, server_url))
        return {"work_order_id": "WO-MCP888", "status": "CREATED", "idempotent_replay": False}

    monkeypatch.setattr("ops_pilot.tools.gateway._call_mcp_http", fake_call_mcp_http)

    res, rec = await aexecute_tool(
        "create_work_order",
        {
            "device_model": "VFD-800",
            "priority": "P2",
            "summary": "Streamable HTTP MCP 测试",
            "action_plan": "更换制动电阻",
        },
        approved=True,
        idempotency_key="thr-mcp-88:action_executor",
        backend="mcp_http",
        mcp_server_url="http://ops-mcp-gateway:8082/mcp",
    )
    assert res["work_order_id"] == "WO-MCP888"
    assert "[mcp_http]" in rec.summary
    assert seen[0][0] == "create_work_order"
    assert seen[0][2] == "thr-mcp-88:action_executor"
    assert seen[0][3] == "http://ops-mcp-gateway:8082/mcp"
