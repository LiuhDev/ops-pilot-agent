import json
import sys
import time
import uuid
from typing import Any, Literal

from mcp import ClientSession, StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

from ops_pilot.config import settings
from ops_pilot.tools.industrial_tools import TOOL_RISK_REGISTRY, ToolCallRecord, execute_tool
from ops_pilot.tools.mes_client import MesHttpClient
from ops_pilot.tools.security import validate_tool_args


async def _call_mes_http(
    tool_name: str,
    args: dict[str, Any],
    *,
    idempotency_key: str | None = None,
    mes_client: MesHttpClient | None = None,
) -> dict[str, Any]:
    idem_key = idempotency_key or f"op-{uuid.uuid4().hex[:8]}"
    client = mes_client or MesHttpClient()
    match tool_name:
        case "query_scada_metrics":
            return await client.query_scada_metrics(args.get("device_model"))
        case "read_plc_channel":
            return await client.read_plc_channel(
                args.get("plc_model", "PLC-S7-1500"), args.get("channel", "AI-02")
            )
        case "list_active_alerts":
            return await client.list_active_alerts(args.get("device_model"))
        case "create_work_order":
            return await client.create_work_order(
                device_model=args["device_model"],
                priority=args["priority"],
                summary=args["summary"],
                action_plan=args["action_plan"],
                idempotency_key=idem_key,
            )
        case "switch_backup_pump":
            return await client.switch_backup_pump(
                device_model=args["device_model"],
                target_pump=args["target_pump"],
                reason=args["reason"],
                idempotency_key=idem_key,
            )
        case _:
            raise KeyError(f"Unknown tool: {tool_name}")


def _parse_mcp_result(tool_name: str, res: Any) -> dict[str, Any]:
    if getattr(res, "is_error", False):
        raise RuntimeError(f"{tool_name}工具执行错误")
    if isinstance(res.structured_content, dict):
        return res.structured_content
    if res.content and hasattr(res.content[0], "text"):
        return json.loads(res.content[0].text)
    return {}


async def _call_mcp_stdio(
    tool_name: str,
    args: dict[str, Any],
    *,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    idem_key = idempotency_key or f"op-{uuid.uuid4().hex[:8]}"
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "ops_pilot.mcp.industrial_server"],
        env={"MES_BASE_URL": settings.mes_base_url, "MES_API_KEY": settings.mes_api_key},
    )
    call_args = dict(args)
    risk_level = TOOL_RISK_REGISTRY[tool_name]
    if risk_level == "high_risk_write":
        call_args["idempotency_key"] = idem_key
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        res = await session.call_tool(tool_name, arguments=call_args)
        return _parse_mcp_result(tool_name, res)


async def _call_mcp_http(
    tool_name: str,
    args: dict[str, Any],
    *,
    idempotency_key: str | None = None,
    server_url: str | None = None,
) -> dict[str, Any]:
    idem_key = idempotency_key or f"op-{uuid.uuid4().hex[:8]}"
    call_args = dict(args)
    if TOOL_RISK_REGISTRY[tool_name] == "high_risk_write":
        call_args["idempotency_key"] = idem_key
    url = server_url or settings.mcp_server_url
    async with streamable_http_client(url) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        res = await session.call_tool(tool_name, arguments=call_args)
        return _parse_mcp_result(tool_name, res)


async def aexecute_tool(
    tool_name: str,
    args: dict[str, Any],
    *,
    approved: bool = False,
    idempotency_key: str | None = None,
    backend: Literal["local", "mes_http", "mcp_stdio", "mcp_http"] | None = None,
    mes_client: MesHttpClient | None = None,
    mcp_server_url: str | None = None,
) -> tuple[dict[str, Any], ToolCallRecord]:

    # 风险注册表 & 物理审批拦截
    if tool_name not in TOOL_RISK_REGISTRY:
        raise KeyError(f"Unknown tool: {tool_name}")
    risk_level = TOOL_RISK_REGISTRY[tool_name]
    if risk_level == "high_risk_write" and not approved:
        raise PermissionError("高危读写操作权限不足")

    # Python 侧前置防注入校验
    validate_tool_args(tool_name, args)

    # 计算实际后端 & 计时分发
    target_backend = backend or settings.tool_backend
    t0 = time.perf_counter()
    match target_backend:
        case "local":
            return execute_tool(tool_name=tool_name, args=args, approved=approved)
        case "mes_http":
            result = await _call_mes_http(
                tool_name, args, idempotency_key=idempotency_key, mes_client=mes_client
            )
        case "mcp_stdio":
            result = await _call_mcp_stdio(tool_name, args, idempotency_key=idempotency_key)
        case "mcp_http":
            result = await _call_mcp_http(
                tool_name, args, idempotency_key=idempotency_key, server_url=mcp_server_url
            )
        case _:
            raise ValueError(f"Unsupported tool_backend: {target_backend}")
    latency_ms = int((time.perf_counter() - t0) * 1000)
    return (
        result,
        ToolCallRecord(
            tool_name=tool_name,
            risk_level=risk_level,
            args=args,
            status="success",
            summary=f"[{target_backend}] {tool_name} 执行成功，返回 {len(result)} 个字段",
            latency_ms=latency_ms,
        ),
    )
