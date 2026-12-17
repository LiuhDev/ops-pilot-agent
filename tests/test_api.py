import asyncio
import json
from collections.abc import AsyncGenerator
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from ops_pilot.api.app import create_app
from ops_pilot.graph.ops_pilot_graph import build_ops_pilot_graph
from ops_pilot.rag.agentic_rag import AgenticRAGResponse


class _FakeRAGService:
    def __init__(self, response: AgenticRAGResponse) -> None:
        self._response = response

    async def ask(self, query: str, **kwargs: Any) -> AgenticRAGResponse:
        return self._response


class _FakeLLMClient:
    def __init__(
        self, reply: str = "联合诊断：VFD-800 制动电阻开路导致 818V 跳闸 [inc-2026-005]。"
    ) -> None:
        async def _create(**kwargs: Any) -> Any:
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=reply))]
            )

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=_create))


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    """将 text/event-stream 响应文本解析为 (event_name, json_dict) 列表。"""
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_str = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_str = line[len("data:") :].strip()
        if event_name and data_str:
            events.append((event_name, json.loads(data_str)))
    return events


def _build_test_app(rag_resp: AgenticRAGResponse) -> Any:
    graph = build_ops_pilot_graph(
        rag_service=_FakeRAGService(rag_resp),
        llm_client=_FakeLLMClient(),
        checkpointer=InMemorySaver(),
    )
    return create_app(graph=graph)


@pytest.mark.asyncio
async def test_health_endpoint() -> None:
    app = _build_test_app(AgenticRAGResponse(answer="ok", citations=["doc-1"]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_diagnose_stream_qa_only_sse_and_headers() -> None:
    """纯问答流式输出 session -> node_update -> done，且带 X-Accel-Buffering: no"""
    app = _build_test_app(
        AgenticRAGResponse(
            answer="电流小于 3.6mA 说明断线 [manual-plc-s7-1500]。",
            top_score=0.98,
            citations=["manual-plc-s7-1500"],
        )
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/diagnose/stream",
            json={"query": "4~20mA 回路小于多少毫安判定传感器断线？", "thread_id": "qa-api-1"},
        )

    assert resp.status_code == 200
    assert resp.headers.get("x-accel-buffering") == "no"
    assert "text/event-stream" in resp.headers.get("content-type", "")

    events = _parse_sse(resp.text)
    event_names = [name for name, _ in events]
    assert event_names[0] == "session"
    assert "node_update" in event_names
    assert "approval_required" not in event_names
    assert event_names[-1] == "done"
    assert events[-1][1]["citations"] == ["manual-plc-s7-1500"]


@pytest.mark.asyncio
async def test_full_hitl_stream_status_resume_and_409_idempotency() -> None:
    """完整 API 闭环：/stream 挂起 -> GET /{thread_id} 还原审批单 -> /resume 改参数放行 -> 重复提交返回 409"""
    app = _build_test_app(
        AgenticRAGResponse(
            answer="VFD-800 急减速冲到 818V 为制动电阻开路 [inc-2026-005]。",
            top_score=0.97,
            citations=["inc-2026-005"],
        )
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. 启动高危排障流，预期停在 approval_required
        stream_resp = await client.post(
            "/api/v1/diagnose/stream",
            json={
                "query": "2号车间 VFD-800 主轴急减速冲到 818V 跳闸怎么排查？",
                "thread_id": "hitl-api-1",
            },
        )
        assert stream_resp.status_code == 200
        events = _parse_sse(stream_resp.text)
        assert events[-1][0] == "approval_required"
        assert events[-1][1]["payload"]["proposed_action"]["tool_name"] == "create_work_order"

        # 2. 模拟刷新页面：GET /{thread_id} 还原挂起审批单
        status_resp = await client.get("/api/v1/diagnose/hitl-api-1")
        assert status_resp.status_code == 200
        status_data = status_resp.json()
        assert status_data["status"] == "waiting_approval"
        assert status_data["next_nodes"] == ["human_approval"]
        assert status_data["pending_approval"]["proposed_action"]["args"]["priority"] == "P1"

        # 3. 人工审批（edited 修改为 P2）恢复流式执行
        resume_resp = await client.post(
            "/api/v1/diagnose/resume",
            json={
                "thread_id": "hitl-api-1",
                "decision": "edited",
                "edited_args": {"priority": "P2"},
                "reviewer_note": "夜班停机检修",
            },
        )
        assert resume_resp.status_code == 200
        resume_events = _parse_sse(resume_resp.text)
        assert resume_events[-1][0] == "done"
        done_data = resume_events[-1][1]
        assert done_data["approval_status"] == "approved"
        assert "'priority': 'P2'" in done_data["execution_result"]
        assert "WO-" in done_data["execution_result"]

        # 4. 幂等防重提交：工单完成后手抖再次点审批 -> 必须拦截返回 409 Conflict！
        dup_resp = await client.post(
            "/api/v1/diagnose/resume",
            json={"thread_id": "hitl-api-1", "decision": "approved"},
        )
        assert dup_resp.status_code == 409


@pytest.mark.asyncio
async def test_unknown_thread_returns_404() -> None:
    app = _build_test_app(AgenticRAGResponse(answer="ok", citations=[]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.get("/api/v1/diagnose/not-exist-999")
        r2 = await client.post(
            "/api/v1/diagnose/resume",
            json={"thread_id": "not-exist-999", "decision": "approved"},
        )
    assert r1.status_code == 404
    assert r2.status_code == 404


@pytest.mark.asyncio
async def test_root_serves_web_console_html() -> None:
    """GET / 同源托管 OpsPilot Web 演示控制台 HTML"""
    app = _build_test_app(AgenticRAGResponse(answer="ok", citations=[]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "OpsPilot-Agent" in resp.text


@pytest.mark.asyncio
async def test_concurrent_resume_double_click_returns_409() -> None:
    """模拟前端 10ms 并发连点两次 /resume：仅 1 次成功，另 1 次被并发锁拦截返 409"""

    class _SlowResumeGraph:
        def __init__(self) -> None:
            self.resumed_count = 0

        async def aget_state(self, config: dict[str, Any]) -> Any:
            return SimpleNamespace(
                values={"device_model": "VFD-800", "approval_status": "approved"},
                next=("human_approval",) if self.resumed_count == 0 else (),
                tasks=(),
            )

        async def astream(
            self, input_obj: Any, config: dict[str, Any], stream_mode: str = "updates"
        ) -> AsyncGenerator[dict[str, Any], None]:
            self.resumed_count += 1
            await asyncio.sleep(0.15)
            yield {"action_executor": {"execution_result": "WO-LOCK01 CREATED"}}

    slow_graph = _SlowResumeGraph()
    app = create_app(graph=slow_graph)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {"thread_id": "race-01", "decision": "approved"}
        r1, r2 = await asyncio.gather(
            client.post("/api/v1/diagnose/resume", json=payload),
            client.post("/api/v1/diagnose/resume", json=payload),
        )

    statuses = sorted([r1.status_code, r2.status_code])
    assert statuses == [200, 409]
    assert slow_graph.resumed_count == 1
