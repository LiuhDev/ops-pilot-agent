import asyncio
import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from ops_pilot.api.app import create_app
from ops_pilot.graph.ops_pilot_graph import build_ops_pilot_graph
from ops_pilot.memory.long_term import ConsolidationResult, MemoryRecord, MemoryType
from ops_pilot.memory.sidecar import AsyncMemorySidecar
from ops_pilot.rag.agentic_rag import AgenticRAGResponse


class _FakeLLMClient:
    def __init__(self, reply_json: str = '{"facts": []}', exc: Exception | None = None) -> None:
        self.reply_json = reply_json
        self.exc = exc
        self.calls = 0

        async def _create(**kwargs: Any) -> Any:
            self.calls += 1
            if self.exc is not None:
                raise self.exc
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply_json))]
            )

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=_create))


class _ConcurrencyTrackingMemoryManager:
    """记录同 namespace / 跨 namespace 并发度，验证分区串行锁正确性。"""

    def __init__(self, delay_s: float = 0.05) -> None:
        self._delay_s = delay_s
        self.saved: list[tuple[str, str, MemoryType]] = []
        self._in_flight_by_ns: dict[str, int] = {}
        self.max_in_flight_by_ns: dict[str, int] = {}
        self._global_in_flight = 0
        self.max_global_in_flight = 0

    async def consolidate_and_save(
        self,
        namespace: str,
        candidate_fact: str,
        memory_type: MemoryType = "semantic",
        top_k_similar: int = 5,
    ) -> ConsolidationResult:
        self._in_flight_by_ns[namespace] = self._in_flight_by_ns.get(namespace, 0) + 1
        self.max_in_flight_by_ns[namespace] = max(
            self.max_in_flight_by_ns.get(namespace, 0),
            self._in_flight_by_ns[namespace],
        )
        self._global_in_flight += 1
        self.max_global_in_flight = max(self.max_global_in_flight, self._global_in_flight)

        try:
            await asyncio.sleep(self._delay_s)
            self.saved.append((namespace, candidate_fact, memory_type))
            return ConsolidationResult(
                action="ADD",
                memory_id=len(self.saved),
                content=candidate_fact,
                reason="saved",
            )
        finally:
            self._in_flight_by_ns[namespace] -= 1
            self._global_in_flight -= 1


@pytest.mark.asyncio
async def test_static_qa_extracts_empty_and_skips_memory_write() -> None:
    """纯静态知识问答提取空列表，0 次记忆写入"""
    mgr = _ConcurrencyTrackingMemoryManager(delay_s=0.0)
    llm = _FakeLLMClient(reply_json='{"facts": []}')
    sidecar = AsyncMemorySidecar(memory_manager=mgr, llm_client=llm)  # type: ignore[arg-type]

    sidecar.enqueue_turn(
        namespace="demo_workshop_3",
        query="4~20mA 断线电流小于多少毫安？",
        report="小于 3.6mA 判定为断线 [manual-plc-s7-1500]。",
    )
    await sidecar.drain(timeout=2.0)

    assert mgr.saved == []
    assert len(sidecar._pending_tasks) == 0


@pytest.mark.asyncio
async def test_same_namespace_serializes_while_cross_namespace_runs_in_parallel() -> None:
    """同 namespace 严格串行（防并发覆写），跨 namespace 真并发不互相阻塞"""
    mgr = _ConcurrencyTrackingMemoryManager(delay_s=0.06)
    llm = _FakeLLMClient(
        reply_json=json.dumps(
            {"facts": [{"memory_type": "episodic", "content": "已签发 VFD-800 维修工单"}]},
            ensure_ascii=False,
        )
    )
    sidecar = AsyncMemorySidecar(memory_manager=mgr, llm_client=llm)  # type: ignore[arg-type]

    # 同一车间 ws3 并发投递 2 个任务 + 另一车间 ws4 并发投递 1 个任务
    sidecar.enqueue_turn(namespace="ws3", query="q1", report="r1", execution_result="WO-1")
    sidecar.enqueue_turn(namespace="ws3", query="q2", report="r2", execution_result="WO-2")
    sidecar.enqueue_turn(namespace="ws4", query="q3", report="r3", execution_result="WO-3")

    await sidecar.drain(timeout=3.0)

    assert len(mgr.saved) == 3
    # 同车间 ws3 最大并发严格为 1（串行无竞态覆写！）
    assert mgr.max_in_flight_by_ns["ws3"] == 1
    # 跨车间 ws3 || ws4 全局最大并发达到 2（真并发零互阻！）
    assert mgr.max_global_in_flight == 2
    # 全部任务跑完后强引用集合自动清空（零内存泄漏）
    assert len(sidecar._pending_tasks) == 0


@pytest.mark.asyncio
async def test_sidecar_llm_failure_gracefully_returns_empty() -> None:
    """事实提取 LLM 超时不抛未捕获异常，优雅降级"""
    mgr = _ConcurrencyTrackingMemoryManager(delay_s=0.0)
    llm = _FakeLLMClient(exc=TimeoutError("LLM timeout"))
    sidecar = AsyncMemorySidecar(memory_manager=mgr, llm_client=llm)  # type: ignore[arg-type]

    task = sidecar.enqueue_turn(namespace="ws3", query="VFD-800 故障", report="报告")
    results = await task
    assert results == []
    assert mgr.saved == []


@pytest.mark.asyncio
async def test_api_done_enqueues_sidecar_and_memories_endpoint_returns_records() -> None:
    """FastAPI 推完 done 后 0ms 异步触发旁路记忆，且 GET /api/v1/memories/{ns} 正常返回"""

    class _FakeRAG:
        async def ask(self, query: str, **kwargs: Any) -> AgenticRAGResponse:
            return AgenticRAGResponse(
                answer="4~20mA 断线阈值 3.6mA [manual-plc-s7-1500]。",
                top_score=0.98,
                citations=["manual-plc-s7-1500"],
            )

    class _FakeStore:
        async def list_active(self, namespace: str) -> list[MemoryRecord]:
            return [
                MemoryRecord(
                    id=1,
                    namespace=namespace,
                    memory_type="semantic",
                    content="MTR-300 已换装 PMP-900 主泵",
                )
            ]

    mgr = _ConcurrencyTrackingMemoryManager(delay_s=0.01)
    sidecar = AsyncMemorySidecar(
        memory_manager=mgr,  # type: ignore[arg-type]
        llm_client=_FakeLLMClient(
            reply_json=json.dumps(
                {"facts": [{"memory_type": "preference", "content": "王工偏好先结论后依据"}]},
                ensure_ascii=False,
            )
        ),  # type: ignore[arg-type]
    )
    graph = build_ops_pilot_graph(
        rag_service=_FakeRAG(),
        llm_client=_FakeLLMClient(),
        checkpointer=InMemorySaver(),
    )
    app = create_app(graph=graph, memory_sidecar=sidecar, memory_store=_FakeStore())

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. 触发一次带 namespace 的流式请求，完成后后台异步触发 sidecar
        resp = await client.post(
            "/api/v1/diagnose/stream",
            json={"query": "以后汇报请先给结论再给依据", "namespace": "demo_workshop_3"},
        )
        assert resp.status_code == 200
        await sidecar.drain(timeout=2.0)
        assert len(mgr.saved) == 1
        assert mgr.saved[0][0] == "demo_workshop_3"
        assert mgr.saved[0][2] == "preference"

        # 2. 查记忆只读端点
        mem_resp = await client.get("/api/v1/memories/demo_workshop_3")
        assert mem_resp.status_code == 200
        body = mem_resp.json()
        assert body["count"] == 1
        assert "PMP-900" in body["memories"][0]["content"]
