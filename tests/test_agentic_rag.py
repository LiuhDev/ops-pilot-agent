from types import SimpleNamespace
from typing import Any

import pytest

from ops_pilot.memory.long_term import MemoryRecord
from ops_pilot.rag.agentic_rag import AgenticRAGService
from ops_pilot.rag.vector_store import SearchHit


def _make_hit(chunk_id: int, doc_id: str, content: str, score: float) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        doc_id=doc_id,
        doc_type="incident",
        device_model="VFD-800",
        section_title="排查记录",
        content=content,
        score=score,
    )


class _FakeRetriever:
    """按调用轮次依次返回预设检索结果的假检索器。"""

    def __init__(self, responses: list[list[SearchHit]]) -> None:
        self._responses = list(responses)
        self.queries: list[str] = []

    async def search(self, query: str, **kwargs: Any) -> list[SearchHit]:
        self.queries.append(query)
        idx = min(len(self.queries) - 1, len(self._responses) - 1)
        return self._responses[idx]


class _FakeRewriter:
    def __init__(self, rewritten: str) -> None:
        self._rewritten = rewritten
        self.calls: list[tuple[str, list[str] | None]] = []

    async def rewrite(self, query: str, history: list[str] | None = None) -> str:
        self.calls.append((query, history))
        return self._rewritten


class _FakeMemoryManager:
    def __init__(self, memories: list[MemoryRecord]) -> None:
        self._memories = memories
        self.calls: list[tuple[str, str]] = []

    async def recall(self, namespace: str, query: str, **kwargs: Any) -> list[MemoryRecord]:
        self.calls.append((namespace, query))
        return list(self._memories)


class _FakeCompletions:
    def __init__(self, reply: str = "建议检查制动电阻 [inc-2026-005]。") -> None:
        self._reply = reply
        self.calls: list[list[dict[str, Any]]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs["messages"])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._reply))]
        )


class _FakeLLMClient:
    def __init__(self, reply: str = "建议检查制动电阻 [inc-2026-005]。") -> None:
        self.completions = _FakeCompletions(reply=reply)
        self.chat = SimpleNamespace(completions=self.completions)


@pytest.mark.asyncio
async def test_high_confidence_direct_answer_and_noise_filtering() -> None:
    """高分直通 + 长期记忆并发注入 + 过滤尾部低分噪音 + 引用去重保序"""
    hits = [
        _make_hit(1, "inc-2026-005", "主轴急减速冲到 818V，制动电阻开路。", 0.95),
        _make_hit(2, "inc-2026-005", "更换制动电阻后直流母线恢复正常。", 0.82),
        _make_hit(3, "manual-vfd-800", "变频器过压保护阈值 800V。", 0.78),
        _make_hit(4, "manual-cmp-500", "无关空压机噪音分片。", 0.05),
    ]
    memories = [
        MemoryRecord(
            id=1,
            namespace="workshop_3",
            memory_type="preference",
            content="王工偏好先给核心结论再附排查依据。",
            score=0.80,
        )
    ]
    retriever = _FakeRetriever([hits])
    rewriter = _FakeRewriter("不应触发改写")
    mem_mgr = _FakeMemoryManager(memories)
    llm = _FakeLLMClient()

    svc = AgenticRAGService(
        retriever=retriever,  # type: ignore[arg-type]
        rewriter=rewriter,  # type: ignore[arg-type]
        memory_manager=mem_mgr,  # type: ignore[arg-type]
        llm_client=llm,  # type: ignore[arg-type]
    )

    res = await svc.ask("直流母线冲到 818V 怎么处理？", namespace="workshop_3")

    assert res.abstained is False
    assert res.search_attempts == 1
    assert res.rewritten_query is None
    assert res.top_score == pytest.approx(0.95)
    # 1. 去重保序且剔除了 0.05 的噪音分片 manual-cmp-500
    assert res.citations == ["inc-2026-005", "manual-vfd-800"]
    assert res.recalled_memories == ["王工偏好先给核心结论再附排查依据。"]
    # 2. 不应触发 Query 改写，生成 Prompt 包含证据与长期记忆且不含噪音
    assert len(rewriter.calls) == 0
    sent_user_prompt = llm.completions.calls[0][-1]["content"]
    assert "【跨会话长期记忆】" in sent_user_prompt
    assert "[证据1 | doc_id=inc-2026-005" in sent_user_prompt
    assert "manual-cmp-500" not in sent_user_prompt


@pytest.mark.asyncio
async def test_low_confidence_triggers_rewrite_and_recovers() -> None:
    """首轮低分触发自主改写重搜，第二轮高分挽救成功"""
    round1_hits = [_make_hit(1, "manual-cmp-500", "不相关分片", 0.15)]
    round2_hits = [_make_hit(2, "inc-2026-008", "压力传感器显示 -27648 为断线溢出。", 0.88)]

    retriever = _FakeRetriever([round1_hits, round2_hits])
    rewriter = _FakeRewriter("PLC 压力传感器显示 -27648 断线故障原因")
    llm = _FakeLLMClient(reply="原因为 4~20mA 传感器回路断线 [inc-2026-008]。")

    svc = AgenticRAGService(
        retriever=retriever,  # type: ignore[arg-type]
        rewriter=rewriter,  # type: ignore[arg-type]
        llm_client=llm,  # type: ignore[arg-type]
    )

    res = await svc.ask("屏幕一直跳负两万七千多动都不动")

    assert res.abstained is False
    assert res.search_attempts == 2
    assert res.rewritten_query == "PLC 压力传感器显示 -27648 断线故障原因"
    assert res.top_score == pytest.approx(0.88)
    assert res.citations == ["inc-2026-008"]
    assert len(llm.completions.calls) == 1


@pytest.mark.asyncio
async def test_double_low_confidence_abstains_without_calling_llm() -> None:
    """二次重搜依然无充分依据且无长期记忆 -> 诚实拒答且 0 次调用生成 LLM"""
    round1_hits = [_make_hit(1, "manual-cmp-500", "无关空压机", 0.04)]
    round2_hits = [_make_hit(2, "manual-vfd-800", "无关变频器", 0.02)]

    retriever = _FakeRetriever([round1_hits, round2_hits])
    rewriter = _FakeRewriter("西门子 XYZ-9999 核聚变压缩机 ERR_NUKE_99 故障")
    llm = _FakeLLMClient()

    svc = AgenticRAGService(
        retriever=retriever,  # type: ignore[arg-type]
        rewriter=rewriter,  # type: ignore[arg-type]
        llm_client=llm,  # type: ignore[arg-type]
    )

    res = await svc.ask("西门子 XYZ-9999 核聚变压缩机报 ERR_NUKE_99 怎么修？")

    assert res.abstained is True
    assert res.search_attempts == 2
    assert res.rewritten_query == "西门子 XYZ-9999 核聚变压缩机 ERR_NUKE_99 故障"
    assert "拒绝编造" in res.answer
    assert len(llm.completions.calls) == 0


@pytest.mark.asyncio
async def test_multi_turn_history_rewrites_before_first_search_and_dedupes_system() -> None:
    """多轮指代优先改写再检索，同时过滤外部历史里的重复 system 消息"""
    hits = [_make_hit(1, "manual-mtr-300", "MTR-300 冷却水流量下限为 15.0 L/min。", 0.91)]
    retriever = _FakeRetriever([hits])
    rewriter = _FakeRewriter("MTR-300 主轴电机冷却水流量下限是多少？")
    llm = _FakeLLMClient(reply="MTR-300 冷却水流量下限为 15.0 L/min [manual-mtr-300]。")

    svc = AgenticRAGService(
        retriever=retriever,  # type: ignore[arg-type]
        rewriter=rewriter,  # type: ignore[arg-type]
        llm_client=llm,  # type: ignore[arg-type]
    )

    history = [
        {"role": "system", "content": "外部旧 system 应被过滤"},
        {"role": "user", "content": "MTR-300 报 ERR_COOL_04 过热告警"},
        {"role": "assistant", "content": "请先核查冷却水循环流量。"},
    ]
    res = await svc.ask("那它的冷却水流量下限是多少？", history=history)

    assert res.abstained is False
    assert res.search_attempts == 1
    assert retriever.queries == ["MTR-300 主轴电机冷却水流量下限是多少？"]
    sent_messages = llm.completions.calls[0]
    system_msgs = [m for m in sent_messages if m["role"] == "system"]
    assert len(system_msgs) == 1
    assert "外部旧 system" not in system_msgs[0]["content"]


@pytest.mark.asyncio
async def test_long_term_memory_alone_prevents_false_abstention() -> None:
    """知识库无记录但跨会话长期记忆有产线动态现状 -> 不误拒答，基于长期记忆回答"""
    retriever = _FakeRetriever([[_make_hit(1, "manual-cmp-500", "无关文档", 0.08)]])
    rewriter = _FakeRewriter("MTR-300 目前换装的新主泵型号是什么")
    mem_mgr = _FakeMemoryManager(
        [
            MemoryRecord(
                id=1,
                namespace="workshop_3",
                memory_type="semantic",
                content="3号车间 MTR-300 已更换进口主泵 PMP-900，流量恢复 18.5 L/min。",
                score=0.72,
            )
        ]
    )
    llm = _FakeLLMClient(reply="已更换为进口主泵 PMP-900 [长期记忆]。")

    svc = AgenticRAGService(
        retriever=retriever,  # type: ignore[arg-type]
        rewriter=rewriter,  # type: ignore[arg-type]
        memory_manager=mem_mgr,  # type: ignore[arg-type]
        llm_client=llm,  # type: ignore[arg-type]
    )

    res = await svc.ask("3号车间 MTR-300 昨天换的新泵型号叫啥？", namespace="workshop_3")

    assert res.abstained is False
    assert res.citations == []
    assert len(res.recalled_memories) == 1
    assert len(llm.completions.calls) == 1
