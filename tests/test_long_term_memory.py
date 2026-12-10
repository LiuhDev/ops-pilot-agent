import json
from types import SimpleNamespace
from typing import Any

import pytest

from ops_pilot.memory.long_term import (
    LongTermMemoryManager,
    MemoryRecord,
    MemoryType,
)


class _FakeMemoryStore:
    """内存模拟 PGMemoryStore，支持 namespace 隔离、软删除审计与自定义相似度分数。"""

    def __init__(self, score_map: dict[int, float] | None = None) -> None:
        self._rows: dict[int, MemoryRecord] = {}
        self._next_id = 1
        self._score_map = score_map or {}

    async def add(
        self,
        namespace: str,
        memory_type: MemoryType,
        content: str,
        embedding: list[float],
    ) -> int:
        mid = self._next_id
        self._next_id += 1
        self._rows[mid] = MemoryRecord(
            id=mid,
            namespace=namespace,
            memory_type=memory_type,
            content=content,
            is_active=True,
        )
        return mid

    async def update(
        self,
        memory_id: int,
        namespace: str,
        content: str,
        embedding: list[float],
    ) -> bool:
        rec = self._rows.get(memory_id)
        if rec is None or rec.namespace != namespace or not rec.is_active:
            return False
        self._rows[memory_id] = rec.model_copy(update={"content": content})
        return True

    async def soft_delete(self, memory_id: int, namespace: str) -> bool:
        rec = self._rows.get(memory_id)
        if rec is None or rec.namespace != namespace or not rec.is_active:
            return False
        self._rows[memory_id] = rec.model_copy(update={"is_active": False})
        return True

    async def search(
        self,
        namespace: str,
        query_embedding: list[float],
        top_k: int = 5,
        memory_type: MemoryType | None = None,
    ) -> list[MemoryRecord]:
        hits: list[MemoryRecord] = []
        for rec in self._rows.values():
            if rec.namespace != namespace or not rec.is_active:
                continue
            if memory_type is not None and rec.memory_type != memory_type:
                continue
            score = self._score_map.get(rec.id, 0.85)
            hits.append(rec.model_copy(update={"score": score}))
        hits.sort(key=lambda r: r.score, reverse=True)
        return hits[:top_k]

    async def list_active(self, namespace: str) -> list[MemoryRecord]:
        return [rec for rec in self._rows.values() if rec.namespace == namespace and rec.is_active]


class _FakeEmbClient:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        return [0.1, 0.2, 0.3]


class _FakeCompletions:
    def __init__(self, reply_json: str = "", exc: Exception | None = None) -> None:
        self.reply_json = reply_json
        self.exc = exc
        self.calls: list[list[dict[str, Any]]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs["messages"])
        if self.exc is not None:
            raise self.exc
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply_json))]
        )


class _FakeLLMClient:
    def __init__(self, reply_json: str = "", exc: Exception | None = None) -> None:
        self.completions = _FakeCompletions(reply_json=reply_json, exc=exc)
        self.chat = SimpleNamespace(completions=self.completions)


@pytest.mark.asyncio
async def test_fast_path_add_when_empty_skips_llm() -> None:
    """空库快路径：无相似旧记忆时直接 ADD，不消耗 LLM 调用"""
    store = _FakeMemoryStore()
    emb = _FakeEmbClient()
    llm = _FakeLLMClient(reply_json="{}")
    mgr = LongTermMemoryManager(store=store, emb_client=emb, llm_client=llm)  # type: ignore[arg-type]

    res = await mgr.consolidate_and_save("workshop_3", "MTR-300 14:00前严禁停机")
    assert res.action == "ADD"
    assert res.memory_id == 1
    assert res.used_llm is False
    assert len(llm.completions.calls) == 0


@pytest.mark.asyncio
async def test_noop_does_not_add_duplicate() -> None:
    """语义重复时决策 NOOP，不产生重复行"""
    store = _FakeMemoryStore()
    emb = _FakeEmbClient()
    llm = _FakeLLMClient(
        reply_json=json.dumps(
            {"action": "NOOP", "target_id": None, "merged_content": "", "reason": "事实已存在"},
            ensure_ascii=False,
        )
    )
    mgr = LongTermMemoryManager(store=store, emb_client=emb, llm_client=llm)  # type: ignore[arg-type]

    await mgr.consolidate_and_save("workshop_3", "MTR-300 14:00前严禁停机")
    res = await mgr.consolidate_and_save("workshop_3", "下午两点前不要停 MTR-300")

    assert res.action == "NOOP"
    assert res.used_llm is True
    assert len(await store.list_active("workshop_3")) == 1


@pytest.mark.asyncio
async def test_update_modifies_existing_record_in_place() -> None:
    """状态演化时 UPDATE 原记录并融合正文，活跃条数不膨胀"""
    store = _FakeMemoryStore()
    emb = _FakeEmbClient()
    llm = _FakeLLMClient(
        reply_json=json.dumps(
            {
                "action": "UPDATE",
                "target_id": 1,
                "merged_content": "3号车间 MTR-300 已更换新款主泵 PMP-900，冷却流量恢复 18.5 L/min",
                "reason": "主泵状态更新",
            },
            ensure_ascii=False,
        )
    )
    mgr = LongTermMemoryManager(store=store, emb_client=emb, llm_client=llm)  # type: ignore[arg-type]

    await mgr.consolidate_and_save("workshop_3", "3号车间 MTR-300 主泵故障，临时靠备用泵维持")
    res = await mgr.consolidate_and_save("workshop_3", "已更换为 PMP-900，流量恢复 18.5 L/min")

    assert res.action == "UPDATE"
    assert res.memory_id == 1
    active = await store.list_active("workshop_3")
    assert len(active) == 1
    assert "PMP-900" in active[0].content
    # merged_content 与原 fact 不同，应为融合后的正文重算 Embedding（2 次原始 + 1 次重算 = 3）
    assert len(emb.calls) == 3


@pytest.mark.asyncio
async def test_delete_soft_deletes_target_record() -> None:
    """作废旧约束时执行软删除：活跃列表不可见，但底层保留 is_active=False 审计记录"""
    store = _FakeMemoryStore()
    emb = _FakeEmbClient()
    llm = _FakeLLMClient(
        reply_json=json.dumps(
            {
                "action": "DELETE",
                "target_id": 1,
                "merged_content": "",
                "reason": "订单已交付，停机红线解除",
            },
            ensure_ascii=False,
        )
    )
    mgr = LongTermMemoryManager(store=store, emb_client=emb, llm_client=llm)  # type: ignore[arg-type]

    await mgr.consolidate_and_save("workshop_3", "MTR-300 14:00前严禁停机")
    res = await mgr.consolidate_and_save("workshop_3", "14:00 订单已交货，MTR-300 停机限制解除")

    assert res.action == "DELETE"
    assert res.memory_id == 1
    assert await store.list_active("workshop_3") == []
    assert store._rows[1].is_active is False


@pytest.mark.asyncio
async def test_hallucinated_target_id_safely_downgrades() -> None:
    """防幻觉校验：LLM 编造不存在的 target_id 时，UPDATE 降级 ADD，DELETE 降级 NOOP"""
    store = _FakeMemoryStore()
    emb = _FakeEmbClient()
    llm = _FakeLLMClient()
    mgr = LongTermMemoryManager(store=store, emb_client=emb, llm_client=llm)  # type: ignore[arg-type]

    await mgr.consolidate_and_save("workshop_3", "已有记忆 A")

    # 1. UPDATE 编造 target_id=999 -> 安全降级为 ADD，不丢新事实
    llm.completions.reply_json = json.dumps(
        {"action": "UPDATE", "target_id": 999, "merged_content": "新事实 B", "reason": "幻觉更新"}
    )
    res_upd = await mgr.consolidate_and_save("workshop_3", "新事实 B")
    assert res_upd.action == "ADD"
    assert len(await store.list_active("workshop_3")) == 2

    # 2. DELETE 编造 target_id=999 -> 安全降级为 NOOP，绝不误删现有记忆
    llm.completions.reply_json = json.dumps(
        {"action": "DELETE", "target_id": 999, "merged_content": "", "reason": "幻觉删除"}
    )
    res_del = await mgr.consolidate_and_save("workshop_3", "作废某条不存在的记录")
    assert res_del.action == "NOOP"
    assert len(await store.list_active("workshop_3")) == 2


@pytest.mark.asyncio
async def test_llm_error_gracefully_falls_back_to_noop() -> None:
    """LLM 超时或返回非法 JSON 时优雅降级为 NOOP，绝不拖垮主链路"""
    store = _FakeMemoryStore()
    emb = _FakeEmbClient()
    llm = _FakeLLMClient(exc=TimeoutError("LLM timeout"))
    mgr = LongTermMemoryManager(store=store, emb_client=emb, llm_client=llm)  # type: ignore[arg-type]

    await mgr.consolidate_and_save("workshop_3", "已有记忆 A")
    res = await mgr.consolidate_and_save("workshop_3", "待消解新事实")

    assert res.action == "NOOP"
    assert res.used_llm is True
    assert len(await store.list_active("workshop_3")) == 1


@pytest.mark.asyncio
async def test_recall_filters_min_score_and_isolates_namespace() -> None:
    """recall 严格过滤低于 min_score 的噪音，且不同 namespace 绝对隔离"""
    store = _FakeMemoryStore(score_map={1: 0.82, 2: 0.30, 3: 0.95})
    emb = _FakeEmbClient()
    llm = _FakeLLMClient()
    mgr = LongTermMemoryManager(store=store, emb_client=emb, llm_client=llm)  # type: ignore[arg-type]

    await store.add("workshop_3", "semantic", "高相关记忆（应召回）", [0.1])
    await store.add("workshop_3", "semantic", "低相关噪音（应过滤）", [0.1])
    await store.add("workshop_4", "semantic", "其他车间高分记忆（必须隔离）", [0.1])

    hits = await mgr.recall("workshop_3", "查询 3 号车间状态", top_k=5, min_score=0.45)
    assert [h.id for h in hits] == [1]
    assert hits[0].namespace == "workshop_3"
