import asyncio

from ops_pilot.db import init_memory_schema
from ops_pilot.memory.long_term import LongTermMemoryManager, PGMemoryStore
from ops_pilot.rag.embeddings import AsyncEmbeddingClient


async def main() -> None:
    # 1. 幂等初始化 agent_memories 表与 HNSW 索引
    await init_memory_schema()

    store = PGMemoryStore()
    emb_client = AsyncEmbeddingClient()
    mgr = LongTermMemoryManager(store=store, emb_client=emb_client)

    ns3 = "demo_workshop_3"
    ns4 = "demo_workshop_4"
    await store.clear_namespace(ns3)
    await store.clear_namespace(ns4)

    print("=== 长期记忆 + Memory Consolidation（真实 PGVector + DeepSeek 5 幕联调）===\n")

    # 第 1 幕：ADD（首次快路径 + 新事实 + 工程师偏好 + 隔离车间干扰项）
    print("--- 第 1 幕：初始写入（预期 ADD）---")
    act1_facts = [
        (
            "semantic",
            "3号车间 MTR-300 主冷却水泵流量异常偏低（11.2 L/min），目前临时切换至备用冷却泵维持运行。",
        ),
        ("semantic", "3号车间 MTR-300 因今日 14:00 紧急出口订单交货，14:00 前严禁停机检修。"),
        (
            "preference",
            "3号车间值班长王工偏好所有故障诊断报告先给 1 句核心结论和应急动作，再附排查依据。",
        ),
    ]
    for mtype, fact in act1_facts:
        res = await mgr.consolidate_and_save(ns3, fact, memory_type=mtype)  # type: ignore[arg-type]
        print(f"  [{res.action}] id={res.memory_id} | used_llm={res.used_llm} | {res.reason}")
        print(f"     内容: {res.content}")

    # 往 4 号车间写入一条高噪干扰项，用于验证 namespace 绝对隔离
    await mgr.consolidate_and_save(
        ns4, "4号车间 MTR-300 与 CMP-500 均已报废待拆解。", memory_type="semantic"
    )

    # 第 2 幕：NOOP（换种口语说法重复输入相同红线）
    print("\n--- 第 2 幕：换种说法重复输入（预期 NOOP）---")
    res_noop = await mgr.consolidate_and_save(
        ns3,
        "下午两点出口单交货之前，三号车间的 MTR-300 绝对不能停机检修。",
        memory_type="semantic",
    )
    print(f"  [{res_noop.action}] id={res_noop.memory_id} | {res_noop.reason}")

    # 第 3 幕：UPDATE（设备状态演化：主泵更换为 PMP-900）
    print("\n--- 第 3 幕：状态演化更新（预期 UPDATE）---")
    res_upd = await mgr.consolidate_and_save(
        ns3,
        "3号车间 MTR-300 已完成维修，主冷却水泵更换为进口型号 PMP-900，冷却流量恢复至 18.5 L/min，已切回主泵正常运行。",
        memory_type="semantic",
    )
    print(f"  [{res_upd.action}] id={res_upd.memory_id} | {res_upd.reason}")
    print(f"     更新后内容: {res_upd.content}")

    # 第 4 幕：DELETE（订单已交付，软删除旧停机红线）
    print("\n--- 第 4 幕：作废过时约束（预期 DELETE 软删除）---")
    res_del = await mgr.consolidate_and_save(
        ns3,
        "3号车间今日 14:00 紧急出口订单已交付完成，MTR-300 的停机限制红线已正式解除，请作废之前的严禁停机约束。",
        memory_type="semantic",
    )
    print(f"  [{res_del.action}] id={res_del.memory_id} | {res_del.reason}")

    # 第 5 幕：新会话 Recall 验真 + 命名空间隔离核验
    print("\n--- 第 5 幕：当前活跃记忆快照 + 跨会话 Recall 验证 ---")
    active_list = await store.list_active(ns3)
    print(f"[{ns3}] 当前活跃记忆共 {len(active_list)} 条：")
    for rec in active_list:
        print(f"  - id={rec.id} [{rec.memory_type}] {rec.content}")

    query = "3号车间 MTR-300 冷却系统现在正常吗？目前还有停机限制吗？"
    recalled = await mgr.recall(ns3, query, top_k=3, min_score=0.45)
    print(f"\n新会话提问: {query}")
    print(f"Recall 召回 ({len(recalled)} 条):")
    for rec in recalled:
        print(f"  - id={rec.id} [{rec.memory_type}] (sim={rec.score:.4f}) {rec.content}")

    # 验证 4 号车间记忆未串台
    assert all(rec.namespace == ns3 for rec in recalled)
    assert all("4号车间" not in rec.content for rec in recalled)
    print("\n✅ 命名空间隔离核验通过：未混入 demo_workshop_4 的任何记忆！")


if __name__ == "__main__":
    asyncio.run(main())
