import asyncio

from ops_pilot.memory.compaction import ContextCompactor
from ops_pilot.memory.long_term import LongTermMemoryManager, PGMemoryStore
from ops_pilot.rag.agentic_rag import AgenticRAGResponse, AgenticRAGService
from ops_pilot.rag.embeddings import AsyncEmbeddingClient, AsyncRerankClient
from ops_pilot.rag.hybrid_retriever import HybridRetriever
from ops_pilot.rag.query_rewriter import AsyncQueryRewriter
from ops_pilot.rag.vector_store import PGVectorStore


def _print_result(title: str, query: str, res: AgenticRAGResponse) -> None:
    print(f"\n{'=' * 72}")
    print(f"【{title}】")
    print(f"提问: {query}")
    print(
        f"状态: abstained={res.abstained} | attempts={res.search_attempts} | "
        f"top_score={res.top_score:.4f} | latency={res.latency_ms}ms"
    )
    if res.rewritten_query:
        print(f"改写检索词: {res.rewritten_query}")
    print(f"引用文档: {res.citations}")
    if res.recalled_memories:
        print(f"召回长期记忆 ({len(res.recalled_memories)} 条): {res.recalled_memories}")
    print("-" * 72)
    print(res.answer)


async def main() -> None:
    emb_client = AsyncEmbeddingClient()
    rerank_client = AsyncRerankClient()

    retriever = HybridRetriever(
        store=PGVectorStore(),
        emb_client=emb_client,
        rerank_client=rerank_client,
    )
    chunk_count = await retriever.build_bm25_index()
    print(f"已加载知识库 {chunk_count} 条分片进 BM25，初始化 AgenticRAGService 完成...")

    svc = AgenticRAGService(
        retriever=retriever,
        rewriter=AsyncQueryRewriter(),
        memory_manager=LongTermMemoryManager(store=PGMemoryStore(), emb_client=emb_client),
        compactor=ContextCompactor(max_tokens=2000, keep_recent_groups=2),
        min_confidence=0.45,
        evidence_min_score=0.25,
        top_k=5,
    )

    # 场景 1：精确故障数值循证排查 + [doc_id] 溯源引用
    q1 = "主轴换刀急减速时直流母线冲到 818V 跳闸，怎么排查处理？"
    r1 = await svc.ask(q1)
    _print_result("场景 1：精确数值循证排查 + 引用溯源", q1, r1)

    # 场景 2：知识库 + Day 5 跨会话长期记忆并发融合（demo_workshop_3）
    q2 = "3号车间 MTR-300 冷却系统现在正常吗？目前还有停机限制吗？"
    r2 = await svc.ask(q2, namespace="demo_workshop_3")
    _print_result("场景 2：知识库 + 跨会话长期记忆并发融合", q2, r2)

    # 场景 3：多轮指代消解（先补全主语 MTR-300 再精准检索手册阈值）
    q3 = "那它的冷却水流量下限是多少？"
    history_3 = [
        {"role": "user", "content": "3号车间主轴电机 MTR-300 报 ERR_COOL_04 过热告警怎么办？"},
        {"role": "assistant", "content": "请优先核查 MTR-300 冷却水循环流量与过滤网是否堵塞。"},
    ]
    r3 = await svc.ask(q3, history=history_3)
    _print_result("场景 3：多轮指代消解 + 精准召回", q3, r3)

    # 场景 4：零幻觉诚实拒答（虚构未知型号）
    q4 = "西门子 XYZ-9999 核聚变压缩机报 ERR_NUKE_99 怎么修？标准排气压力是多少？"
    r4 = await svc.ask(q4)
    _print_result("场景 4：知识库无依据 -> 自主重搜后零幻觉诚实拒答", q4, r4)


if __name__ == "__main__":
    asyncio.run(main())
