import asyncio
import time
import uuid

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from ops_pilot.config import settings
from ops_pilot.graph.investigator_graph import build_investigator_graph
from ops_pilot.graph.state import make_initial_ops_state
from ops_pilot.memory.compaction import ContextCompactor
from ops_pilot.memory.long_term import LongTermMemoryManager, PGMemoryStore
from ops_pilot.rag.agentic_rag import AgenticRAGService
from ops_pilot.rag.embeddings import AsyncEmbeddingClient, AsyncRerankClient
from ops_pilot.rag.hybrid_retriever import HybridRetriever
from ops_pilot.rag.query_rewriter import AsyncQueryRewriter
from ops_pilot.rag.vector_store import PGVectorStore


async def main() -> None:
    emb_client = AsyncEmbeddingClient()
    rerank_client = AsyncRerankClient()

    retriever = HybridRetriever(
        store=PGVectorStore(),
        emb_client=emb_client,
        rerank_client=rerank_client,
    )
    chunk_count = await retriever.build_bm25_index()
    print(f"已加载知识库 {chunk_count} 条分片进内存 BM25，初始化并发 Multi-Agent 图...\n")

    rag_service = AgenticRAGService(
        retriever=retriever,
        rewriter=AsyncQueryRewriter(),
        memory_manager=LongTermMemoryManager(store=PGMemoryStore(), emb_client=emb_client),
        compactor=ContextCompactor(max_tokens=2000, keep_recent_groups=2),
    )

    async with AsyncPostgresSaver.from_conn_string(settings.database_url) as checkpointer:
        await checkpointer.setup()
        app = build_investigator_graph(rag_service=rag_service, checkpointer=checkpointer)

        # 场景 A：纯知识问答（qa_only）-> 单路直通 knowledge_agent，不调 SCADA/PLC，Synthesizer 快路径直出
        q_qa = "4~20mA 模拟量回路用万用表测电流小于多少毫安说明传感器断线？"
        t0 = time.perf_counter()
        res_qa = await app.ainvoke(
            make_initial_ops_state(q_qa),
            config={
                "configurable": {"thread_id": f"qa-{uuid.uuid4().hex[:6]}"},
                "recursion_limit": 15,
            },
        )
        ms_qa = int((time.perf_counter() - t0) * 1000)

        print("=" * 72)
        print(f"【场景 A：纯知识问答路由（单路直通，{ms_qa}ms）】")
        print(
            f"意图: {res_qa['intent']} | 工具调用次数: {len(res_qa['tool_audit_logs'])} | 引用: {res_qa['citations']}"
        )
        print("执行轨迹:")
        for log in res_qa["trace_logs"]:
            print(f"  - {log}")
        print("-" * 72)
        print(res_qa["diagnosis_report"])

        # 场景 B：现场故障排查（full_diagnosis）-> 并行扇出 telemetry_agent || knowledge_agent -> synthesizer 联合交叉诊断
        q_diag = "3号车间主轴电机 MTR-300 报 ERR_COOL_04 过热告警，怎么排查处理？"
        t1 = time.perf_counter()
        res_diag = await app.ainvoke(
            make_initial_ops_state(q_diag, namespace="demo_workshop_3"),
            config={
                "configurable": {"thread_id": f"diag-{uuid.uuid4().hex[:6]}"},
                "recursion_limit": 15,
            },
        )
        ms_diag = int((time.perf_counter() - t1) * 1000)

        print("\n" + "=" * 72)
        print(f"【场景 B：现场故障真并行扇出（Telemetry ∥ Agentic RAG，{ms_diag}ms）】")
        print(
            f"意图: {res_diag['intent']} | 设备: {res_diag['device_model']} | "
            f"工具调用: {len(res_diag['tool_audit_logs'])} 次 | 引用: {res_diag['citations']}"
        )
        print("只读工具审计记录:")
        for rec in res_diag["tool_audit_logs"]:
            print(
                f"  - {rec['tool_name']}({rec['args']}) [{rec['risk_level']}] -> {rec['status']} ({rec['latency_ms']}ms)"
            )
        print("上下文隔离提炼的实时遥测摘要:")
        for f in res_diag["telemetry_findings"]:
            print(f"  - {f}")
        print("执行轨迹:")
        for log in res_diag["trace_logs"]:
            print(f"  - {log}")
        print("-" * 72)
        print(res_diag["diagnosis_report"])


if __name__ == "__main__":
    asyncio.run(main())
