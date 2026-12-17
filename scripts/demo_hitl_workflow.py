import asyncio
import uuid

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command

from ops_pilot.config import settings
from ops_pilot.graph.ops_pilot_graph import build_ops_pilot_graph
from ops_pilot.graph.state import make_initial_ops_state
from ops_pilot.memory.compaction import ContextCompactor
from ops_pilot.memory.long_term import LongTermMemoryManager, PGMemoryStore
from ops_pilot.rag.agentic_rag import AgenticRAGService
from ops_pilot.rag.embeddings import AsyncEmbeddingClient, AsyncRerankClient
from ops_pilot.rag.hybrid_retriever import HybridRetriever
from ops_pilot.rag.query_rewriter import AsyncQueryRewriter
from ops_pilot.rag.vector_store import PGVectorStore


async def _create_rag_service() -> AgenticRAGService:
    emb_client = AsyncEmbeddingClient()
    retriever = HybridRetriever(
        store=PGVectorStore(),
        emb_client=emb_client,
        rerank_client=AsyncRerankClient(),
    )
    await retriever.build_bm25_index()
    return AgenticRAGService(
        retriever=retriever,
        rewriter=AsyncQueryRewriter(),
        memory_manager=LongTermMemoryManager(store=PGMemoryStore(), emb_client=emb_client),
        compactor=ContextCompactor(max_tokens=2000, keep_recent_groups=2),
    )


async def main() -> None:
    rag_service = await _create_rag_service()
    thread_id = f"hitl-demo-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}

    query = "2号车间变频器 VFD-800 主轴换刀急减速时直流母线冲到 818V 跳闸，怎么排查处理？"

    # =========================================================================
    # 阶段 1：并发取证 -> Critic 质检 -> 联合诊断 -> Proposal -> interrupt() 挂起落盘 Postgres
    # =========================================================================
    print(f"=== 阶段 1：启动 OpsPilot 故障诊断与审批挂起 (thread_id={thread_id}) ===")
    async with AsyncPostgresSaver.from_conn_string(settings.database_url) as checkpointer:
        await checkpointer.setup()
        app = build_ops_pilot_graph(rag_service=rag_service, checkpointer=checkpointer)

        paused = await app.ainvoke(make_initial_ops_state(query), config=config)
        interrupt_payload = paused["__interrupt__"][0].value

        print("\n>>> 流程已在 human_approval 节点自动挂起并落盘 PostgreSQL！")
        print(f"待审批工具: {interrupt_payload['proposed_action']['tool_name']}")
        print(f"风险等级:   {interrupt_payload['proposed_action']['risk_level']}")
        print(f"原始参数:   {interrupt_payload['proposed_action']['args']}")
        print(f"\n联合诊断报告节选:\n{paused['diagnosis_report'][:380]}...\n")

    # 离开 async with 块后，旧图实例和 Postgres 连接彻底销毁 —— 模拟服务重启！
    print("=" * 72)
    print("=== 阶段 2：旧进程与连接已销毁（模拟服务发版重启），重连 Postgres 恢复审批 ===")
    print("=" * 72)

    async with AsyncPostgresSaver.from_conn_string(settings.database_url) as checkpointer2:
        app2 = build_ops_pilot_graph(rag_service=rag_service, checkpointer=checkpointer2)

        # 1. 新进程只读查询挂起状态
        snap = await app2.aget_state(config)
        print(
            f"新进程查回挂起断点成功！next={snap.next} | approval_status={snap.values['approval_status']}"
        )

        # 2. 模拟值班长修改工单优先级 P1 -> P2 并批准恢复执行（零重复调 RAG / LLM！）
        print(">>> 值班长提交审批：decision='edited'（将 priority 改为 P2，夜班窗口停机检修）...")
        final = await app2.ainvoke(
            Command(
                resume={
                    "decision": "edited",
                    "edited_args": {"priority": "P2"},
                    "reviewer_note": "产线正在赶工，先限速监控，改为 P2 夜班停机更换制动电阻",
                }
            ),
            config=config,
        )

        print(f"\n审批恢复完成！最终状态: approval_status={final['approval_status']}")
        print(f"执行结果: {final['execution_result']}")
        print("\n完整工具审计链 (只读自动放行 + 高危审批执行):")
        for rec in final["tool_audit_logs"]:
            print(f"  - [{rec['risk_level']}][{rec['status']}] {rec['tool_name']}({rec['args']})")
        print("\n完整节点轨迹 (Trace Logs):")
        for log in final["trace_logs"]:
            print(f"  - {log}")


if __name__ == "__main__":
    asyncio.run(main())
