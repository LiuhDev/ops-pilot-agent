import asyncio
import uuid

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from ops_pilot.config import settings
from ops_pilot.graph.minimal_graph import MinimalDiagnosisState, build_minimal_graph


async def main() -> None:
    thread_id = f"ops-demo-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 15}

    initial_state: MinimalDiagnosisState = {
        "query": "3号车间主轴电机 MTR-300 过热告警且急减速跳闸，请排查！",
        "device_model": "",
        "severity": "low",
        "retry_count": 0,
        "max_retries": 1,
        "evidence_ok": False,
        "needs_retry": False,
        "proposal": "",
        "evidences": [],
        "trace_logs": [],
    }

    print(f"=== 阶段 1：连接 PostgreSQL (5433) 并运行 LangGraph (thread_id={thread_id}) ===")
    async with AsyncPostgresSaver.from_conn_string(settings.database_url) as checkpointer:
        # 幂等初始化 checkpoints / checkpoint_blobs / checkpoint_writes 等 4 张表
        await checkpointer.setup()
        app = build_minimal_graph(checkpointer=checkpointer)

        final_state = await app.ainvoke(initial_state, config=config)
        print(
            f"执行完成！重试次数={final_state['retry_count']} | 质检通过={final_state['evidence_ok']}"
        )
        print("执行轨迹 (Reducer 自动追加):")
        for log in final_state["trace_logs"]:
            print(f"  - {log}")
        print(f"\n最终提案:\n{final_state['proposal']}")

    # 离开 async with 块后，旧 app 和数据库连接已彻底销毁 —— 模拟服务重启！
    print("\n=== 阶段 2：销毁旧实例模拟进程重启，重连 PostgreSQL 恢复快照与时间旅行回放 ===")
    async with AsyncPostgresSaver.from_conn_string(settings.database_url) as checkpointer2:
        app2 = build_minimal_graph(checkpointer=checkpointer2)

        latest = await app2.aget_state(config)
        print(
            f"跨进程恢复最新快照成功！device={latest.values['device_model']} | "
            f"evidences={len(latest.values['evidences'])} 条 | next={latest.next}"
        )

        print("\n时间旅行审计回放（aget_state_history，按步骤正序还原）：")
        snapshots = [snap async for snap in app2.aget_state_history(config)]
        for snap in reversed(snapshots):
            step = snap.metadata.get("step") if snap.metadata else None
            writes = list((snap.metadata or {}).get("writes", {}).keys())
            ev_count = len(snap.values.get("evidences", []))
            retry = snap.values.get("retry_count", 0)
            print(
                f"  step={step} | writes={writes} | evidences={ev_count} | "
                f"retry_count={retry} | next={snap.next}"
            )


if __name__ == "__main__":
    asyncio.run(main())
