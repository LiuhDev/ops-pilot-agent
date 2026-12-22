"""端到端真机异构联调演示：Python MCP Client (JSON-RPC 2.0 stdio) -> MCP Server -> Java Spring Boot MES (8081) -> PostgreSQL 16 (5433)

运行前置条件：
1. Docker PostgreSQL 16 (5433) 已启动
2. Java 微服务已启动：cd services/ops-mes-service && mvn spring-boot:run
3. 运行本脚本：uv run python scripts/demo_mcp_java_e2e.py
"""

import asyncio
import sys
import uuid

from mcp import ClientSession, StdioServerParameters, stdio_client

from ops_pilot.config import settings
from ops_pilot.tools.gateway import aexecute_tool


async def main() -> None:
    print("=== 阶段 1：通过官方 MCP v2 (stdio) 发现工业工具 Schema ===")
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "ops_pilot.mcp.industrial_server"],
        env={
            "MES_BASE_URL": settings.mes_base_url,
            "MES_API_KEY": settings.mes_api_key,
        },
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools_resp = await session.list_tools()
        print(f"MCP Server 自动发现 {len(tools_resp.tools)} 个标准工具:")
        for t in tools_resp.tools:
            print(f"  - {t.name}")

    print("\n=== 阶段 2：通过 mcp_stdio 后端跨语言调用 Java Spring Boot 查 VFD-800 遥测 ===")
    scada, rec_scada = await aexecute_tool(
        "query_scada_metrics",
        {"device_model": "VFD-800"},
        backend="mcp_stdio",
    )
    print(f"遥测结果: {scada}")
    print(f"审计记录: {rec_scada.summary} ({rec_scada.latency_ms}ms)")

    print("\n=== 阶段 3：验证跨语言 Idempotency-Key 幂等建单（连续调用两次必只建一单）===")
    idem_key = f"mcp-e2e-{uuid.uuid4().hex[:6]}:action_executor"
    args = {
        "device_model": "VFD-800",
        "priority": "P2",
        "summary": "MCP 异构联调：VFD-800 制动电阻开路检修",
        "action_plan": "夜班窗口停机更换制动电阻并复测直流母线电压",
    }

    r1, rec1 = await aexecute_tool(
        "create_work_order",
        args,
        approved=True,
        idempotency_key=idem_key,
        backend="mcp_stdio",
    )
    print(
        f"第 1 次调用 -> work_order_id={r1['work_order_id']} | "
        f"idempotent_replay={r1['idempotent_replay']} | {rec1.latency_ms}ms"
    )

    r2, rec2 = await aexecute_tool(
        "create_work_order",
        args,
        approved=True,
        idempotency_key=idem_key,
        backend="mcp_stdio",
    )
    print(
        f"第 2 次重试 -> work_order_id={r2['work_order_id']} | "
        f"idempotent_replay={r2['idempotent_replay']} | {rec2.latency_ms}ms"
    )

    assert r1["work_order_id"] == r2["work_order_id"], "幂等键未生效，工单号不一致！"
    assert r1["idempotent_replay"] is False and r2["idempotent_replay"] is True
    print("\n>>> 端到端异构联调全部通过（Python LangGraph/MCP <-> Java Spring Boot <-> PG 5433）！")


if __name__ == "__main__":
    asyncio.run(main())
