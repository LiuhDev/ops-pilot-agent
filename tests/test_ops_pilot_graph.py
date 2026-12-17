from types import SimpleNamespace
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from ops_pilot.graph.ops_pilot_graph import build_ops_pilot_graph
from ops_pilot.graph.state import make_initial_ops_state
from ops_pilot.rag.agentic_rag import AgenticRAGResponse


class _SeqFakeRAGService:
    """按调用次序返回预设 RAG 响应，支持模拟 Critic 打回重查场景。"""

    def __init__(self, responses: list[AgenticRAGResponse]) -> None:
        self._responses = list(responses)
        self.queries: list[str] = []

    async def ask(self, query: str, **kwargs: Any) -> AgenticRAGResponse:
        self.queries.append(query)
        idx = min(len(self.queries) - 1, len(self._responses) - 1)
        return self._responses[idx]


class _FakeCompletions:
    def __init__(
        self, reply: str = "联合诊断：主轴急减速直流母线 818V 制动电阻开路 [inc-2026-005]。"
    ) -> None:
        self._reply = reply
        self.calls: list[list[dict[str, Any]]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs["messages"])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._reply))]
        )


class _FakeLLMClient:
    def __init__(
        self, reply: str = "联合诊断：主轴急减速直流母线 818V 制动电阻开路 [inc-2026-005]。"
    ) -> None:
        self.completions = _FakeCompletions(reply=reply)
        self.chat = SimpleNamespace(completions=self.completions)


@pytest.mark.asyncio
async def test_qa_only_skips_human_approval_and_ends_directly() -> None:
    """纯知识问答无需高危写操作，不触发 interrupt，直接到 END"""
    rag = _SeqFakeRAGService(
        [
            AgenticRAGResponse(
                answer="4~20mA 回路小于 3.6mA 判定断线 [manual-plc-s7-1500]。",
                top_score=0.98,
                citations=["manual-plc-s7-1500"],
            )
        ]
    )
    app = build_ops_pilot_graph(rag, llm_client=_FakeLLMClient(), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "qa-hitl-1"}, "recursion_limit": 20}

    res = await app.ainvoke(make_initial_ops_state("4~20mA 电流小于多少毫安断线？"), config=config)

    assert "__interrupt__" not in res
    assert res["approval_status"] == "not_required"
    assert res["proposed_action"] is None
    assert (await app.aget_state(config)).next == ()


@pytest.mark.asyncio
async def test_hitl_interrupt_and_approved_executes_high_risk_tool() -> None:
    """高危故障触发 interrupt 挂起，人工 approved 恢复后成功执行 switch_backup_pump"""
    rag = _SeqFakeRAGService(
        [
            AgenticRAGResponse(
                answer="MTR-300 流量低于 8.0 L/min 触发 ERR_COOL_04 [manual-mtr-300]。",
                top_score=0.96,
                citations=["manual-mtr-300"],
            )
        ]
    )
    app = build_ops_pilot_graph(rag, llm_client=_FakeLLMClient(), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "hitl-approve-1"}, "recursion_limit": 20}

    # 1. 首次调用在 human_approval 挂起
    paused = await app.ainvoke(
        make_initial_ops_state("3号车间 MTR-300 报 ERR_COOL_04 过热告警怎么处理？"),
        config=config,
    )
    assert "__interrupt__" in paused
    interrupt_payload = paused["__interrupt__"][0].value
    assert interrupt_payload["type"] == "approval_required"
    assert interrupt_payload["proposed_action"]["tool_name"] == "switch_backup_pump"
    assert (await app.aget_state(config)).next == ("human_approval",)

    # 2. 人工批准恢复执行
    final = await app.ainvoke(
        Command(resume={"decision": "approved", "reviewer_note": "同意立刻切备用泵"}),
        config=config,
    )
    assert "__interrupt__" not in final
    assert final["approval_status"] == "approved"
    assert "SWITCHED" in final["execution_result"]
    write_logs = [log for log in final["tool_audit_logs"] if log["risk_level"] == "high_risk_write"]
    assert len(write_logs) == 1
    assert write_logs[0]["status"] == "success"
    assert write_logs[0]["tool_name"] == "switch_backup_pump"


@pytest.mark.asyncio
async def test_hitl_edited_overrides_tool_args_before_execution() -> None:
    """人工 edited 修改工单优先级（P1 -> P2）后放行，实际执行采用修改后参数"""
    rag = _SeqFakeRAGService(
        [
            AgenticRAGResponse(
                answer="VFD-800 急减速冲到 818V 为制动电阻开路 [inc-2026-005]。",
                top_score=0.97,
                citations=["inc-2026-005"],
            )
        ]
    )
    app = build_ops_pilot_graph(rag, llm_client=_FakeLLMClient(), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "hitl-edit-1"}, "recursion_limit": 20}

    paused = await app.ainvoke(
        make_initial_ops_state("2号车间 VFD-800 主轴急减速冲到 818V 跳闸怎么处理？"),
        config=config,
    )
    assert paused["__interrupt__"][0].value["proposed_action"]["tool_name"] == "create_work_order"
    assert paused["__interrupt__"][0].value["proposed_action"]["args"]["priority"] == "P1"

    final = await app.ainvoke(
        Command(
            resume={
                "decision": "edited",
                "edited_args": {"priority": "P2"},
                "reviewer_note": "先降载运行，改为 P2 夜班停机检修",
            }
        ),
        config=config,
    )
    assert final["approval_status"] == "approved"
    assert final["proposed_action"]["args"]["priority"] == "P2"
    assert "'priority': 'P2'" in final["execution_result"]
    assert "WO-" in final["execution_result"]


@pytest.mark.asyncio
async def test_hitl_rejected_blocks_high_risk_tool_and_audits() -> None:
    """人工 rejected 驳回时绝不执行高危工具，记录 status='blocked' 审计条目"""
    rag = _SeqFakeRAGService(
        [
            AgenticRAGResponse(
                answer="MTR-300 冷却流量异常 [manual-mtr-300]。",
                top_score=0.95,
                citations=["manual-mtr-300"],
            )
        ]
    )
    app = build_ops_pilot_graph(rag, llm_client=_FakeLLMClient(), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "hitl-reject-1"}, "recursion_limit": 20}

    await app.ainvoke(
        make_initial_ops_state("3号车间 MTR-300 报 ERR_COOL_04 过热告警怎么处理？"),
        config=config,
    )

    final = await app.ainvoke(
        Command(resume={"decision": "rejected", "reviewer_note": "14:00 交货前暂不操作"}),
        config=config,
    )
    assert final["approval_status"] == "rejected"
    assert "已拦截" in final["execution_result"]
    write_logs = [log for log in final["tool_audit_logs"] if log["risk_level"] == "high_risk_write"]
    assert len(write_logs) == 1
    assert write_logs[0]["status"] == "blocked"


@pytest.mark.asyncio
async def test_critic_retries_knowledge_agent_once_with_feedback() -> None:
    """首轮知识库无引用时 Critic 打回重查 1 次，携带 critic_feedback 挽救成功后继续走完流程"""
    rag = _SeqFakeRAGService(
        [
            # 第 1 轮：无引用且无记忆 -> 触发 Critic 打回
            AgenticRAGResponse(answer="暂无结果", abstained=True, top_score=0.12, citations=[]),
            # 第 2 轮：带 critic_feedback 补充检索命中手册 -> Critic 放行
            AgenticRAGResponse(
                answer="VFD-800 过压阈值 800V [manual-vfd-800]。",
                abstained=False,
                top_score=0.92,
                citations=["manual-vfd-800"],
            ),
        ]
    )
    app = build_ops_pilot_graph(rag, llm_client=_FakeLLMClient(), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "critic-retry-1"}, "recursion_limit": 20}

    paused = await app.ainvoke(
        make_initial_ops_state("VFD-800 直流母线 818V 跳闸怎么处理？", max_retries=1),
        config=config,
    )
    assert len(rag.queries) == 2
    assert "评审反馈" in rag.queries[1]
    assert "VFD-800" in rag.queries[1]
    assert paused["retry_count"] == 1
    assert paused["evidence_ok"] is True
    assert "__interrupt__" in paused
