from types import SimpleNamespace
from typing import Any

import pytest

from ops_pilot.graph.investigator_graph import build_investigator_graph
from ops_pilot.graph.state import make_initial_ops_state
from ops_pilot.rag.agentic_rag import AgenticRAGResponse
from ops_pilot.tools.industrial_tools import execute_tool


class _FakeRAGService:
    def __init__(self, response: AgenticRAGResponse) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []

    async def ask(self, query: str, **kwargs: Any) -> AgenticRAGResponse:
        self.calls.append({"query": query, **kwargs})
        return self._response


class _FakeCompletions:
    def __init__(self, reply: str = "联合诊断结论：冷却回路堵塞 [manual-mtr-300]。") -> None:
        self._reply = reply
        self.calls: list[list[dict[str, Any]]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs["messages"])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._reply))]
        )


class _FakeLLMClient:
    def __init__(self, reply: str = "联合诊断结论：冷却回路堵塞 [manual-mtr-300]。") -> None:
        self.completions = _FakeCompletions(reply=reply)
        self.chat = SimpleNamespace(completions=self.completions)


def test_execute_tool_blocks_unapproved_high_risk_write_and_allows_when_approved() -> None:
    """高危写操作未经审批必抛 PermissionError，审批通过后正常执行并返回审计记录"""
    with pytest.raises(PermissionError, match="未经人工审批"):
        execute_tool(
            "switch_backup_pump",
            {"device_model": "MTR-300", "target_pump": "PMP-BACKUP-01", "reason": "流量过低"},
            approved=False,
        )

    with pytest.raises(PermissionError, match="未经人工审批"):
        execute_tool(
            "create_work_order",
            {
                "device_model": "VFD-800",
                "priority": "P1",
                "summary": "制动电阻开路",
                "action_plan": "停机更换制动电阻",
            },
        )

    # 审批放行后可正常执行
    result, record = execute_tool(
        "switch_backup_pump",
        {"device_model": "MTR-300", "target_pump": "PMP-BACKUP-01", "reason": "流量过低"},
        approved=True,
    )
    assert result["status"] == "SWITCHED"
    assert result["command_id"].startswith("CMD-")
    assert record.risk_level == "high_risk_write"
    assert record.status == "success"

    # 未知工具抛 KeyError
    with pytest.raises(KeyError, match="Unknown tool"):
        execute_tool("drop_database", {})


@pytest.mark.asyncio
async def test_qa_only_routes_directly_to_knowledge_agent_and_skips_telemetry_and_llm() -> None:
    """纯知识问答走单路直通：不调遥测工具，Synthesizer 快路径直接复用 RAG 结论省 1 次 LLM"""
    fake_rag = _FakeRAGService(
        AgenticRAGResponse(
            answer="电流小于 3.6mA 判定为断线 [manual-plc-s7-1500]。",
            abstained=False,
            top_score=0.98,
            citations=["manual-plc-s7-1500"],
        )
    )
    fake_llm = _FakeLLMClient(reply="不应被调用")
    app = build_investigator_graph(rag_service=fake_rag, llm_client=fake_llm)  # type: ignore[arg-type]

    res = await app.ainvoke(
        make_initial_ops_state("4~20mA 模拟量回路测电流小于多少毫安说明传感器断线？"),
        config={"recursion_limit": 15},
    )

    assert res["intent"] == "qa_only"
    assert res["telemetry_findings"] == []
    assert res["tool_audit_logs"] == []
    assert res["citations"] == ["manual-plc-s7-1500"]
    assert "3.6mA" in res["diagnosis_report"]
    # 快路径零冗余 LLM 调用
    assert len(fake_llm.completions.calls) == 0


@pytest.mark.asyncio
async def test_full_diagnosis_parallel_fan_out_and_fan_in_synthesizer() -> None:
    """现场故障触发真并行扇出（telemetry_agent || knowledge_agent），Reducer 合并后进入 synthesizer"""
    fake_rag = _FakeRAGService(
        AgenticRAGResponse(
            answer="MTR-300 流量低于 8.0 L/min 触发 ERR_COOL_04 [manual-mtr-300]。",
            abstained=False,
            top_score=0.96,
            citations=["manual-mtr-300", "inc-2026-001"],
            recalled_memories=["主泵已更换为 PMP-900"],
        )
    )
    fake_llm = _FakeLLMClient(reply="联合诊断：实时 6.8 L/min 低于 8.0 L/min [manual-mtr-300]。")
    app = build_investigator_graph(rag_service=fake_rag, llm_client=fake_llm)  # type: ignore[arg-type]

    res = await app.ainvoke(
        make_initial_ops_state(
            "3号车间 MTR-300 报 ERR_COOL_04 过热告警怎么处理？", namespace="ws3"
        ),
        config={"recursion_limit": 15},
    )

    assert res["intent"] == "full_diagnosis"
    assert res["device_model"] == "MTR-300"
    assert res["severity"] == "high"
    # 1. 遥测子 Agent 调用 2 个只读工具并做上下文隔离提炼
    assert len(res["tool_audit_logs"]) == 2
    assert all(log["risk_level"] == "read_only" for log in res["tool_audit_logs"])
    assert any("coolant_flow_lpm=6.8" in f for f in res["telemetry_findings"])
    # 2. 知识子 Agent 同步写入引用与长期记忆
    assert res["citations"] == ["manual-mtr-300", "inc-2026-001"]
    assert res["recalled_memories"] == ["主泵已更换为 PMP-900"]
    # 3. Reducer 合并两路并发 trace_logs（triage + telemetry + knowledge + synthesizer = 4 条）
    assert len(res["trace_logs"]) == 4
    # 4. Synthesizer 调 LLM 融合两路精炼摘要
    assert len(fake_llm.completions.calls) == 1
    sent_prompt = fake_llm.completions.calls[0][1]["content"]
    assert "【实时现场遥测证据】" in sent_prompt
    assert "【知识库及长期记忆依据】" in sent_prompt


@pytest.mark.asyncio
async def test_plc_overflow_query_triggers_plc_channel_tool() -> None:
    """包含 -27648 断线码时，Triage 自动识别 AI-02 通道并触发 read_plc_channel 只读取证"""
    fake_rag = _FakeRAGService(
        AgenticRAGResponse(
            answer="-27648 为模拟量断线溢出 [inc-2026-008]。",
            abstained=False,
            top_score=0.92,
            citations=["inc-2026-008"],
        )
    )
    fake_llm = _FakeLLMClient(reply="AI-02 通道 1.1mA 确认断线 [inc-2026-008]。")
    app = build_investigator_graph(rag_service=fake_rag, llm_client=fake_llm)  # type: ignore[arg-type]

    res = await app.ainvoke(
        make_initial_ops_state("压力传感器在屏幕上一直显示 -27648 异常怎么排查？"),
        config={"recursion_limit": 15},
    )

    assert res["intent"] == "full_diagnosis"
    assert res["plc_channel"] == "AI-02"
    tool_names = [log["tool_name"] for log in res["tool_audit_logs"]]
    assert "read_plc_channel" in tool_names
    assert any("-27648" in f for f in res["telemetry_findings"])
