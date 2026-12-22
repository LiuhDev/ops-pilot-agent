import re
from typing import Any

from langgraph.graph import END, START, StateGraph
from openai import AsyncOpenAI

from ops_pilot.config import settings
from ops_pilot.graph.state import OpsPilotState
from ops_pilot.rag.agentic_rag import AgenticRAGService
from ops_pilot.tools.gateway import aexecute_tool

_SYNTHESIZER_SYSTEM_PROMPT = (
    "你是工业产线联合故障诊断专家。\n"
    "请把【实时现场遥测证据】与【知识库及长期记忆依据】做交叉印证，输出一份精炼、可直接指导现场的联合诊断报告：\n"
    "1. 【实时状态判定】：逐项对比实时遥测数值与手册阈值，标出超限项；\n"
    "2. 【联合根因定位】：结合历史工单与遥测异常给出最可能根因，严格保留 [doc_id] 或 [长期记忆] 引用；\n"
    "3. 【分步应急处置建议】：给出可立即执行的排查/处置动作；\n"
    "严禁编造输入中不存在的数值、故障码或文档编号。"
)


def triage_node(state: OpsPilotState) -> dict[str, Any]:
    upper_q = state.get("query").upper()
    device_model = next(
        (m for m in ("MTR-300", "VFD-800", "PLC-S7-1500", "PMP-200", "CMP-500") if m in upper_q),
        "UNKNOWN",
    )
    match = re.search(r"\bAI-\d+\b", upper_q)
    plc_channel = (
        match.group(0) if match else ("AI-02" if "-27648" in upper_q or "模拟量" in upper_q else "")
    )
    keywords = (
        "告警",
        "跳闸",
        "过热",
        "停机",
        "怎么排查",
        "怎么处理",
        "现在",
        "当前",
        "异常",
        "-27648",
        "ERR_",
        "ALM_",
    )
    if any(kw in upper_q for kw in keywords) and (device_model != "UNKNOWN" or bool(plc_channel)):
        intent = "full_diagnosis"
    else:
        intent = "qa_only"

    if any(kw in upper_q for kw in ("跳闸", "过热", "818", "停机", "CRITICAL")):
        severity = "high"
    else:
        severity = "medium"

    return {
        "device_model": device_model,
        "plc_channel": plc_channel,
        "severity": severity,
        "intent": intent,
        "trace_logs": [
            f"[triage] 设备={device_model}, 通道={plc_channel or '无'}, 意图={intent}, 等级={severity}"
        ],
    }


def route_after_triage(state: OpsPilotState) -> str | list[str]:
    if state["intent"] == "full_diagnosis":
        return ["telemetry_agent", "knowledge_agent"]
    else:
        return "knowledge_agent"


async def telemetry_agent_node(state: OpsPilotState) -> dict[str, Any]:
    findings: list[str] = []
    audits: list[dict[str, Any]] = []

    device_model = state["device_model"]
    if device_model != "UNKNOWN":
        scada, rec_scada = await aexecute_tool(
            "query_scada_metrics", {"device_model": device_model}
        )
        audits.append(rec_scada.model_dump())
        if scada.get("found"):
            kv = ",".join(
                f"{k}={v}" for k, v in scada.items() if k not in ("found", "device_model")
            )
            findings.append(f"[SCADA 遥测] {device_model}: {kv}")
        else:
            findings.append(f"[SCADA 遥测] {device_model}: 无实时遥测数据")

        alerts_data, rec_alerts = await aexecute_tool(
            "list_active_alerts", {"device_model": device_model}
        )
        audits.append(rec_alerts.model_dump())
        alerts = alerts_data.get("alerts") or []
        if alerts:
            brief = "; ".join(f"{a['code']}({a['level']}): {a['message']}" for a in alerts)
            findings.append(f"[活跃告警] {device_model}: {brief}")

    plc_channel = state["plc_channel"]
    if plc_channel or device_model == "PLC-S7-1500":
        ch = plc_channel or "AI-02"
        plc_data, rec_plc = await aexecute_tool(
            "read_plc_channel", {"plc_model": "PLC-S7-1500", "channel": ch}
        )
        audits.append(rec_plc.model_dump())
        if plc_data.get("found"):
            findings.append(
                f"[PLC 通道] PLC-S7-1500/{ch}: raw={plc_data['raw_value']}, "
                f"current={plc_data['loop_current_ma']}mA ({plc_data['diagnosis_hint']})"
            )
    return {
        "telemetry_findings": findings,
        "tool_audit_logs": audits,
        "trace_logs": [
            f"[telemetry_agent] 完成 {len(audits)} 次只读遥测取证，提炼 {len(findings)} 条摘要"
        ],
    }


def build_investigator_graph(
    rag_service: AgenticRAGService,
    llm_client: AsyncOpenAI | None = None,
    model: str | None = None,
    checkpointer: Any = None,
) -> Any:
    async def knowledge_agent_node(state: OpsPilotState) -> dict[str, Any]:
        res = await rag_service.ask(
            state["query"], namespace=state.get("namespace"), history=state.get("history") or None
        )
        return {
            "rag_findings": [res.answer],
            "citations": list(res.citations),
            "recalled_memories": list(res.recalled_memories),
            "trace_logs": [
                f"[knowledge_agent] Agentic RAG 完成 (top_score={res.top_score:.2f}, abstained={res.abstained}, citations={res.citations})"
            ],
        }

    client = llm_client or AsyncOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
    )
    target_model = model or settings.llm_model

    async def synthesizer_node(state: OpsPilotState) -> dict[str, Any]:
        rag_list = state.get("rag_findings") or []
        telemetry_list = state.get("telemetry_findings") or []

        if not state.get("telemetry_findings"):
            report = rag_list[-1] if rag_list else "未检索到有效诊断信息。"
            return {
                "diagnosis_report": report,
                "trace_logs": ["[synthesizer] 纯问答快路径直通，复用 Agentic RAG 结论"],
            }
        telemetry_block = "\n".join(f"- {item}" for item in telemetry_list)
        rag_block = "\n\n".join(rag_list) if rag_list else "（知识库暂无补充证据）"
        user_prompt = (
            f"【用户故障描述】\n{state['query']}\n\n"
            f"【实时现场遥测证据】\n{telemetry_block}\n\n"
            f"【知识库及长期记忆依据】\n{rag_block}"
        )
        resp = await client.chat.completions.create(
            model=target_model,
            temperature=0.0,
            max_tokens=800,
            messages=[
                {"role": "system", "content": _SYNTHESIZER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        report = (resp.choices[0].message.content or "").strip()
        return {
            "diagnosis_report": report,
            "trace_logs": ["[synthesizer] 完成实时遥测 + 知识库联合交叉诊断"],
        }

    builder = StateGraph(OpsPilotState)
    builder.add_node("triage", triage_node)
    builder.add_node("telemetry_agent", telemetry_agent_node)
    builder.add_node("knowledge_agent", knowledge_agent_node)
    builder.add_node("synthesizer", synthesizer_node)

    builder.add_edge(START, "triage")
    builder.add_conditional_edges(
        "triage",
        route_after_triage,
        ["telemetry_agent", "knowledge_agent"],
    )
    builder.add_edge("telemetry_agent", "synthesizer")
    builder.add_edge("knowledge_agent", "synthesizer")
    builder.add_edge("synthesizer", END)

    return builder.compile(checkpointer=checkpointer)
