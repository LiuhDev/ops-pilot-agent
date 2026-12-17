import operator
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class MinimalDiagnosisState(TypedDict):
    query: str
    device_model: str
    severity: Literal["low", "medium", "high"]
    retry_count: int
    max_retries: int
    evidence_ok: bool
    needs_retry: bool
    proposal: str
    evidences: Annotated[list[str], operator.add]
    trace_logs: Annotated[list[str], operator.add]


def triage_node(state: MinimalDiagnosisState) -> dict[str, Any]:
    upper_q = state["query"].upper()
    device_model = next(
        (m for m in ("MTR-300", "VFD-800", "PLC-S7-1500", "PMP-200", "CMP-500") if m in upper_q),
        "UNKNOWN",
    )
    keywords = ["跳闸", "过热", "818", "停机"]
    severity = "high" if any(kw in state["query"] for kw in keywords) else "medium"
    return {
        "device_model": device_model,
        "severity": severity,
        "trace_logs": [f"[triage] 识别设备={device_model}, 等级={severity}"],
    }


def investigator_node(state: MinimalDiagnosisState) -> dict[str, Any]:
    attempt = state["retry_count"] + 1
    device = state["device_model"]
    if attempt == 1:
        evidence = f"[初查] {device} 触发异常告警，初步指标异常，尚缺根因细节"
    else:
        evidence = f"[深度复查] {device} 结合历史工单与遥测日志锁定精确根因与修复阈值"
    return {
        "evidences": [evidence],
        "trace_logs": [f"[investigator] 第 {attempt} 轮调查完成，新增 1 条证据"],
    }


def critic_node(state: MinimalDiagnosisState) -> dict[str, Any]:
    evidences = state.get("evidences", [])
    if len(evidences) >= 2:
        return {
            "evidence_ok": True,
            "needs_retry": False,
            "trace_logs": ["[critic] 证据充分（>=2条），质检通过"],
        }
    elif state["retry_count"] < state["max_retries"]:
        return {
            "evidence_ok": False,
            "needs_retry": True,
            "retry_count": state["retry_count"] + 1,
            "trace_logs": [f"[critic] 证据不足，触发第 {state['retry_count'] + 1} 次打回重查"],
        }
    else:
        return {
            "evidence_ok": False,
            "needs_retry": False,
            "trace_logs": ["[critic] 证据不足但已达最大重试上限，放行至提案兜底"],
        }


def route_after_critic(state: MinimalDiagnosisState) -> Literal["retry", "pass"]:
    return "retry" if state["needs_retry"] else "pass"


def proposal_node(state: MinimalDiagnosisState) -> dict[str, Any]:
    prefix = "【高置信诊断提案】" if state["evidence_ok"] else "【低置信兜底提案（需人工复核）】"
    evidence_lines = "\n".join(
        f"{i}. {ev}" for i, ev in enumerate(state.get("evidences", []), start=1)
    )
    proposal = f"{prefix} 设备={state['device_model']}（等级={state['severity']}）\n依据汇总：\n{evidence_lines}"
    return {
        "proposal": proposal,
        "trace_logs": ["[proposal] 已生成最终诊断提案"],
    }


def build_minimal_graph(checkpointer: Any = None) -> Any:
    builder = StateGraph(MinimalDiagnosisState)
    builder.add_node("triage", triage_node)
    builder.add_node("investigator", investigator_node)
    builder.add_node("critic", critic_node)
    builder.add_node("proposal", proposal_node)

    builder.add_edge(START, "triage")
    builder.add_edge("triage", "investigator")
    builder.add_edge("investigator", "critic")
    builder.add_conditional_edges(
        "critic",
        route_after_critic,
        {"retry": "investigator", "pass": "proposal"},
    )
    builder.add_edge("proposal", END)

    return builder.compile(checkpointer=checkpointer)
