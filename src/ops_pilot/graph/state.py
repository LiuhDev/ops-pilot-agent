import operator
from typing import Annotated, Any, Literal, TypedDict

IntentType = Literal["qa_only", "full_diagnosis"]
SeverityLevel = Literal["low", "medium", "high"]
ApprovalStatus = Literal["not_required", "pending", "approved", "rejected"]


class OpsPilotState(TypedDict):
    # --- 输入 ---
    query: str
    namespace: str | None
    history: list[dict[str, Any]]
    max_retries: int

    # --- Triage 分诊输出 ---
    device_model: str
    plc_channel: str
    severity: SeverityLevel
    intent: IntentType

    # --- 并发调查输出（全部绑定 operator.add Reducer，支持真并行无锁合并 + 上下文隔离！）---
    telemetry_findings: Annotated[list[str], operator.add]
    rag_findings: Annotated[list[str], operator.add]
    citations: Annotated[list[str], operator.add]
    recalled_memories: Annotated[list[str], operator.add]
    tool_audit_logs: Annotated[list[dict[str, Any]], operator.add]
    trace_logs: Annotated[list[str], operator.add]

    # --- 联合诊断汇总输出 ---
    diagnosis_report: str

    # --- 预留给明天 Day 3（Critic 反思 + Proposal + Human-in-the-Loop 审批）---
    retry_count: int
    evidence_ok: bool
    needs_retry: bool
    critic_feedback: str
    proposed_action: dict[str, Any] | None
    approval_status: ApprovalStatus
    execution_result: str


def make_initial_ops_state(
    query: str,
    *,
    namespace: str | None = None,
    history: list[dict[str, Any]] | None = None,
    max_retries: int = 1,
) -> OpsPilotState:
    return {
        "query": query,
        "namespace": namespace,
        "history": list(history or []),
        "max_retries": max_retries,
        "device_model": "UNKNOWN",
        "plc_channel": "",
        "severity": "low",
        "intent": "qa_only",
        "telemetry_findings": [],
        "rag_findings": [],
        "citations": [],
        "recalled_memories": [],
        "tool_audit_logs": [],
        "trace_logs": [],
        "diagnosis_report": "",
        "retry_count": 0,
        "evidence_ok": False,
        "needs_retry": False,
        "critic_feedback": "",
        "proposed_action": None,
        "approval_status": "not_required",
        "execution_result": "",
    }
