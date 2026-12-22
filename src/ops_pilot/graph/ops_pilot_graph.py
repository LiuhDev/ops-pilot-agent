from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from openai import AsyncOpenAI

from ops_pilot.config import settings
from ops_pilot.graph.investigator_graph import (
    _SYNTHESIZER_SYSTEM_PROMPT,
    route_after_triage,
    telemetry_agent_node,
    triage_node,
)
from ops_pilot.graph.state import OpsPilotState
from ops_pilot.tools.gateway import aexecute_tool
from ops_pilot.tools.industrial_tools import TOOL_RISK_REGISTRY, ToolCallRecord


def critic_node(state: OpsPilotState) -> dict[str, Any]:
    if state["intent"] == "qa_only":
        return {
            "evidence_ok": True,
            "needs_retry": False,
            "trace_logs": ["[critic] 纯问答模式直接放行"],
        }
    else:
        has_rag = bool(state.get("citations")) or bool(state.get("recalled_memories"))
        if has_rag:
            return {
                "evidence_ok": True,
                "needs_retry": False,
                "critic_feedback": "",
                "trace_logs": ["[critic] 实时遥测与知识库证据齐全，质检通过"],
            }
        elif state["retry_count"] < state["max_retries"]:
            next_try = state["retry_count"] + 1
            feedback = f"请补充检索设备 {state['device_model']} 的手册阈值与历史故障工单"
            return {
                "evidence_ok": False,
                "needs_retry": True,
                "critic_feedback": feedback,
                "retry_count": next_try,
                "trace_logs": [f"[critic]缺乏知识库依据，触发第{next_try}次打回重查"],
            }
        else:
            return {
                "evidence_ok": False,
                "needs_retry": False,
                "trace_logs": ["[critic] 知识库依据仍不足且已达重试上限，放行至汇总兜底"],
            }


def route_after_critic(state: OpsPilotState) -> Literal["retry", "pass"]:
    return "retry" if bool(state["needs_retry"]) else "pass"


def proposal_node(state: OpsPilotState) -> dict[str, Any]:
    if state["intent"] != "full_diagnosis" or state["severity"] != "high":
        return {
            "proposed_action": None,
            "approval_status": "not_required",
            "trace_logs": ["[proposal] 无需高危写操作，流程直接结束"],
        }
    device_model = state["device_model"]
    combined = state["query"] + " " + " ".join(state.get("telemetry_findings") or [])
    is_coolant_issue = any(kw in combined for kw in ("ERR_COOL_04", "冷却", "流量"))
    if device_model in ("MTR-300", "PMP-200") and is_coolant_issue:
        action = {
            "tool_name": "switch_backup_pump",
            "risk_level": TOOL_RISK_REGISTRY["switch_backup_pump"],
            "args": {
                "device_model": device_model,
                "target_pump": "PMP-BACKUP-01",
                "reason": f"{device_model} 冷却流量低于阈值，建议切换备用循环泵维持降温",
            },
        }
    else:
        action = {
            "tool_name": "create_work_order",
            "risk_level": TOOL_RISK_REGISTRY["create_work_order"],
            "args": {
                "device_model": device_model,
                "priority": "P1",
                "summary": f"{device_model} 高危故障需紧急检修",
                "action_plan": state["diagnosis_report"][:200],
            },
        }
    return {
        "proposed_action": action,
        "approval_status": "pending",
        "trace_logs": [f"[proposal] 生成高危写操作提案 {action['tool_name']}，等待人工审批"],
    }


def route_after_proposal(state: OpsPilotState) -> Literal["approval", "done"]:
    return "approval" if state.get("proposed_action") else "done"


def human_approval_node(state: OpsPilotState) -> dict[str, Any]:
    action = state["proposed_action"]
    if not action:
        return {"approval_status": "not_required"}
    payload = {
        "type": "approval_required",
        "device_model": state["device_model"],
        "severity": state["severity"],
        "proposed_action": action,
        "diagnosis_summary": state["diagnosis_report"][:400],
    }
    review: dict[str, Any] = interrupt(payload)
    decision = str(review.get("decision", "rejected")).lower()
    reviewer_note = str(review.get("reviewer_note", "")).strip()
    match decision:
        case "approved":
            return {
                "approval_status": "approved",
                "trace_logs": [f"人工审批通过，内容：{reviewer_note}"],
            }
        case "edited":
            edited_args = review.get("edited_args") or {}
            merged_action = {**action, "args": {**action.get("args", {}), **edited_args}}
            return {
                "approval_status": "approved",
                "proposed_action": merged_action,
                "trace_logs": [f"人工审批通过，内容：{reviewer_note}，修改内容：{merged_action}"],
            }
        case _:
            return {
                "approval_status": "rejected",
                "trace_logs": [f"人工审批驳回，内容：{reviewer_note}"],
            }


async def action_executor_node(
    state: OpsPilotState, config: RunnableConfig | None = None
) -> dict[str, Any]:
    action = state.get("proposed_action")
    if not action:
        return {
            "execution_result": "无待执行高危写操作。",
            "trace_logs": ["[action_executor] 无待执行提案，直接结束"],
        }

    tool_name = action["tool_name"]
    tool_args = action.get("args") or {}
    risk_level = action.get("risk_level", TOOL_RISK_REGISTRY.get(tool_name, "high_risk_write"))

    if state["approval_status"] != "approved":
        blocked_rec = ToolCallRecord(
            tool_name=tool_name,
            risk_level=risk_level,
            args=tool_args,
            status="blocked",
            summary=f"高危操作 {tool_name} 已被人工驳回，未执行",
            latency_ms=0,
        )
        return {
            "tool_audit_logs": [blocked_rec.model_dump()],
            "execution_result": f"已拦截：高危写操作 {tool_name} 未获批准，系统未下发执行。",
            "trace_logs": [f"[action_executor] 拦截未批准高危写操作 {tool_name}"],
        }
    thread_id = ((config or {}).get("configurable") or {}).get("thread_id", "local")
    idempotency_key = f"{thread_id}:action_executor"
    result, record = await aexecute_tool(
        tool_name, tool_args, approved=True, idempotency_key=idempotency_key
    )
    return {
        "tool_audit_logs": [record.model_dump()],
        "execution_result": f"已批准执行 {tool_name} 成功：{result}",
        "trace_logs": [f"[action_executor] 已批准执行 {tool_name} -> {result.get('status', 'OK')}"],
    }


def build_ops_pilot_graph(rag_service, llm_client=None, model=None, checkpointer=None):

    async def knowledge_agent_node(state: OpsPilotState) -> dict[str, Any]:
        search_q = state["query"]
        if state.get("critic_feedback"):
            search_q = f"{search_q}，评审反馈：{state.get('critic_feedback')}"
        res = await rag_service.ask(
            search_q, namespace=state.get("namespace"), history=state.get("history") or None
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
    builder.add_node("critic", critic_node)
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_node("proposal", proposal_node)
    builder.add_node("human_approval", human_approval_node)
    builder.add_node("action_executor", action_executor_node)

    builder.add_edge(START, "triage")
    builder.add_conditional_edges(
        "triage", route_after_triage, ["telemetry_agent", "knowledge_agent"]
    )
    builder.add_edge("telemetry_agent", "critic")
    builder.add_edge("knowledge_agent", "critic")
    builder.add_conditional_edges(
        "critic", route_after_critic, {"retry": "knowledge_agent", "pass": "synthesizer"}
    )
    builder.add_edge("synthesizer", "proposal")
    builder.add_conditional_edges(
        "proposal", route_after_proposal, {"approval": "human_approval", "done": END}
    )
    builder.add_edge("human_approval", "action_executor")
    builder.add_edge("action_executor", END)

    return builder.compile(checkpointer=checkpointer)
