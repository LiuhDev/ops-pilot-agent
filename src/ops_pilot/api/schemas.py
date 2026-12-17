from typing import Any, Literal

from pydantic import BaseModel, Field


class DiagnoseRequest(BaseModel):
    query: str = Field(..., min_length=1, description="工业故障或运维问题描述")
    thread_id: str | None = Field(default=None, description="可选会话/工单主键，不传则自动生成")
    namespace: str | None = Field(default=None, description="长期记忆命名空间，如 demo_workshop_3")
    history: list[dict[str, Any]] = Field(default_factory=list, description="可选多轮对话历史")
    max_retries: int = Field(default=1, ge=0, le=2, description="Critic 最大打回重查次数")


class ResumeRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, description="待恢复审批的工单主键")
    decision: Literal["approved", "edited", "rejected"] = Field(..., description="人工审批决定")
    edited_args: dict[str, Any] = Field(
        default_factory=dict, description="decision=edited 时的参数覆盖"
    )
    reviewer_note: str = Field(default="", description="审批备注")


class ThreadStatusResponse(BaseModel):
    thread_id: str
    status: Literal["waiting_approval", "completed"]
    next_nodes: list[str]
    pending_approval: dict[str, Any] | None = None
    device_model: str = ""
    severity: str = ""
    diagnosis_report: str = ""
    citations: list[str] = Field(default_factory=list)
    tool_audit_logs: list[dict[str, Any]] = Field(default_factory=list)
    approval_status: str = ""
    execution_result: str = ""
