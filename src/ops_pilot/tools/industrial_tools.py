import time
import uuid
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

ToolRiskLevel = Literal["read_only", "high_risk_write"]


class ToolCallRecord(BaseModel):
    """每次工具调用生成的结构化审计记录"""

    tool_name: str = Field(..., description="工具名称")
    risk_level: ToolRiskLevel = Field(..., description="危机等级")
    args: dict[str, Any] = Field(..., description="参数")
    status: Literal["success", "blocked", "error"] = Field(..., description="状态")
    summary: str = Field(..., description="总结结果")
    latency_ms: int = Field(default=0, description="耗时（ms）")


TOOL_RISK_REGISTRY: dict[str, ToolRiskLevel] = {
    "query_scada_metrics": "read_only",
    "read_plc_channel": "read_only",
    "list_active_alerts": "read_only",
    "create_work_order": "high_risk_write",
    "switch_backup_pump": "high_risk_write",
}

_SCADA_SNAPSHOTS: dict[str, dict[str, Any]] = {
    "MTR-300": {
        "device_model": "MTR-300",
        "workshop": "3号车间",
        "winding_temp_c": 88.4,
        "coolant_flow_lpm": 6.8,
        "filter_dp_mpa": 0.19,
        "vibration_rms_mms": 1.6,
        "current_a": 32.4,
        "active_code": "ERR_COOL_04",
    },
    "VFD-800": {
        "device_model": "VFD-800",
        "workshop": "2号车间",
        "dc_bus_voltage_v": 818.0,
        "decel_time_p0_18_s": 4.0,
        "braking_resistor_ohm": "OPEN_CIRCUIT",
        "input_voltage_v": 384.0,
        "active_code": "ERR_VFD_09",
    },
    "PLC-S7-1500": {
        "device_model": "PLC-S7-1500",
        "workshop": "3号车间",
        "cpu_status": "RUN",
        "io_fault_channels": ["AI-02"],
        "active_code": "ALM_AI_WIRE_BREAK",
    },
    "PMP-200": {
        "device_model": "PMP-200",
        "workshop": "3号车间",
        "outlet_flow_lpm": 6.8,
        "outlet_pressure_mpa": 0.31,
        "filter_dp_mpa": 0.19,
        "active_code": "ERR_COOL_04",
    },
    "CMP-500": {
        "device_model": "CMP-500",
        "workshop": "1号车间",
        "discharge_temp_c": 103.5,
        "oil_sep_dp_mpa": 0.11,
        "active_code": "ALM_CMP_18",
    },
}

_PLC_CHANNELS: dict[tuple[str, str], dict[str, Any]] = {
    ("PLC-S7-1500", "AI-02"): {
        "plc_model": "PLC-S7-1500",
        "channel": "AI-02",
        "sensor": "冷却管路出口压力传感器 (4~20mA)",
        "raw_value": -27648,
        "loop_current_ma": 1.1,
        "diagnosis_hint": "低于 3.6mA 断线阈值，处于下溢/断线状态",
    },
}

_ACTIVE_ALERTS: list[dict[str, Any]] = [
    {
        "alert_id": "ALT-1001",
        "device_model": "MTR-300",
        "code": "ERR_COOL_04",
        "level": "WARN",
        "message": "冷却水流量 6.8 L/min 低于 8.0 L/min 告警阈值",
    },
    {
        "alert_id": "ALT-1002",
        "device_model": "VFD-800",
        "code": "ERR_VFD_09",
        "level": "CRITICAL",
        "message": "主轴换刀急减速直流母线冲至 818V 过压跳闸",
    },
    {
        "alert_id": "ALT-1003",
        "device_model": "PLC-S7-1500",
        "code": "ALM_AI_WIRE_BREAK",
        "level": "WARN",
        "message": "通道 AI-02 模拟量下溢 -27648",
    },
    {
        "alert_id": "ALT-1004",
        "device_model": "CMP-500",
        "code": "ALM_CMP_18",
        "level": "WARN",
        "message": "空压机排气温度 103.5°C 超过 100°C 阈值",
    },
]


def query_scada_metrics(device_model: str) -> dict[str, Any]:
    snapshot = _SCADA_SNAPSHOTS.get(device_model.upper())
    if snapshot:
        return {"found": True, **snapshot}
    else:
        return {"found": False, "device_model": device_model, "message": "SCADA 无该设备实时遥测"}


def read_plc_channel(plc_model: str = "PLC-S7-1500", channel: str = "AI-02") -> dict[str, Any]:
    channels = _PLC_CHANNELS.get((plc_model.upper(), channel.upper()))
    if channels:
        return {"found": True, **channels}
    else:
        return {
            "found": False,
            "plc_model": plc_model,
            "channel": channel,
            "message": "PLC channel 无该设备数据",
        }


def list_active_alerts(device_model: str | None = None) -> dict[str, Any]:
    if device_model:
        target = device_model.upper()
        items = [a for a in _ACTIVE_ALERTS if a["device_model"].upper() == target]
    else:
        items = list(_ACTIVE_ALERTS)
    return {"count": len(items), "alerts": items}


def create_work_order(
    device_model: str, priority: str, summary: str, action_plan: str
) -> dict[str, Any]:
    work_order_id = f"WO-{uuid.uuid4().hex[:6].upper()}"
    return {
        "work_order_id": work_order_id,
        "device_model": device_model,
        "priority": priority,
        "summary": summary,
        "action_plan": action_plan,
        "status": "CREATED",
    }


def switch_backup_pump(device_model: str, target_pump: str, reason: str) -> dict[str, Any]:
    return {
        "command_id": f"CMD-{uuid.uuid4().hex[:6].upper()}",
        "device_model": device_model,
        "target_pump": target_pump,
        "reason": reason,
        "status": "SWITCHED",
    }


_TOOL_HANDLERS: dict[str, Callable[..., dict[str, Any]]] = {
    "query_scada_metrics": query_scada_metrics,
    "read_plc_channel": read_plc_channel,
    "list_active_alerts": list_active_alerts,
    "create_work_order": create_work_order,
    "switch_backup_pump": switch_backup_pump,
}


def execute_tool(
    tool_name: str,
    args: dict[str, Any],
    *,
    approved: bool = False,
) -> tuple[dict[str, Any], ToolCallRecord]:
    if tool_name not in TOOL_RISK_REGISTRY:
        raise KeyError(f"Unknown tool: {tool_name}")
    risk_level = TOOL_RISK_REGISTRY[tool_name]
    if risk_level == "high_risk_write" and not approved:
        raise PermissionError(f"高危写操作 '{tool_name}' 未经人工审批，禁止执行！")
    t0 = time.perf_counter()
    result = _TOOL_HANDLERS[tool_name](**args)
    latency_ms = int((time.perf_counter() - t0) * 1000)
    summary = f"{tool_name} 执行成功，返回 {len(result)} 个字段"
    return (
        result,
        ToolCallRecord(
            tool_name=tool_name,
            risk_level=risk_level,
            args=args,
            status="success",
            summary=summary,
            latency_ms=latency_ms,
        ),
    )
