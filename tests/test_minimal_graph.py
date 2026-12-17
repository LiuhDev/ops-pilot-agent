import pytest
from langgraph.checkpoint.memory import InMemorySaver

from ops_pilot.graph.minimal_graph import MinimalDiagnosisState, build_minimal_graph


def _make_initial_state(query: str, max_retries: int = 1) -> MinimalDiagnosisState:
    return {
        "query": query,
        "device_model": "",
        "severity": "low",
        "retry_count": 0,
        "max_retries": max_retries,
        "evidence_ok": False,
        "needs_retry": False,
        "proposal": "",
        "evidences": [],
        "trace_logs": [],
    }


@pytest.mark.asyncio
async def test_reflection_loop_retries_once_and_passes() -> None:
    """max_retries=1 时 Critic 打回 1 次，Reducer 追加至 2 条证据并质检通过"""
    app = build_minimal_graph()
    result = await app.ainvoke(
        _make_initial_state("MTR-300 主轴过热跳闸", max_retries=1),
        config={"recursion_limit": 15},
    )

    assert result["device_model"] == "MTR-300"
    assert result["severity"] == "high"
    assert result["retry_count"] == 1
    assert result["evidence_ok"] is True
    assert len(result["evidences"]) == 2
    assert len(result["trace_logs"]) == 6
    assert "【高置信诊断提案】" in result["proposal"]


@pytest.mark.asyncio
async def test_zero_max_retries_falls_back_without_looping() -> None:
    """max_retries=0 时绝不触发重试循环，直接放行生成低置信兜底提案"""
    app = build_minimal_graph()
    result = await app.ainvoke(
        _make_initial_state("VFD-800 直流母线 818V 跳闸", max_retries=0),
        config={"recursion_limit": 15},
    )

    assert result["device_model"] == "VFD-800"
    assert result["retry_count"] == 0
    assert result["evidence_ok"] is False
    assert len(result["evidences"]) == 1
    assert "【低置信兜底提案（需人工复核）】" in result["proposal"]


@pytest.mark.asyncio
async def test_triage_unknown_device_and_medium_severity() -> None:
    """未命中已知型号且不含高危词时，正确识别为 UNKNOWN + medium"""
    app = build_minimal_graph()
    result = await app.ainvoke(
        _make_initial_state("常规例行巡检记录怎么填写？", max_retries=0),
        config={"recursion_limit": 15},
    )

    assert result["device_model"] == "UNKNOWN"
    assert result["severity"] == "medium"


@pytest.mark.asyncio
async def test_in_memory_checkpointer_state_and_history() -> None:
    """InMemorySaver 按 thread_id 持久保存每步 Super-step 快照，支持状态恢复与历史回放"""
    checkpointer = InMemorySaver()
    app = build_minimal_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": "test-thread-001"}, "recursion_limit": 15}

    await app.ainvoke(
        _make_initial_state("PLC-S7-1500 模拟量断线过热", max_retries=1), config=config
    )

    latest = await app.aget_state(config)
    assert latest.values["device_model"] == "PLC-S7-1500"
    assert latest.values["evidence_ok"] is True
    assert latest.next == ()

    history = [snap async for snap in app.aget_state_history(config)]
    # 包含 __start__ + 6 个节点执行后的全部 Super-step 快照
    assert len(history) >= 7
