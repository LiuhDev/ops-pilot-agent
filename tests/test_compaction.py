from types import SimpleNamespace
from typing import Any

import pytest

from ops_pilot.memory.compaction import (
    SUMMARY_ACK,
    SUMMARY_PREFIX,
    ContextCompactor,
    split_into_atomic_groups,
)


class _FakeCompletions:
    def __init__(self, reply: str | None = None, exc: Exception | None = None) -> None:
        self._reply = reply
        self._exc = exc
        self.calls: list[list[dict[str, Any]]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs["messages"])
        if self._exc is not None:
            raise self._exc
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._reply))]
        )


class _FakeLLMClient:
    def __init__(self, reply: str | None = None, exc: Exception | None = None) -> None:
        self.completions = _FakeCompletions(reply=reply, exc=exc)
        self.chat = SimpleNamespace(completions=self.completions)


def _sample_industrial_conversation() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "你是资深工业运维专家 Agent。"},
        {"role": "user", "content": "3号车间 MTR-300 报 ERR_COOL_04，14:00 前严禁停机。"},
        {"role": "assistant", "content": "收到，我将优先在不停机前提下排查 MTR-300 冷却系统。"},
        {"role": "user", "content": "帮我查一下最近的温度和压力传感器读数。"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_temp",
                    "type": "function",
                    "function": {"name": "read_sensor", "arguments": '{"device": "MTR-300"}'},
                },
                {
                    "id": "call_plc",
                    "type": "function",
                    "function": {"name": "read_plc", "arguments": '{"channel": "AI-02"}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_temp", "name": "read_sensor", "content": "85.6°C"},
        {"role": "tool", "tool_call_id": "call_plc", "name": "read_plc", "content": "-27648"},
        {"role": "user", "content": "现在根据这两个读数给出不停机的应急处理建议。"},
    ]


def test_split_into_atomic_groups_locks_tool_calls() -> None:
    msgs = _sample_industrial_conversation()[1:]  # 去掉 system
    groups = split_into_atomic_groups(msgs)
    # 应分成 5 组：[u1], [a1], [u2], [a_tool_calls + tool1 + tool2], [u3]
    assert len(groups) == 5
    assert len(groups[3]) == 3
    assert groups[3][0]["role"] == "assistant"
    assert [m["role"] for m in groups[3][1:]] == ["tool", "tool"]


@pytest.mark.asyncio
async def test_below_threshold_no_compaction_and_defensive_copy() -> None:
    fake = _FakeLLMClient(reply="不应被调用")
    compactor = ContextCompactor(llm_client=fake, max_tokens=99999, keep_recent_groups=2)  # type: ignore[arg-type]
    msgs = _sample_industrial_conversation()

    res = await compactor.compact_if_needed(msgs)
    assert res.compacted is False
    assert res.fallback_trimmed is False
    assert len(fake.completions.calls) == 0
    assert res.messages == msgs
    assert res.messages is not msgs


@pytest.mark.asyncio
async def test_compact_preserves_system_and_atomic_tool_group() -> None:
    summary_text = "【涉事设备与操作约束】MTR-300，14:00前严禁停机。"
    fake = _FakeLLMClient(reply=summary_text)
    compactor = ContextCompactor(llm_client=fake, max_tokens=10, keep_recent_groups=2)  # type: ignore[arg-type]
    msgs = _sample_industrial_conversation()

    res = await compactor.compact_if_needed(msgs)
    assert res.compacted is True
    assert res.summary == summary_text
    assert res.compacted_message_count == 3  # u1, a1, u2 被压掉

    # 1. system 静态前缀一字未改（死保 Prompt Cache）
    assert res.messages[0] == msgs[0]
    # 2. 摘要对紧跟在 system 后，保持 user/assistant 交替
    assert res.messages[1] == {"role": "user", "content": f"{SUMMARY_PREFIX}\n{summary_text}"}
    assert res.messages[2] == {"role": "assistant", "content": SUMMARY_ACK}
    # 3. 最近 2 组完整保留：[a_tool_calls, tool1, tool2] + [u3]，绝不劈断工具原子组
    assert len(res.messages) == 1 + 2 + 4
    assert res.messages[3]["role"] == "assistant"
    assert res.messages[4]["role"] == "tool"
    assert res.messages[5]["role"] == "tool"
    assert res.messages[6]["role"] == "user"


@pytest.mark.asyncio
async def test_rolling_compaction_merges_previous_summary_without_stacking() -> None:
    # 第一次压缩
    fake1 = _FakeLLMClient(reply="第一版摘要：MTR-300，14:00前严禁停机。")
    compactor1 = ContextCompactor(llm_client=fake1, max_tokens=10, keep_recent_groups=2)  # type: ignore[arg-type]
    res1 = await compactor1.compact_if_needed(_sample_industrial_conversation())

    # 追加两轮新对话后，触发第二次滚动压缩
    extended = res1.messages + [
        {"role": "assistant", "content": "建议先清理风冷散热过滤网并切备用循环泵。"},
        {"role": "user", "content": "切完备用泵后温度降到 74°C 了，还要检查什么？"},
    ]
    fake2 = _FakeLLMClient(reply="第二版合并摘要：MTR-300，14:00前严禁停机，已切备用泵降至 74°C。")
    compactor2 = ContextCompactor(llm_client=fake2, max_tokens=10, keep_recent_groups=2)  # type: ignore[arg-type]
    res2 = await compactor2.compact_if_needed(extended)

    assert res2.compacted is True
    # 验证喂给 LLM 的 Prompt 包含旧摘要做增量合并
    sent_user_prompt = fake2.completions.calls[0][1]["content"]
    assert "【已有历史摘要】" in sent_user_prompt
    assert "第一版摘要" in sent_user_prompt
    # 验证压缩结果中永远只有 1 条摘要消息（绝不叠罗汉）
    summary_msgs = [
        m for m in res2.messages if str(m.get("content", "")).startswith(SUMMARY_PREFIX)
    ]
    assert len(summary_msgs) == 1
    assert "第二版合并摘要" in summary_msgs[0]["content"]


@pytest.mark.asyncio
async def test_force_compact_and_empty_delta_short_circuit() -> None:
    fake = _FakeLLMClient(reply="强制压缩摘要")
    compactor = ContextCompactor(llm_client=fake, max_tokens=99999, keep_recent_groups=2)  # type: ignore[arg-type]

    # 1. 未超阈值时 force=True 应强制压缩
    res1 = await compactor.compact_if_needed(_sample_industrial_conversation(), force=True)
    assert res1.compacted is True
    assert len(fake.completions.calls) == 1

    # 2. 紧接着再按一次 force=True（没有新增旧组），应短路不重复调 LLM
    res2 = await compactor.compact_if_needed(res1.messages, force=True)
    assert res2.compacted is False
    assert len(fake.completions.calls) == 1


@pytest.mark.asyncio
async def test_llm_failure_gracefully_falls_back_to_atomic_trimming() -> None:
    fake = _FakeLLMClient(exc=TimeoutError("LLM timeout"))
    compactor = ContextCompactor(llm_client=fake, max_tokens=10, keep_recent_groups=2)  # type: ignore[arg-type]
    msgs = _sample_industrial_conversation()

    res = await compactor.compact_if_needed(msgs)
    assert res.compacted is False
    assert res.fallback_trimmed is True
    # 降级为安全原子组裁剪：system + 最近 2 组（含完整 tool_calls 组）
    assert res.messages[0] == msgs[0]
    assert len(res.messages) == 1 + 4
    assert res.messages[1]["role"] == "assistant"
    assert res.messages[2]["role"] == "tool"
