import asyncio
import time
from typing import Any

from openai import AsyncOpenAI

from ops_pilot.config import settings
from ops_pilot.memory.compaction import ContextCompactor


def build_long_conversation() -> list[dict[str, Any]]:
    """构造一段包含早期红线约束、冗长 SCADA 日志与多次工具调用的工业排障长对话。"""
    noisy_scada_lines = [
        f"2026-12-07 12:{m:02d}:00 | MTR-300 | current=42.{m % 5}A | rpm=11980 | vibration=1.{m % 4}mm/s | coolant_temp={78.0 + m * 0.3:.1f}°C | flow={16.5 - m * 0.2:.1f}L/min"
        for m in range(1, 27)
    ]
    noisy_scada_log = (
        "=== SCADA 过去 26 分钟逐分钟采样日志 ===\n"
        + "\n".join(noisy_scada_lines)
        + "\n2026-12-07 12:27:00 | MTR-300 | ALARM TRIGGERED: ERR_COOL_04 | coolant_temp=85.6°C | flow=11.2L/min (下限 15.0L/min)"
    )

    return [
        {
            "role": "system",
            "content": (
                "你是资深工业产线故障诊断与运维专家 Agent。"
                "回答必须简洁、严谨，严格遵守操作人员强调的生产安全与停机时间红线。"
            ),
        },
        {
            "role": "user",
            "content": (
                "紧急求助！3号车间主轴电机 MTR-300 刚才触发了 ERR_COOL_04 过热告警。"
                "注意：今天 14:00 有一批紧急出口订单要交货，14:00 前严禁停机！昨晚刚更换过主冷却循环水泵。"
            ),
        },
        {
            "role": "assistant",
            "content": "收到红线约束：3号车间 MTR-300 在 14:00 前严禁停机。我先拉取 SCADA 历史遥测日志确认温升与流量变化。",
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_scada_01",
                    "type": "function",
                    "function": {
                        "name": "query_scada_logs",
                        "arguments": '{"device_model": "MTR-300", "minutes": 30}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_scada_01",
            "name": "query_scada_logs",
            "content": noisy_scada_log,
        },
        {
            "role": "assistant",
            "content": (
                "SCADA 日志显示冷却水温度一路爬升至 85.6°C，同时冷却水流量跌至 11.2 L/min（低于 15.0 L/min 下限），"
                "电流与振动均正常。建议顺手检查一下出口压力传感器和三相供电状态，排除误报或电源掉压。"
            ),
        },
        {
            "role": "user",
            "content": "好的，帮我查一下 PLC 模拟量通道 AI-02 和 380V 配电柜供电读数。",
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_plc_02",
                    "type": "function",
                    "function": {
                        "name": "read_plc_channel",
                        "arguments": '{"plc": "PLC-S7-1500", "channel": "AI-02"}',
                    },
                },
                {
                    "id": "call_pwr_03",
                    "type": "function",
                    "function": {
                        "name": "check_power_supply",
                        "arguments": '{"cabinet": "3号车间主配电柜", "device": "MTR-300"}',
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_plc_02",
            "name": "read_plc_channel",
            "content": (
                "PLC-S7-1500 通道 AI-02（冷却管路压力传感器）当前原始码值: -27648（断线/下溢状态），"
                "4~20mA 回路实测电流 1.2mA（< 3.6mA 断线阈值）。"
            ),
        },
        {
            "role": "tool",
            "tool_call_id": "call_pwr_03",
            "name": "check_power_supply",
            "content": "380V 三相供电电压 Uab=381V, Ubc=380V, Uca=382V，三相不平衡度 0.3%，供电完全正常，已排除电源异常。",
        },
        {
            "role": "user",
            "content": "现场电工刚去紧固了 AI-02 压力传感器松动的接线端子，现在 -27648 消失、压力读数恢复正常了，但温度还是偏高。",
        },
        {
            "role": "assistant",
            "content": (
                "太好了，传感器断线问题已解决且供电异常已排除，核心瓶颈仍在冷却水流量不足（11.2 L/min）。"
                "考虑到 14:00 前严禁停机，请立刻先不停机切换至备用冷却循环泵，并清理风冷辅助滤网，观察温降。"
            ),
        },
        {
            "role": "user",
            "content": (
                "切换备用循环泵后，冷却水温度已经降到 76.4°C 了。"
                "现在时间是 13:20，请帮我快速回顾一下前面查出的所有关键异常与已排除项，并明确告诉我现在 13:20 能不能停机拆洗主泵？"
            ),
        },
    ]


async def main() -> None:
    messages = build_long_conversation()
    compactor = ContextCompactor(max_tokens=800, keep_recent_groups=2)

    t0 = time.perf_counter()
    res = await compactor.compact_if_needed(messages)
    compact_ms = int((time.perf_counter() - t0) * 1000)

    ratio = (1.0 - res.compacted_tokens / res.original_tokens) * 100
    print("=== Context Compaction 真实长对话压缩报表 ===")
    print(f"触发压缩: {res.compacted} | 降级裁剪: {res.fallback_trimmed} | 耗时: {compact_ms}ms")
    print(
        f"消息条数: {len(messages)} -> {len(res.messages)} (压缩旧消息 {res.compacted_message_count} 条)"
    )
    print(f"估算 Token: {res.original_tokens} -> {res.compacted_tokens} (压缩率: -{ratio:.1f}%)")
    print("\n=== DeepSeek 生成的 4 段式工业诊断快照 ===")
    print(res.summary)

    anchors = ["MTR-300", "14:00", "ERR_COOL_04", "85.6", "11.2", "-27648"]
    retained = [a for a in anchors if a in res.summary]
    missing = [a for a in anchors if a not in res.summary]
    print(f"\n=== 关键事实锚点留存核验: {len(retained)}/{len(anchors)} ===")
    print(f"命中: {retained} | 缺失: {missing}")

    # 端到端防失忆验证：把压缩后的 res.messages 喂给 DeepSeek 回答最后一轮“13:20 能不能停机？”
    client = AsyncOpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
    t1 = time.perf_counter()
    resp = await client.chat.completions.create(
        model=settings.llm_model,
        temperature=0.0,
        max_tokens=500,
        messages=res.messages,  # type: ignore[arg-type]
    )
    reply_ms = int((time.perf_counter() - t1) * 1000)
    print(f"\n=== 压缩后继续对话防失忆实测 ({reply_ms}ms) ===")
    print(resp.choices[0].message.content)


if __name__ == "__main__":
    asyncio.run(main())
