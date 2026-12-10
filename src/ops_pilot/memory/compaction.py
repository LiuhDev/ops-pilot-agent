import json
from typing import Any

import tiktoken
from openai import AsyncOpenAI, OpenAIError
from pydantic import BaseModel, Field

from ops_pilot.config import settings

SUMMARY_PREFIX = "[历史对话压缩摘要]"
SUMMARY_ACK = "收到，我已掌握上述历史诊断上下文与关键约束，将继续协助排查。"

_COMPACT_SYSTEM_PROMPT = (
    "按照以下4段式工业诊断快照要求输出：\n"
    "【涉事设备与操作约束】\n"
    "【已确认现象与精确指标】\n"
    "【已执行排查与排除项】\n"
    "【当前结论与待办下一步】\n"
    "注意：严禁丢失故障码、设备型号、精确数值、时间与停机安全约束\n"
    "篇幅精炼控制在 350 字以内"
)

_ENCODER: tiktoken.Encoding | None = None
_ENCODER_LOADED = False


def _get_encoder() -> tiktoken.Encoding | None:
    global _ENCODER, _ENCODER_LOADED
    if not _ENCODER_LOADED:
        _ENCODER_LOADED = True
        try:
            _ENCODER = tiktoken.get_encoding("cl100k_base")
        except (OSError, ValueError, KeyError):
            _ENCODER = None
    return _ENCODER


def estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    enc = _get_encoder()
    if not enc:
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        return max(1, cjk + (len(text) - cjk) // 4)
    return len(enc.encode(text))


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total_tokens = 0
    for msg in messages:
        total_tokens += 4
        if msg.get("content"):
            total_tokens += estimate_text_tokens(msg.get("content"))
        if msg.get("tool_calls"):
            total_tokens += estimate_text_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False))
    return total_tokens


def split_into_atomic_groups(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    i = 0
    groups = []
    while i < len(messages):
        msg = messages[i]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            group = [msg]
            i += 1
            while i < len(messages) and messages[i].get("role") == "tool":
                group.append(messages[i])
                i += 1
            groups.append(group)
        else:
            groups.append([msg])
            i += 1
    return groups


def _format_messages_for_summary(messages: list[dict[str, Any]], max_tool_chars: int = 1200) -> str:
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role", "unknown")
        parts: list[str] = []

        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            text = content.strip()
            if role == "tool" and len(text) > max_tool_chars:
                text = text[:max_tool_chars] + "...[已截断]"
            parts.append(text)

        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name", "unknown")
            args = fn.get("arguments", "")
            parts.append(f"[调用工具: {name}({args})]")

        if not parts:
            continue

        label = f"tool({msg.get('name', msg.get('tool_call_id', ''))})" if role == "tool" else role

        lines.append(f"{label}: {' '.join(parts)}")

    return "\n".join(lines)


class CompactionResult(BaseModel):
    compacted: bool = Field(..., description="是否成功执行了 LLM 摘要压缩")
    fallback_trimmed: bool = Field(default=False, description="压缩失败时是否降级为安全裁剪")
    original_tokens: int = Field(..., description="压缩前估算总 Token")
    compacted_tokens: int = Field(..., description="处理后估算总 Token")
    compacted_message_count: int = Field(default=0, description="被压缩或裁剪的旧消息条数")
    summary: str = Field(default="", description="最新历史摘要正文")
    messages: list[dict[str, Any]] = Field(..., description="处理后的完整消息列表")


class ContextCompactor:
    def __init__(
        self,
        llm_client: AsyncOpenAI | None = None,
        model: str | None = None,
        max_tokens: int = 3000,
        keep_recent_groups: int = 2,
    ):
        self._llm_client = llm_client or AsyncOpenAI(
            api_key=settings.llm_api_key, base_url=settings.llm_base_url
        )
        self._model = model or settings.llm_model
        self._max_tokens = max_tokens
        self._keep_recent_groups = max(1, keep_recent_groups)

    def _extract_leading_system_and_summary(self, messages: list[dict[str, Any]]) -> tuple:
        system_msgs = []
        prev_summary_msgs = []
        previous_summary = ""
        conversation_msgs = []
        rest = []
        for i, msg in enumerate(messages):
            if msg.get("role") == "system":
                system_msgs.append(msg)
            else:
                rest = messages[i:]
                break
        if (
            rest
            and rest[0].get("role") == "user"
            and str(rest[0].get("content")).startswith(SUMMARY_PREFIX)
        ):
            content: str = rest[0].get("content")
            previous_summary = content[len(SUMMARY_PREFIX) :].strip()
            if (
                len(rest) >= 2
                and rest[1].get("role") == "assistant"
                and str(rest[1].get("content")).startswith(SUMMARY_ACK)
            ):
                prev_summary_msgs = rest[:2]
            else:
                prev_summary_msgs = rest[:1]
            conversation_msgs = rest[len(prev_summary_msgs) :]
        else:
            conversation_msgs = rest
        return (system_msgs, prev_summary_msgs, previous_summary, conversation_msgs)

    async def compact_if_needed(
        self, messages: list[dict[str, Any]], *, force: bool = False
    ) -> CompactionResult:
        original_tokens = estimate_messages_tokens(messages)
        system_msgs, prev_summary_msgs, previous_summary, conversation_msgs = (
            self._extract_leading_system_and_summary(messages)
        )
        if not force and original_tokens <= self._max_tokens:
            return CompactionResult(
                compacted=False,
                original_tokens=original_tokens,
                compacted_tokens=original_tokens,
                summary=previous_summary,
                messages=list(messages),
            )

        groups: list[list[dict[str, Any]]] = split_into_atomic_groups(messages=conversation_msgs)
        if len(groups) <= self._keep_recent_groups:
            return CompactionResult(
                compacted=False,
                original_tokens=original_tokens,
                compacted_tokens=original_tokens,
                summary=previous_summary,
                messages=list(messages),
            )
        old_groups = groups[: -self._keep_recent_groups]
        recent_groups = groups[-self._keep_recent_groups :]
        old_msgs = [msg for group in old_groups for msg in group]
        recent_msgs = [msg for group in recent_groups for msg in group]

        user_prompt = ""
        transcript = _format_messages_for_summary(old_msgs)
        if previous_summary:
            user_prompt = (
                f"【已有历史摘要】\n{previous_summary}\n\n【新增待合并对话】\n{transcript}"
            )
        else:
            user_prompt = f"【待压缩历史对话】\n{transcript}"
        try:
            resp = await self._llm_client.chat.completions.create(
                model=self._model,
                temperature=0.0,
                max_tokens=600,
                messages=[
                    {"role": "system", "content": _COMPACT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            summary = (resp.choices[0].message.content or "").strip()
            if not summary:
                raise ValueError("Empty compaction summary")
            new_messages = (
                system_msgs
                + [
                    {"role": "user", "content": f"{SUMMARY_PREFIX}\n{summary}"},
                    {"role": "assistant", "content": SUMMARY_ACK},
                ]
                + recent_msgs
            )
            return CompactionResult(
                compacted=True,
                original_tokens=original_tokens,
                compacted_tokens=estimate_messages_tokens(new_messages),
                compacted_message_count=len(old_msgs),
                summary=summary,
                messages=new_messages,
            )
        except (OpenAIError, TimeoutError, ValueError, IndexError):
            fallback_messages = system_msgs + prev_summary_msgs + recent_msgs
            return CompactionResult(
                compacted=False,
                fallback_trimmed=True,
                original_tokens=original_tokens,
                compacted_tokens=estimate_messages_tokens(fallback_messages),
                compacted_message_count=len(old_msgs),
                summary=previous_summary,
                messages=fallback_messages,
            )
