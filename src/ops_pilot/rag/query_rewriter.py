from typing import Any

from openai import AsyncOpenAI, OpenAIError

from ops_pilot.config import settings

_REWRITE_SYSTEM_PROMPT = (
    "将口语化运维问题改写为精确的工业知识库检索查询；"
    "若提供了对话历史，必须消解“它 / 这台设备 / 刚才那个”等指代，补全具体设备型号或部件；"
    "严格原样保留原文中的全部故障码、设备型号、备件号与精确数值（如 ERR_COOL_04、-27648、818V、4~20mA），绝不删改或编造；"
    "只输出改写后的 1 句检索文本，不要解释、不要加引号。"
)


class AsyncQueryRewriter:
    def __init__(
        self, api_key: str | None = None, base_url: str | None = None, model: str | None = None
    ):
        self._client = AsyncOpenAI(
            api_key=api_key or settings.llm_api_key, base_url=base_url or settings.llm_base_url
        )
        self._model = model or settings.llm_model

    async def rewrite(self, query: str, history: list[str] | None = None) -> str:
        if not query.strip():
            return query
        if history:
            recent = "\n".join(f"- {item}" for item in history[-4:])
            user_content = f"最近对话历史：\n{recent}\n\n当前待改写问题：\n{query}"
        else:
            user_content = f"当前待改写问题：\n{query}"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        try:
            resp = await self._client.chat.completions.create(
                model=self._model,
                temperature=0.0,
                max_tokens=128,
                messages=messages,
            )
            rewritten = (resp.choices[0].message.content or "").strip()
            return rewritten or query
        except (OpenAIError, TimeoutError, ValueError, IndexError):
            return query
