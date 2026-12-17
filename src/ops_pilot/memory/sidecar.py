import asyncio
import contextlib
from typing import Any

from openai import AsyncOpenAI, OpenAIError
from pydantic import BaseModel, Field, ValidationError

from ops_pilot.config import settings
from ops_pilot.memory.long_term import (
    ConsolidationResult,
    LongTermMemoryManager,
    MemoryType,
)

_EXTRACT_SYSTEM_PROMPT = (
    "你的职责是：从一段工业排障对话中，仅提取值得跨会话长期记忆的新动态事实、已执行的维修/工单操作或工程师交互偏好（最多 3 条）\n"
    "纯静态手册知识问答（如“4~20mA 断线阈值是多少”）无任何现场状态变化 → 必须返回空列表\n"
    'memory_type 只能取 "semantic"（设备现状/规则变更）、"episodic"（已确认故障处置或已签发工单经历）、"preference"（工程师汇报习惯）\n'
    '仅输出合法 JSON：{"facts": [{"memory_type": "semantic|episodic|preference", "content": "..."}]}'
)


class CandidateFact(BaseModel):
    memory_type: MemoryType
    content: str = Field(..., min_length=1)


class ExtractedFacts(BaseModel):
    facts: list[CandidateFact] = Field(default_factory=list)


class AsyncMemorySidecar:
    def __init__(
        self,
        memory_manager: LongTermMemoryManager,
        llm_client: AsyncOpenAI | None = None,
        model: str | None = None,
    ):
        self._memory_manager = memory_manager
        self._llm_client = llm_client or AsyncOpenAI(
            api_key=settings.llm_api_key, base_url=settings.llm_base_url
        )
        self._model = model or settings.llm_model
        self._pending_tasks: set[asyncio.Task[Any]] = set()
        self._ns_locks: dict[str, asyncio.Lock] = {}

    async def extract_facts(
        self, query: str, report: str, execution_result: str = ""
    ) -> list[CandidateFact]:
        if not query.strip():
            return []
        user_prompt = (
            f"用户的问题：{query}\n"
            f"现有报告内容：{report[:800]}\n"
            f"执行工单结果：{execution_result if execution_result else '无执行结果'}"
        )
        try:
            resp = await self._llm_client.chat.completions.create(
                model=self._model,
                temperature=0.0,
                max_tokens=400,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": _EXTRACT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            raw = (resp.choices[0].message.content or "").strip()
            return ExtractedFacts.model_validate_json(raw).facts
        except (OpenAIError, TimeoutError, ValidationError, ValueError, IndexError):
            return []

    async def _process_turn(
        self, namespace: str, query: str, report: str, execution_result: str = ""
    ) -> list[ConsolidationResult]:
        facts: list[CandidateFact] = await self.extract_facts(
            query=query, report=report, execution_result=execution_result
        )
        if not facts:
            return []
        lock = self._ns_locks.setdefault(namespace, asyncio.Lock())
        results: list[ConsolidationResult] = []
        async with lock:
            for fact in facts:
                res = await self._memory_manager.consolidate_and_save(
                    namespace=namespace,
                    candidate_fact=fact.content,
                    memory_type=fact.memory_type,
                )
                results.append(res)
        return results

    def enqueue_turn(
        self, *, namespace: str, query: str, report: str, execution_result: str = ""
    ) -> asyncio.Task[list[ConsolidationResult]]:
        task = asyncio.create_task(self._process_turn(namespace, query, report, execution_result))
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return task

    async def drain(self, timeout: float = 5.0) -> None:
        tasks = list(self._pending_tasks)
        if not tasks:
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=timeout,
            )
