import asyncio
import time
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from ops_pilot.config import settings
from ops_pilot.memory.compaction import ContextCompactor
from ops_pilot.memory.long_term import LongTermMemoryManager, MemoryRecord
from ops_pilot.rag.hybrid_retriever import HybridRetriever
from ops_pilot.rag.query_rewriter import AsyncQueryRewriter
from ops_pilot.rag.vector_store import SearchHit

_AGENTIC_RAG_SYSTEM_PROMPT = (
    "你是一名资深工业设备故障诊断与运维专家\n"
    "以下是你要严格遵循的4 条硬规则：\n"
    "1.严格基于提供的【知识库检索证据】与【跨会话长期记忆】作答，严禁编造证据中不存在的设备型号、阈值、料号或故障码；\n"
    "2.关键结论与排查步骤后必须用方括号标注来源文档 ID（如 [inc-2026-005]、[manual-vfd-800]），引用产线动态记忆时标注 [长期记忆]；\n"
    "3.若【跨会话长期记忆】包含工程师的汇报/输出偏好，严格按偏好组织回答；\n"
    "4.回复简洁、分点清晰，直接指导一线排障。"
)


class AgenticRAGResponse(BaseModel):
    answer: str = Field(..., description="回答")
    abstained: bool = Field(default=False, description="是否触发诚实拒答")
    rewritten_query: str | None = Field(default=None, description="是否执行过改写及改写文本")
    search_attempts: int = Field(default=1, description="检索轮次：1 次直通或 2 次重搜")
    top_score: float = Field(default=0.0, description="最终采用那轮的最高 Rerank 分")
    citations: list[str] = Field(default_factory=list, description="去重保序的引用 doc_id 列表")
    recalled_memories: list[str] = Field(default_factory=list, description="召回的长期记忆文本列表")
    latency_ms: int = Field(default=0, description="耗时")


def _extract_history_lines(history: list[dict[str, Any]], max_turns: int = 4) -> list[str]:
    lines: list[str] = []
    for msg in history:
        role = msg.get("role")
        content = msg.get("content")
        if role and role in ("user", "assistant") and isinstance(content, str) and content.strip():
            lines.append(f"{role}: {content.strip()}")
    return lines[-max_turns:]


def _build_grounded_user_prompt(
    query: str, hits: list[SearchHit], memories: list[MemoryRecord]
) -> str:
    sections: list[str] = []
    if memories:
        mem_lines = "\n".join(f"- [{m.memory_type}] {m.content}" for m in memories)
        sections.append(f"【跨会话长期记忆】\n{mem_lines}")
    if hits:
        hit_lines = "\n".join(
            f"[证据{i} | doc_id={h.doc_id} | 设备={h.device_model} | 章节={h.section_title} | 相关度={h.score:.2f}]\n{h.content}"
            for i, h in enumerate(hits, start=1)
        )
        sections.append(f"【知识库检索证据】\n{hit_lines}")
    sections.append(f"【用户当前问题】\n{query}")
    return "\n\n".join(sections)


def _build_abstention_answer(query: str, rewritten_query: str | None = None) -> str:
    detail = f"（改写后检索词：{rewritten_query}）" if rewritten_query else ""
    return (
        "当前知识库与跨会话长期记忆中暂无关于该问题的充分依据，"
        "为避免误导现场运维操作，拒绝编造排查参数或步骤。\n"
        f"- 已尝试检索：{query}{detail}\n"
        "- 建议：请核对设备型号/故障码拼写，或联系设备工程师人工排查并补充对应手册至知识库。"
    )


class AgenticRAGService:
    def __init__(
        self,
        retriever: HybridRetriever,
        rewriter: AsyncQueryRewriter,
        memory_manager: LongTermMemoryManager | None = None,
        compactor: ContextCompactor | None = None,
        llm_client: AsyncOpenAI | None = None,
        model: str | None = None,
        min_confidence: float = 0.45,
        evidence_min_score: float = 0.25,
        top_k: int = 5,
    ) -> None:
        self._retriever = retriever
        self._rewriter = rewriter
        self._memory_manager = memory_manager
        self._compactor = compactor
        self._llm_client = llm_client or AsyncOpenAI(
            api_key=settings.llm_api_key, base_url=settings.llm_base_url
        )
        self._model = model or settings.llm_model
        self._min_confidence = min_confidence
        self._evidence_min_score = evidence_min_score
        self._top_k = top_k

    async def _recall_memories(self, namespace: str | None, query: str) -> list[MemoryRecord]:
        if not namespace or self._memory_manager is None:
            return []
        return await self._memory_manager.recall(
            namespace=namespace, query=query, top_k=3, min_score=0.45
        )

    async def ask(
        self,
        query: str,
        *,
        namespace: str | None = None,
        history: list[dict[str, Any]] | None = None,
        device_model: str | None = None,
        doc_type: str | None = None,
    ) -> AgenticRAGResponse:
        # Step 1（计时 + 多轮历史处理）
        t0 = time.perf_counter()
        search_query = query.strip()
        rewritten_query: str | None = None
        history_lines: list[str] = []

        if history:
            history_lines = _extract_history_lines(history=history)
        if history_lines:
            candidate = await self._rewriter.rewrite(
                query=search_query,
                history=history_lines,
            )
            if candidate and candidate != search_query:
                search_query = candidate
                rewritten_query = candidate

        # Step 2（asyncio.gather 并发检索知识库 + 长期记忆！）
        hits, memories = await asyncio.gather(
            self._retriever.search(
                query=search_query,
                top_k=self._top_k,
                mode="hybrid_rrf_rerank",
                device_model=device_model,
                doc_type=doc_type,
            ),
            self._recall_memories(namespace=namespace, query=search_query),
        )
        search_attempts = 1
        top_score = hits[0].score if hits else 0.0

        # Step 3（置信度质检门控 + 低分自主改写重搜）
        if top_score < self._min_confidence:
            retry_query = await self._rewriter.rewrite(
                query=query.strip(),
                history=history_lines or None,
            )
            if retry_query and retry_query != search_query:
                search_attempts = 2
                retry_hits = await self._retriever.search(
                    query=retry_query,
                    top_k=self._top_k,
                    mode="hybrid_rrf_rerank",
                    device_model=device_model,
                    doc_type=doc_type,
                )
                retry_top = retry_hits[0].score if retry_hits else 0.0
                if retry_top > top_score:
                    hits = retry_hits
                    top_score = retry_top
                    rewritten_query = retry_query
                elif rewritten_query is None:
                    rewritten_query = retry_query

        # Step 4（零幻觉诚实拒答门控）
        if top_score < self._min_confidence and not memories:
            return AgenticRAGResponse(
                answer=_build_abstention_answer(query.strip(), rewritten_query),
                abstained=True,
                rewritten_query=rewritten_query,
                search_attempts=search_attempts,
                top_score=top_score,
                latency_ms=int((time.perf_counter() - t0) * 1000),
            )

        # Step 5（过滤尾部噪音分片 + 组装上下文 + 可选短期压缩）
        valid_hits = [h for h in hits if h.score >= self._evidence_min_score]
        citations = list(dict.fromkeys(h.doc_id for h in valid_hits))

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _AGENTIC_RAG_SYSTEM_PROMPT},
        ]
        if history:
            # 过滤掉外部历史自带的 system，保证顶部只有唯一静态 _AGENTIC_RAG_SYSTEM_PROMPT（死保 Prompt Cache）
            messages.extend(msg for msg in history if msg.get("role") != "system")
            if self._compactor is not None:
                compacted = await self._compactor.compact_if_needed(messages)
                messages = compacted.messages

        messages.append(
            {
                "role": "user",
                "content": _build_grounded_user_prompt(query.strip(), valid_hits, memories),
            }
        )

        # Step 6（调生成 LLM 并返回结构化 AgenticRAGResponse）
        resp = await self._llm_client.chat.completions.create(
            model=self._model,
            temperature=0.0,
            max_tokens=800,
            messages=messages,  # type: ignore[arg-type]
        )
        answer = (resp.choices[0].message.content or "").strip()
        return AgenticRAGResponse(
            answer=answer,
            abstained=False,
            rewritten_query=rewritten_query,
            search_attempts=search_attempts,
            top_score=top_score,
            citations=citations,
            recalled_memories=[m.content for m in memories],
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
