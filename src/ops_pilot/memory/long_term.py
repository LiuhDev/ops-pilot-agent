from typing import Literal

from openai import AsyncOpenAI, OpenAIError
from pgvector import Vector
from pydantic import BaseModel, Field, ValidationError

from ops_pilot.config import settings
from ops_pilot.db import get_connection
from ops_pilot.rag.embeddings import AsyncEmbeddingClient

MemoryType = Literal["semantic", "episodic", "preference"]
ConsolidationAction = Literal["ADD", "UPDATE", "DELETE", "NOOP"]

_CONSOLIDATION_SYSTEM_PROMPT = (
    "4 种动作定义如下\n"
    "ADD：全新且不冲突的新事实\n"
    "UPDATE：与旧记忆 target_id 属同一事实的演化/修正/补充 → 更新 target_id 正文并重算新向量（更新 updated_at）\n"
    "DELETE：新事实明确推翻/作废旧记忆 target_id（如“停机红线已解除”） → 对 target_id 执行软删除\n"
    "NOOP：语义完全重复、无新增信息量\n"
    "合法 JSON：\n"
    '{"action": "ADD|UPDATE|DELETE|NOOP", "target_id": null, "merged_content": "...", "reason": "..."}'
    "规则：1) target_id 必须严格取自【已有相似记忆】中的真实 id，ADD/NOOP 时填 null；2) UPDATE 时 merged_content 必须输出融合旧记忆与新事实后的完整精确陈述（严禁丢失设备型号与数值）；3) 仅输出合法 JSON，禁止任何额外解释。"
)


class MemoryRecord(BaseModel):
    id: int = Field(..., description="记忆id")
    namespace: str = Field(..., description="命名空间")
    memory_type: MemoryType = Field(..., description="记忆类型")
    content: str = Field(..., description="记忆内容")
    score: float = Field(default=0.0, description="评分")
    is_active: bool = Field(default=True, description="是否激活")


class ConsolidationDecision(BaseModel):
    action: ConsolidationAction = Field(..., description="操作")
    target_id: int | None = Field(default=None, description="目标id")
    merged_content: str = Field(default="", description="融合内容")
    reason: str = Field(default="", description="原因")


class ConsolidationResult(BaseModel):
    action: ConsolidationAction = Field(..., description="操作")
    memory_id: int | None = Field(default=None, description="记忆id")
    content: str = Field(default="", description="记忆内容")
    reason: str = Field(default="", description="原因")
    used_llm: bool = Field(default=False, description="是否使用llm")


class PGMemoryStore:
    async def add(
        self,
        namespace: str,
        memory_type: MemoryType,
        content: str,
        embedding: list[float],
    ) -> int:
        async with await get_connection() as conn:
            cur = await conn.execute(
                """
                INSERT INTO agent_memories
                    (namespace, memory_type, content, embedding)
                VALUES (%s, %s, %s, %s)
                RETURNING id;
                """,
                (namespace, memory_type, content, Vector(embedding)),
            )
            row = await cur.fetchone()
            await conn.commit()
        return int(row[0])

    async def update(
        self,
        memory_id: int,
        namespace: str,
        content: str,
        embedding: list[float],
    ) -> bool:
        async with await get_connection() as conn:
            cur = await conn.execute(
                """
                UPDATE agent_memories SET content = %s, embedding = %s, updated_at = NOW()
                WHERE id = %s and namespace = %s and is_active = TRUE;
                """,
                (content, Vector(embedding), memory_id, namespace),
            )
            rowcount = cur.rowcount
            await conn.commit()
        return rowcount > 0

    async def soft_delete(self, memory_id: int, namespace: str) -> bool:
        async with await get_connection() as conn:
            cur = await conn.execute(
                """
                UPDATE agent_memories SET is_active = FALSE, updated_at = NOW()
                WHERE id = %s and namespace = %s and is_active = TRUE;
                """,
                (memory_id, namespace),
            )
            rowcount = cur.rowcount
            await conn.commit()
        return rowcount > 0

    async def search(
        self,
        namespace: str,
        query_embedding: list[float],
        top_k: int = 5,
        memory_type: MemoryType | None = None,
    ) -> list[MemoryRecord]:
        qvec = Vector(query_embedding)
        async with await get_connection() as conn:
            cur = await conn.execute(
                """
                SELECT id, namespace, memory_type, content, 1 - (embedding <=> %s) as score, is_active
                FROM agent_memories
                WHERE namespace = %s
                    AND is_active = True
                    AND (%s::text is NULL OR memory_type = %s)
                ORDER BY embedding <=> %s ASC
                LIMIT %s;
                """,
                (qvec, namespace, memory_type, memory_type, qvec, top_k),
            )
            rows = await cur.fetchall()

        return [
            MemoryRecord(
                id=int(r[0]),
                namespace=r[1],
                memory_type=r[2],
                content=r[3],
                score=float(r[4]),
                is_active=r[5],
            )
            for r in rows
        ]

    async def list_active(self, namespace: str) -> list[MemoryRecord]:
        async with await get_connection() as conn:
            cur = await conn.execute(
                """
                SELECT id, namespace, memory_type, content, is_active
                FROM agent_memories
                WHERE namespace = %s
                    AND is_active = True
                ORDER BY id ASC;
                """,
                (namespace,),
            )
            rows = await cur.fetchall()

        return [
            MemoryRecord(
                id=int(r[0]), namespace=r[1], memory_type=r[2], content=r[3], is_active=r[4]
            )
            for r in rows
        ]

    async def clear_namespace(self, namespace: str) -> int:
        async with await get_connection() as conn:
            cur = await conn.execute(
                """
                DELETE FROM agent_memories
                WHERE namespace = %s;
                """,
                (namespace,),
            )
            deleted = max(cur.rowcount, 0)
            await conn.commit()
        return deleted


class LongTermMemoryManager:
    def __init__(
        self,
        store: PGMemoryStore,
        emb_client: AsyncEmbeddingClient,
        llm_client: AsyncOpenAI | None = None,
        model: str | None = None,
    ):
        self._store = store
        self._emb_client = emb_client
        self._llm_client = llm_client or AsyncOpenAI(
            api_key=settings.llm_api_key, base_url=settings.llm_base_url
        )
        self._model = model or settings.llm_model

    async def consolidate_and_save(
        self,
        namespace: str,
        candidate_fact: str,
        memory_type: MemoryType = "semantic",
        top_k_similar: int = 5,
    ) -> ConsolidationResult:
        fact = candidate_fact.strip()
        if not fact:
            return ConsolidationResult(action="NOOP")
        fact_qvec = await self._emb_client.embed_query(fact)
        existing = await self._store.search(
            namespace=namespace,
            query_embedding=fact_qvec,
            top_k=top_k_similar,
        )
        if not existing:
            memory_id = await self._store.add(
                namespace=namespace,
                memory_type=memory_type,
                content=fact,
                embedding=fact_qvec,
            )
            return ConsolidationResult(
                action="ADD",
                memory_id=memory_id,
                content=fact,
                reason="库中无相似记忆，直接新增",
                used_llm=False,
            )

        existing_lines = "\n".join(
            f"- [id={m.id}][type={m.memory_type}][sim={m.score:.2f}] {m.content}" for m in existing
        )
        user_prompt = (
            f"【已有相似记忆】\n{existing_lines}\n\n【新候选事实（type={memory_type}）】\n{fact}"
        )

        try:
            resp = await self._llm_client.chat.completions.create(
                model=self._model,
                temperature=0.0,
                max_tokens=400,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": _CONSOLIDATION_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            raw = (resp.choices[0].message.content or "").strip()
            decision = ConsolidationDecision.model_validate_json(raw)
        except (OpenAIError, TimeoutError, ValidationError, ValueError, IndexError):
            return ConsolidationResult(
                action="NOOP",
                reason="消解决策调用或解析失败，优雅降级跳过",
                used_llm=True,
            )

        valid_ids = {m.id for m in existing}

        match decision.action:
            case "NOOP":
                return ConsolidationResult(
                    action="NOOP",
                    reason=decision.reason,
                    used_llm=True,
                )
            case "ADD":
                text = decision.merged_content.strip() or fact
                vec = fact_qvec if text == fact else await self._emb_client.embed_query(text)
                memory_id = await self._store.add(
                    namespace=namespace,
                    memory_type=memory_type,
                    content=text,
                    embedding=vec,
                )
                return ConsolidationResult(
                    action="ADD",
                    memory_id=memory_id,
                    content=text,
                    reason=decision.reason,
                    used_llm=True,
                )
            case "UPDATE":
                text = decision.merged_content.strip() or fact
                vec = fact_qvec if text == fact else await self._emb_client.embed_query(text)
                # 防幻觉校验：target_id 不在候选列表里，安全降级为 ADD（不丢新事实）
                if decision.target_id not in valid_ids:
                    memory_id = await self._store.add(
                        namespace=namespace,
                        memory_type=memory_type,
                        content=text,
                        embedding=vec,
                    )
                    return ConsolidationResult(
                        action="ADD",
                        memory_id=memory_id,
                        content=text,
                        reason=f"UPDATE target_id={decision.target_id} 非法，安全降级为 ADD",
                        used_llm=True,
                    )
                await self._store.update(
                    memory_id=decision.target_id,
                    namespace=namespace,
                    content=text,
                    embedding=vec,
                )
                return ConsolidationResult(
                    action="UPDATE",
                    memory_id=decision.target_id,
                    content=text,
                    reason=decision.reason,
                    used_llm=True,
                )
            case "DELETE":
                # 防幻觉校验：target_id 不在候选列表里，安全降级为 NOOP（绝不误删）
                if decision.target_id not in valid_ids:
                    return ConsolidationResult(
                        action="NOOP",
                        reason=f"DELETE target_id={decision.target_id} 非法，安全降级为 NOOP",
                        used_llm=True,
                    )
                await self._store.soft_delete(
                    memory_id=decision.target_id,
                    namespace=namespace,
                )
                return ConsolidationResult(
                    action="DELETE",
                    memory_id=decision.target_id,
                    reason=decision.reason,
                    used_llm=True,
                )

    async def recall(
        self,
        namespace: str,
        query: str,
        top_k: int = 3,
        min_score: float = 0.45,
        memory_type: MemoryType | None = None,
    ) -> list[MemoryRecord]:
        if not query.strip():
            return []
        qvec = await self._emb_client.embed_query(query.strip())
        hits = await self._store.search(
            namespace=namespace,
            query_embedding=qvec,
            top_k=top_k,
            memory_type=memory_type,
        )
        return [h for h in hits if h.score >= min_score]
