from pgvector import Vector
from pydantic import BaseModel, Field

from ops_pilot.db import get_connection
from ops_pilot.rag.chunker import Chunk


class SearchHit(BaseModel):
    chunk_id: int = Field(..., description="分块id")
    doc_id: str = Field(..., description="文档id")
    doc_type: str = Field(..., description="文档类型")
    device_model: str = Field(..., description="设备模型")
    section_title: str = Field(..., description="分段标题")
    content: str = Field(..., description="已拼接上下文前缀面包屑的完整文本")
    score: float = Field(default=0.0, description="分数")


class PGVectorStore:
    async def upsert_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("数量不匹配")
        if not chunks:
            return 0
        doc_ids = sorted({c.doc_id for c in chunks})
        async with await get_connection() as conn:
            await conn.execute("DELETE from kb_chunks where doc_id = ANY(%s);", (doc_ids,))
            rows = [
                (c.doc_id, c.doc_type, c.device_model, c.section_title, c.content, Vector(emb))
                for c, emb in zip(chunks, embeddings, strict=True)
            ]
            async with conn.cursor() as cur:
                await cur.executemany(
                    """
                    INSERT INTO kb_chunks
                        (doc_id, doc_type, device_model, section_title, content, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s);
                    """,
                    rows,
                )
            await conn.commit()
        return len(chunks)

    async def vector_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        device_model: str | None = None,
        doc_type: str | None = None,
    ) -> list[SearchHit]:
        qvec = Vector(query_embedding)
        async with await get_connection() as conn:
            cur = await conn.execute(
                """
                SELECT id, doc_id, doc_type, device_model, section_title, content,
                    1 - (embedding <=> %s) AS score
                FROM kb_chunks
                WHERE (%s::text IS NULL OR device_model = %s)
                    AND (%s::text IS NULL OR doc_type = %s)
                ORDER BY embedding <=> %s ASC
                LIMIT %s;
                """,
                (qvec, device_model, device_model, doc_type, doc_type, qvec, top_k),
            )
            rows = await cur.fetchall()
        return [
            SearchHit(
                chunk_id=int(r[0]),
                doc_id=r[1],
                doc_type=r[2],
                device_model=r[3],
                section_title=r[4],
                content=r[5],
                score=float(r[6]),
            )
            for r in rows
        ]

    async def count_chunks(self) -> int:
        async with await get_connection() as conn:
            cur = await conn.execute("SELECT COUNT(*) FROM kb_chunks;")
            row = await cur.fetchone()
        return int(row[0]) if row else 0

    async def fetch_all_chunks(self) -> list[SearchHit]:
        async with await get_connection() as conn:
            cur = await conn.execute(
                """
                SELECT id, doc_id, doc_type, device_model, section_title, content
                FROM kb_chunks
                ORDER BY id ASC;
                """,
            )
            rows = await cur.fetchall()
        return [
            SearchHit(
                chunk_id=int(r[0]),
                doc_id=r[1],
                doc_type=r[2],
                device_model=r[3],
                section_title=r[4],
                content=r[5],
            )
            for r in rows
        ]
