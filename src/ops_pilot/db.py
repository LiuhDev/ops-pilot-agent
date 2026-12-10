"""PostgreSQL + pgvector 异步数据库连接与表结构初始化。"""

import psycopg
from pgvector.psycopg import register_vector_async

from ops_pilot.config import settings


async def get_connection() -> psycopg.AsyncConnection:
    """获取一个已注册 pgvector 类型编解码器的异步连接（使用方需配合 async with 关闭）。"""
    conn = await psycopg.AsyncConnection.connect(settings.database_url)
    await register_vector_async(conn)
    return conn


async def init_kb_schema() -> None:
    """幂等初始化 pgvector 扩展、kb_chunks 知识库分片表与 HNSW 向量索引。"""
    dim = settings.embedding_dim
    async with await psycopg.AsyncConnection.connect(settings.database_url) as conn:
        # 1. 先启用 vector 扩展并提交（必须在创建 VECTOR 列和 register_vector 之前）
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        await conn.commit()

        # 2. 创建知识库分片表（元数据 + 文本 + 1024 维向量）
        await conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS kb_chunks (
                id BIGSERIAL PRIMARY KEY,
                doc_id TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                device_model TEXT NOT NULL,
                section_title TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding VECTOR({dim}),
                created_at TIMESTAMPTZ DEFAULT NOW()
            );
            """
        )

        # 3. 建元数据过滤索引 + HNSW 余弦距离索引
        await conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_kb_chunks_device_model
                ON kb_chunks (device_model, doc_type);
            """
        )

        await conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_kb_chunks_embedding_hnsw
                ON kb_chunks USING hnsw (embedding vector_cosine_ops);
            """
        )

        await conn.commit()


async def init_memory_schema() -> None:
    dim = settings.embedding_dim
    async with await psycopg.AsyncConnection.connect(settings.database_url) as conn:
        # 1. 先启用 vector 扩展并提交（必须在创建 VECTOR 列和 register_vector 之前）
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        await conn.commit()

        await conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS agent_memories(
                id BIGSERIAL PRIMARY KEY,
                namespace TEXT NOT NULL,
                memory_type TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding VECTOR({dim}),
                is_active BOOLEAN NOT NULL DEFAULT TRUE,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                updated_at TIMESTAMPTZ DEFAULT NOW()
            );
            """
        )

        await conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_agent_memories_ns_active
                ON agent_memories (namespace, is_active)
            """
        )

        await conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_agent_memories_embedding_hnsw
                ON agent_memories USING hnsw (embedding vector_cosine_ops)
            """
        )

        await conn.commit()
