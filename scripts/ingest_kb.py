import asyncio
import time
from pathlib import Path

from ops_pilot.db import init_kb_schema
from ops_pilot.rag.chunker import load_all_kb_chunks
from ops_pilot.rag.embeddings import AsyncEmbeddingClient
from ops_pilot.rag.vector_store import PGVectorStore


async def main():
    t0 = time.perf_counter()
    store = PGVectorStore()
    await init_kb_schema()
    chunks = load_all_kb_chunks(Path(__file__).resolve().parents[1] / "data" / "kb")
    doc_count = len({c.doc_id for c in chunks})
    vectors = await AsyncEmbeddingClient().embed_texts([c.content for c in chunks])
    written = await store.upsert_chunks(chunks, vectors)
    total_in_db = await store.count_chunks()
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    print(
        f"入库完成！文档数={doc_count}, 本次写入分片={written}, "
        f"库内总分片={total_in_db}, 耗时={elapsed_ms}ms"
    )


if __name__ == "__main__":
    asyncio.run(main())
