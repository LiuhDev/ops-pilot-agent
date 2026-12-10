import logging
import re
from typing import Literal

import jieba
from rank_bm25 import BM25Okapi

from ops_pilot.rag.embeddings import AsyncEmbeddingClient, AsyncRerankClient
from ops_pilot.rag.vector_store import PGVectorStore, SearchHit

jieba.setLogLevel(logging.WARNING)
SearchMode = Literal["vector", "bm25", "hybrid_rrf", "hybrid_rrf_rerank"]

_INDUSTRIAL_TOKEN_RE = re.compile(
    r"(?:-\d+(?:\.\d+)?)"  # 1. 负数，如 -27648、-10.5
    r"|(?:[A-Za-z0-9]+(?:[_~-][A-Za-z0-9]+)+)"  # 2. 含 _ / ~ / - 的编码与范围，如 ERR_COOL_04、MTR-300、PLC-S7-1500、4~20mA
    r"|(?:\d+(?:\.\d+)?[A-Za-z°Ω%]+)"  # 3. 带单位的精确数值，如 818V、3.6mA、85°C、20MΩ
    r"|(?:[A-Za-z]+[0-9]+[A-Za-z0-9]*)"  # 4. 字母+数字代号，如 NB52、S7
)

_VALID_WORD_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")


def tokenize_industrial(text: str) -> list[str]:
    """混合分词器"""

    tokens: list[str] = _INDUSTRIAL_TOKEN_RE.findall(text)
    tokens = [token.strip().lower() for token in tokens]

    jieba_tokens: list[str] = [
        tok.strip().lower()
        for tok in jieba.lcut_for_search(text)
        if tok.strip() and _VALID_WORD_RE.search(tok)
    ]

    return tokens + jieba_tokens


class BM25Index:
    def __init__(self, chunks: list[SearchHit]) -> None:
        self._chunks: list[SearchHit] = chunks
        tokenized_corpus = [tokenize_industrial(c.content) for c in self._chunks]
        self._bm25 = None if not tokenized_corpus else BM25Okapi(tokenized_corpus)

    def search(
        self,
        query: str,
        top_k: int = 15,
        device_model: str | None = None,
        doc_type: str | None = None,
    ) -> list[SearchHit]:
        if not query:
            return []
        query_tokens = tokenize_industrial(query)
        if self._bm25 is None or not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        results: list[SearchHit] = []
        for chunk, score in zip(self._chunks, scores, strict=True):
            if score <= 0.0:
                continue
            if device_model and chunk.device_model != device_model:
                continue
            if doc_type and chunk.doc_type != doc_type:
                continue
            results.append(chunk.model_copy(update={"score": float(score)}))
        results.sort(key=lambda c: c.score, reverse=True)
        return results[:top_k]


def rrf_fuse(rankings: list[list[SearchHit]], top_k: int = 15, k: int = 60) -> list[SearchHit]:
    rrf_scores: dict[int, float] = {}  # 累加的RRF分数
    hit_map: dict[int, SearchHit] = {}  # 首次见到的SearchHit

    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + (1.0 / (k + rank))
            hit_map.setdefault(hit.chunk_id, hit)
    ordered = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    return [hit_map[cid].model_copy(update={"score": score}) for cid, score in ordered]


class HybridRetriever:
    def __init__(
        self,
        store: PGVectorStore,
        emb_client: AsyncEmbeddingClient,
        rerank_client: AsyncRerankClient,
        bm25_index: BM25Index | None = None,
    ):
        self._store = store
        self._emb_client = emb_client
        self._rerank_client = rerank_client
        self._bm25_index = bm25_index

    async def build_bm25_index(self) -> int:
        """从 PGVector fetch_all_chunks() 拉全量分片构建内存 BM25Index（并返回索引分片数）"""
        chunks: list[SearchHit] = await self._store.fetch_all_chunks()
        self._bm25_index = BM25Index(chunks)
        return len(chunks)

    async def search(
        self,
        query: str,
        top_k: int = 5,
        mode: SearchMode = "hybrid_rrf_rerank",
        candidate_k: int = 15,
        device_model: str | None = None,
        doc_type: str | None = None,
    ) -> list[SearchHit]:
        if mode != "vector" and self._bm25_index is None:
            await self.build_bm25_index()
        if mode != "bm25":
            qvec = await self._emb_client.embed_query(query)
        match mode:
            case "vector":
                return await self._store.vector_search(
                    query_embedding=qvec, top_k=top_k, device_model=device_model, doc_type=doc_type
                )
            case "bm25":
                return self._bm25_index.search(
                    query=query, top_k=top_k, device_model=device_model, doc_type=doc_type
                )
            case "hybrid_rrf":
                vec_hits = await self._store.vector_search(
                    query_embedding=qvec,
                    top_k=candidate_k,
                    device_model=device_model,
                    doc_type=doc_type,
                )
                bm25_hits = self._bm25_index.search(
                    query=query, top_k=candidate_k, device_model=device_model, doc_type=doc_type
                )
                return rrf_fuse([vec_hits, bm25_hits], top_k=top_k)
            case "hybrid_rrf_rerank":
                recall_k = max(candidate_k, top_k)
                vec_hits = await self._store.vector_search(
                    query_embedding=qvec,
                    top_k=candidate_k,
                    device_model=device_model,
                    doc_type=doc_type,
                )
                bm25_hits = self._bm25_index.search(
                    query=query, top_k=candidate_k, device_model=device_model, doc_type=doc_type
                )
                candidates = rrf_fuse([vec_hits, bm25_hits], top_k=recall_k)
                if not candidates:
                    return []
                reranked = await self._rerank_client.rerank(
                    query, [c.content for c in candidates], top_n=top_k
                )
                return [
                    candidates[item.index].model_copy(update={"score": item.score})
                    for item in reranked
                ]
            case _:
                raise ValueError(f"Unsupported search mode: {mode}")
