import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
from openai import RateLimitError

from ops_pilot.rag.embeddings import AsyncEmbeddingClient, AsyncRerankClient, RerankItem
from ops_pilot.rag.hybrid_retriever import HybridRetriever, SearchMode
from ops_pilot.rag.query_rewriter import AsyncQueryRewriter
from ops_pilot.rag.vector_store import PGVectorStore, SearchHit


class _CachedEmbeddingClient:
    """评测专用代理：同一条 Query 只算 1 次 Embedding（60 次 -> 20 次），并带 429 退避重试。
    同时记录每条 Query 的真实 Embedding 耗时，保证 V1 / V1.5 / V2 端到端延迟对比 100% 公平。
    """

    def __init__(self, inner: AsyncEmbeddingClient) -> None:
        self._inner = inner
        self._cache: dict[str, tuple[list[float], float]] = {}
        self.last_cached_emb_ms: float = 0.0

    async def embed_query(self, text: str) -> list[float]:
        if text in self._cache:
            vec, emb_ms = self._cache[text]
            self.last_cached_emb_ms = emb_ms
            return vec

        self.last_cached_emb_ms = 0.0
        for attempt in range(4):
            try:
                t0 = time.perf_counter()
                vec = await self._inner.embed_query(text)
                emb_ms = (time.perf_counter() - t0) * 1000
                self._cache[text] = (vec, emb_ms)
                return vec
            except RateLimitError:
                if attempt == 3:
                    raise
                wait_s = 5 * (attempt + 1)
                print(f"  [Embedding 429 限流] 等待 {wait_s}s 后重试...")
                await asyncio.sleep(wait_s)
        raise RuntimeError("Unreachable")


class _RetryingRerankClient:
    """评测专用 Rerank 代理：遇 429 自动退避重试，且记录纯 API 耗时（剔除限流等待时间）。"""

    def __init__(self, inner: AsyncRerankClient) -> None:
        self._inner = inner
        self.last_sleep_ms: float = 0.0

    async def rerank(self, query: str, documents: list[str], top_n: int = 5) -> list[RerankItem]:
        self.last_sleep_ms = 0.0
        for attempt in range(4):
            try:
                return await self._inner.rerank(query=query, documents=documents, top_n=top_n)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 429 or attempt == 3:
                    raise
                wait_s = 5 * (attempt + 1)
                print(f"  [Rerank 429 限流] 等待 {wait_s}s 后重试...")
                t_sleep = time.perf_counter()
                await asyncio.sleep(wait_s)
                self.last_sleep_ms += (time.perf_counter() - t_sleep) * 1000
        raise RuntimeError("Unreachable")


async def evaluate_mode(
    retriever: HybridRetriever,
    emb_proxy: _CachedEmbeddingClient,
    rerank_proxy: _RetryingRerankClient,
    cases: list[dict[str, Any]],
    mode: SearchMode,
    top_k: int = 5,
    candidate_k: int = 15,
) -> dict[str, Any]:
    hit1 = 0
    hit3 = 0
    hit5 = 0
    mrr_sum = 0.0
    bad_cases: list[dict[str, Any]] = []
    total_latency_ms = 0.0
    ranks: dict[str, int | None] = {}

    for case in cases:
        emb_proxy.last_cached_emb_ms = 0.0
        rerank_proxy.last_sleep_ms = 0.0
        t0 = time.perf_counter()
        hits: list[SearchHit] = await retriever.search(
            query=case["query"],
            top_k=top_k,
            mode=mode,
            candidate_k=candidate_k,
        )
        raw_ms = (time.perf_counter() - t0) * 1000
        # 命中缓存时补回真实的 Embedding 耗时，剔除 429 限流睡眠时间，得到真实公平的 E2E 延迟
        e2e_ms = raw_ms + emb_proxy.last_cached_emb_ms - rerank_proxy.last_sleep_ms

        expect = case["expected_doc_id"]
        rank = next((i for i, h in enumerate(hits, start=1) if h.doc_id == expect), None)
        if rank is not None:
            hit5 += rank <= 5
            hit3 += rank <= 3
            hit1 += rank == 1
            mrr_sum += 1.0 / rank

        total_latency_ms += max(e2e_ms, 0.0)
        ranks[case["id"]] = rank
        if rank != 1:
            bad_cases.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "query": case["query"],
                    "expected_doc_id": expect,
                    "top3": [(h.doc_id, round(h.score, 4)) for h in hits[:3]],
                    "rank": rank,
                },
            )

    n = len(cases)
    return {
        "mode": mode,
        "hit1": f"{hit1}/{n} ({hit1 / n * 100:.1f}%)",
        "hit3": f"{hit3}/{n} ({hit3 / n * 100:.1f}%)",
        "hit5": f"{hit5}/{n} ({hit5 / n * 100:.1f}%)",
        "mrr": f"{mrr_sum / n:.4f}",
        "avg_latency": f"{total_latency_ms / n:.1f}ms",
        "ranks": ranks,
        "bad_cases": bad_cases,
    }


async def demo_query_rewriter() -> None:
    rewriter = AsyncQueryRewriter()
    samples = [
        (
            "那它的冷却水流量下限是多少？",
            [
                "用户：MTR-300 主轴电机报 ERR_COOL_04 过热告警怎么办？",
                "助手：请优先核查 MTR-300 冷却水循环回路是否堵塞或流量不足。",
            ],
        ),
        (
            "屏幕老显示 -27648 动都不动，是不是线断了？",
            None,
        ),
    ]
    print("\n=== AsyncQueryRewriter 实测（多轮指代消解 + 口语保码改写）===")
    for query, history in samples:
        t0 = time.perf_counter()
        rewritten = await rewriter.rewrite(query, history=history)
        ms = int((time.perf_counter() - t0) * 1000)
        tag = "多轮指代" if history else "单轮口语"
        print(f"[{tag}] ({ms}ms)\n  原句: {query}\n  改写: {rewritten}")


async def main() -> None:
    path = Path(__file__).resolve().parents[1] / "data" / "eval" / "rag_eval_20.json"
    cases: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))

    emb_proxy = _CachedEmbeddingClient(AsyncEmbeddingClient())
    rerank_proxy = _RetryingRerankClient(AsyncRerankClient())
    retriever = HybridRetriever(
        store=PGVectorStore(),
        emb_client=emb_proxy,  # type: ignore[arg-type]
        rerank_client=rerank_proxy,  # type: ignore[arg-type]
    )
    count = await retriever.build_bm25_index()
    print(f"已加载 {count} 条分片进内存 BM25，开始评测 {len(cases)} 道工业排障题...\n")

    modes: list[tuple[str, SearchMode]] = [
        ("V1 纯向量", "vector"),
        ("纯 BM25", "bm25"),
        ("V1.5 混合 RRF", "hybrid_rrf"),
        ("V2 混合 RRF+Rerank", "hybrid_rrf_rerank"),
    ]

    results: list[tuple[str, dict[str, Any]]] = []
    for label, mode in modes:
        print(f"正在评测：{label} ({mode}) ...")
        res = await evaluate_mode(
            retriever,
            emb_proxy,
            rerank_proxy,
            cases,
            mode=mode,
            top_k=5,
            candidate_k=15,
        )
        results.append((label, res))

    # 1. Markdown 消融对比总表（可直接贴入 README / 简历）
    print("\n=== 工业 RAG 20 题消融实验对比表 ===")
    print("| 检索策略 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Avg Latency |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for label, res in results:
        print(
            f"| {label} | {res['hit1']} | {res['hit3']} | {res['hit5']} "
            f"| {res['mrr']} | {res['avg_latency']} |"
        )

    # 2. 追踪 V1 所有非 Top-1 Bad Case 在 4 个模式下的排名跃升轨迹
    v1_bad_ids = [bc["id"] for bc in results[0][1]["bad_cases"]]
    if v1_bad_ids:
        case_map = {c["id"]: c for c in cases}
        print(f"\n=== V1 Bad Cases 翻盘轨迹 ({len(v1_bad_ids)} 条) ===")
        header = "| 题号 | 类别 | 预期文档 | " + " | ".join(label for label, _ in results) + " |"
        sep = "| :---: | :---: | :--- | " + " | ".join(":---:" for _ in results) + " |"
        print(header)
        print(sep)
        for qid in v1_bad_ids:
            c = case_map[qid]
            rank_cells = [
                f"#{res['ranks'][qid]}" if res["ranks"][qid] is not None else "Miss"
                for _, res in results
            ]
            print(
                f"| {qid} | {c['category']} | {c['expected_doc_id']} | "
                + " | ".join(rank_cells)
                + " |"
            )

    # 3. 展示 V2 最终剩余的非 Top-1 Bad Case（如有）
    v2_bad = results[-1][1]["bad_cases"]
    if v2_bad:
        print(f"\n=== V2 剩余非 Top-1 Bad Cases ({len(v2_bad)} 条) ===")
        for bc in v2_bad:
            print(f"[{bc['id']}][{bc['category']}] rank={bc['rank']} | {bc['query']}")
            print(f"   预期: {bc['expected_doc_id']} | 实际 Top-3: {bc['top3']}")
    else:
        print("\n=== V2 剩余非 Top-1 Bad Cases: 0 条（全部 Top-1 命中！）===")

    # 4. 顺手实测 AsyncQueryRewriter
    await demo_query_rewriter()


if __name__ == "__main__":
    asyncio.run(main())
