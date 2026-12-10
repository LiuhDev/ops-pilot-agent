import pytest

from ops_pilot.rag.embeddings import RerankItem
from ops_pilot.rag.hybrid_retriever import (
    BM25Index,
    HybridRetriever,
    rrf_fuse,
    tokenize_industrial,
)
from ops_pilot.rag.vector_store import SearchHit


def _make_hit(
    chunk_id: int,
    doc_id: str,
    content: str,
    *,
    doc_type: str = "incident",
    device_model: str = "PLC-S7-1500",
    score: float = 0.0,
) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        doc_id=doc_id,
        doc_type=doc_type,
        device_model=device_model,
        section_title="测试章节",
        content=content,
        score=score,
    )


def test_tokenize_industrial_preserves_codes_and_chinese() -> None:
    """精确工业编码、负数与带单位数值不能被切碎，同时保留中文关键词"""
    text = "压力传感器屏幕显示 -27648，4~20mA 断线电流小于 3.6mA，主轴冲到 818V，触发 ERR_COOL_04（MTR-300）"
    tokens = tokenize_industrial(text)

    for expected in ("-27648", "4~20ma", "3.6ma", "818v", "err_cool_04", "mtr-300"):
        assert expected in tokens
    assert "传感器" in tokens
    assert "主轴" in tokens


def test_bm25_exact_code_and_metadata_filter() -> None:
    """BM25 精确命中 -27648，过滤零分噪音，且支持 device_model/doc_type 过滤"""
    chunks = [
        _make_hit(
            1,
            "inc-2026-008",
            "PLC 模拟量压力传感器断线导致通道显示溢出值 -27648，需检查 4~20mA 回路。",
            doc_type="incident",
            device_model="PLC-S7-1500",
        ),
        _make_hit(
            2,
            "manual-vfd-800",
            "变频器主轴减速直流母线过压保护阈值 800V，排查制动电阻。",
            doc_type="manual",
            device_model="VFD-800",
        ),
        _make_hit(
            3,
            "inc-2026-005",
            "主轴换刀急减速时直流母线冲到 818V 跳闸，更换制动电阻后恢复。",
            doc_type="incident",
            device_model="VFD-800",
        ),
    ]
    index = BM25Index(chunks)

    hits = index.search("压力传感器一直显示 -27648 是什么原因", top_k=5)
    assert hits
    assert hits[0].doc_id == "inc-2026-008"
    assert all(h.score > 0 for h in hits)

    # 元数据过滤：限定 VFD-800 + manual 时只返回手册
    filtered = index.search("直流母线 制动电阻", top_k=5, device_model="VFD-800", doc_type="manual")
    assert [h.doc_id for h in filtered] == ["manual-vfd-800"]

    # 空语料库不报除零异常
    assert BM25Index([]).search("任何查询") == []


def test_rrf_fuse_consensus_beats_single_rank1_and_no_mutation() -> None:
    """多路共识文档击败单路第 1，且数学分精确、不污染输入 SearchHit"""
    hit_a = _make_hit(10, "doc-a", "单路第1", score=0.95)
    hit_b = _make_hit(20, "doc-b", "双路共识", score=0.80)
    hit_c = _make_hit(30, "doc-c", "单路第2", score=0.70)

    vec_ranking = [hit_a, hit_b]
    bm25_ranking = [hit_b, hit_c]

    fused = rrf_fuse([vec_ranking, bm25_ranking], top_k=3, k=60)

    # hit_b 在两路分列第 2、第 1：1/62 + 1/61 > hit_a 的 1/61
    assert [h.chunk_id for h in fused] == [20, 10, 30]
    assert fused[0].score == pytest.approx(1.0 / 62 + 1.0 / 61)
    assert fused[1].score == pytest.approx(1.0 / 61)
    assert fused[2].score == pytest.approx(1.0 / 62)

    # 原始对象未被就地修改
    assert hit_a.score == 0.95
    assert hit_b.score == 0.80


class _FakeStore:
    def __init__(self, chunks: list[SearchHit]) -> None:
        self._chunks = chunks

    async def fetch_all_chunks(self) -> list[SearchHit]:
        return list(self._chunks)

    async def vector_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        device_model: str | None = None,
        doc_type: str | None = None,
    ) -> list[SearchHit]:
        # 故意模拟 Q17 双塔误判：把通用手册(chunk 1)排在工单(chunk 2)前面
        return [
            self._chunks[0].model_copy(update={"score": 0.74}),
            self._chunks[1].model_copy(update={"score": 0.72}),
        ][:top_k]


class _FakeEmbClient:
    async def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class _FakeRerankClient:
    async def rerank(self, query: str, documents: list[str], top_n: int = 5) -> list[RerankItem]:
        # 模拟 Cross-Encoder 识别出含 "818V" 的候选文档，打高分翻盘
        scored: list[RerankItem] = []
        for idx, doc in enumerate(documents):
            score = 0.96 if "818V" in doc else 0.35
            scored.append(RerankItem(index=idx, score=score, document=doc))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_n]


@pytest.mark.asyncio
async def test_hybrid_retriever_all_four_modes_offline() -> None:
    """0 API 成本离线验证 4 种检索模式，并验证 Rerank 纠偏双塔误判"""
    chunks = [
        _make_hit(
            1,
            "manual-vfd-800",
            "变频器直流母线过压通用排查指南，保护阈值 800V。",
            doc_type="manual",
            device_model="VFD-800",
        ),
        _make_hit(
            2,
            "inc-2026-005",
            "主轴换刀急减速时直流母线冲到 818V 跳闸，排查为制动电阻开路。",
            doc_type="incident",
            device_model="VFD-800",
        ),
        _make_hit(
            3,
            "inc-2026-008",
            "PLC 模拟量压力传感器断线导致通道显示溢出值 -27648。",
            doc_type="incident",
            device_model="PLC-S7-1500",
        ),
    ]
    retriever = HybridRetriever(
        store=_FakeStore(chunks),  # type: ignore[arg-type]
        emb_client=_FakeEmbClient(),  # type: ignore[arg-type]
        rerank_client=_FakeRerankClient(),  # type: ignore[arg-type]
    )

    query = "主轴换刀急减速时直流母线冲到 818V 跳闸怎么排查？"

    # 1. vector 模式：模拟双塔误判，manual 排第 1
    vec_hits = await retriever.search(query, top_k=2, mode="vector")
    assert vec_hits[0].doc_id == "manual-vfd-800"

    # 2. bm25 模式：精确命中 818V，工单排第 1（且触发懒加载 build_bm25_index）
    bm25_hits = await retriever.search(query, top_k=2, mode="bm25")
    assert bm25_hits[0].doc_id == "inc-2026-005"

    # 3. hybrid_rrf 模式：成功融合返回 2 条
    rrf_hits = await retriever.search(query, top_k=2, mode="hybrid_rrf")
    assert len(rrf_hits) == 2

    # 4. hybrid_rrf_rerank 模式：Cross-Encoder 精排翻盘，工单稳居第 1 且分数为 0.96
    v2_hits = await retriever.search(query, top_k=2, mode="hybrid_rrf_rerank")
    assert v2_hits[0].doc_id == "inc-2026-005"
    assert v2_hits[0].score == pytest.approx(0.96)


@pytest.mark.asyncio
async def test_hybrid_retriever_invalid_mode_raises() -> None:
    retriever = HybridRetriever(
        store=_FakeStore([]),  # type: ignore[arg-type]
        emb_client=_FakeEmbClient(),  # type: ignore[arg-type]
        rerank_client=_FakeRerankClient(),  # type: ignore[arg-type]
        bm25_index=BM25Index([]),
    )
    with pytest.raises(ValueError, match="Unsupported search mode"):
        await retriever.search("test", mode="unknown")  # type: ignore[arg-type]
