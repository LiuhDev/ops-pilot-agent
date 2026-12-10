from pathlib import Path

from ops_pilot.rag.chunker import Chunk, load_all_kb_chunks, split_text_with_overlap


def test_short_text_no_split() -> None:
    """短文本返回 1 块"""
    results = split_text_with_overlap("这是一个短文本")
    assert len(results) == 1


def test_split_prefers_sentence_boundary_and_overlap() -> None:
    """带句号长文本在句号处断开，且相邻两块有重叠内容"""
    text = "".join(f"第{i:02d}条排查记录说明电机运行参数正常。" for i in range(1, 35))
    results = split_text_with_overlap(text, max_chars=200, overlap=40)
    assert len(results) >= 2
    assert results[0][-1] == "。"
    assert results[0][-20:] in results[1]


def test_split_no_infinite_loop_on_unbreakable_text() -> None:
    """无标点长串也能正常切完不死循环"""
    result = split_text_with_overlap("a" * 500)
    assert len(result) == 2


def test_load_all_kb_chunks_real_corpus() -> None:
    """加载真实文件"""
    kb_dir = Path(__file__).resolve().parents[1] / "data" / "kb"
    results: list[Chunk] = load_all_kb_chunks(kb_dir)
    doc_ids = {c.doc_id for c in results}

    assert len(doc_ids) == 15
    assert len(results) >= 25
    assert all(c.content.startswith("[设备型号:") for c in results)
