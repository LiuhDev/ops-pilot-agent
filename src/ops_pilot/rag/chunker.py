from pathlib import Path

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    doc_id: str = Field(..., description="文档id")
    doc_type: str = Field(..., description="文档类型")
    device_model: str = Field(..., description="设备模型")
    section_title: str = Field(..., description="分段标题")
    content: str = Field(..., description="已拼接上下文前缀面包屑的完整文本")


def split_text_with_overlap(text: str, max_chars: int = 380, overlap: int = 60) -> list[str]:
    """按max_chars和overlap要求切分文档"""
    text = text.strip()
    if max_chars <= 0:
        raise ValueError(f"{max_chars}错误")
    if overlap < 0:
        raise ValueError(f"{overlap}错误")
    if overlap >= max_chars:
        raise ValueError("overlap 必须小于 max_chars")
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        cut = end
        if end < len(text):
            for seq in ("\n\n", "\n", "。", "！", "？", "；", ".", "!", "?"):
                pos = text.rfind(seq, start + max_chars // 2, end)
                if pos != -1:
                    cut = pos + len(seq)
                    break
        piece = text[start:cut].strip()
        if piece:
            chunks.append(piece)
        if cut >= len(text):
            break
        start = max(cut - overlap, start + 1)
    return chunks


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    striped = text.strip()
    if not striped.startswith("---"):
        raise ValueError("缺少顶部 --- frontmatter")
    parts = striped.split("---", 2)
    if len(parts) < 3:
        raise ValueError("frontmatter 格式不完整")
    meta: dict[str, str] = {}
    for line in parts[1].splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        k, _, v = line.partition(":")
        meta[k.strip()] = v.strip()
    return meta, parts[2].strip()


def _split_markdown_sections(body: str, default_title: str) -> list[tuple[str, str]]:
    buf = []
    current_title = default_title
    sections: list[tuple[str, str]] = []
    for line in body.strip().splitlines():
        if line.startswith("# "):
            continue
        elif line.startswith("## "):
            text = "\n".join(buf).strip()
            if text:
                sections.append((current_title, text))
            current_title = line[3:].strip()
            buf = []
        else:
            buf.append(line)
    tail = "\n".join(buf).strip()
    if tail:
        sections.append((current_title, tail))
    return sections


def chunk_markdown_document(md_path: Path, max_chars: int = 380, overlap: int = 60) -> list[Chunk]:
    """Markdown 按章节切分 + 上下文前缀注入"""
    raw_text = md_path.read_text(encoding="utf-8")
    meta, body = _parse_frontmatter(raw_text)
    doc_id = meta["doc_id"]
    doc_type = meta["doc_type"]
    device_model = meta["device_model"]
    default_title = meta.get("title", md_path.stem)

    sections = _split_markdown_sections(body, default_title)
    result: list[Chunk] = []
    for section_title, section_body in sections:
        pieces: list[str] = split_text_with_overlap(section_body, max_chars, overlap)
        for piece in pieces:
            header = f"[设备型号: {device_model} | 类型: {doc_type} | 章节: {section_title}]"
            result.append(
                Chunk(
                    doc_id=doc_id,
                    doc_type=doc_type,
                    device_model=device_model,
                    section_title=section_title,
                    content=f"{header}\n{piece}",
                )
            )
    return result


def load_all_kb_chunks(kb_dir: Path, max_chars: int = 380, overlap: int = 60) -> list[Chunk]:
    """加载全部知识库"""
    result: list[Chunk] = []
    for md_path in sorted(kb_dir.rglob("*.md")):
        result.extend(chunk_markdown_document(md_path, max_chars, overlap))
    return result
