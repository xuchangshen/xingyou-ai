import re

SENT_SPLIT = re.compile(r"(?<=[。！？!?；;])")


def _split_long_paragraph(p: str, size: int, overlap: int) -> list[str]:
    sents = [s.strip() for s in SENT_SPLIT.split(p) if s.strip()]
    pieces: list[str] = []
    for s in sents:
        if len(s) <= size:
            pieces.append(s)
        else:
            start = 0
            while start < len(s):
                pieces.append(s[start:start + size])
                start += size - overlap

    merged: list[str] = []
    cur = ""
    for s in pieces:
        if not cur:
            cur = s
        elif len(cur) + len(s) <= size:
            cur += s
        else:
            merged.append(cur)
            cur = s
    if cur:
        merged.append(cur)
    return merged


def chunk_text(text: str, size: int = 450, overlap: int = 80) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []

    pieces: list[str] = []
    for para in [x.strip() for x in text.splitlines() if x.strip()]:
        if len(para) <= size:
            pieces.append(para)
        else:
            pieces.extend(_split_long_paragraph(para, size, overlap))

    chunks: list[str] = []
    cur = ""
    for p in pieces:
        if not cur:
            cur = p
        elif len(cur) + 1 + len(p) <= size:
            cur += "\n" + p
        else:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap > 0 else ""
            if tail and len(tail) + 1 + len(p) <= size:
                cur = tail + "\n" + p
            else:
                cur = p
    if cur:
        chunks.append(cur)
    return chunks
