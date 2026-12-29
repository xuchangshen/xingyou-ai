import json
import time
from pathlib import Path

import chromadb
import httpx

from chunker import chunk_text
from settings import (
    CHROMA_DIR,
    CHUNKS_PATH,
    COLLECTION,
    CORPUS_PATH,
    EMBED_MODEL,
    LLM_API_KEY,
    LLM_BASE_URL,
)

EMBED_BATCH = 10
CHUNK_SIZE = 450
CHUNK_OVERLAP = 80


def embed_texts(texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i:i + EMBED_BATCH]
        payload = {"model": EMBED_MODEL, "input": batch}
        last_err = None
        for attempt in range(3):
            try:
                r = httpx.post(
                    f"{LLM_BASE_URL}/embeddings",
                    headers=headers,
                    json=payload,
                    timeout=60,
                )
                r.raise_for_status()
                items = sorted(r.json()["data"], key=lambda x: x["index"])
                if len(items) != len(batch):
                    raise RuntimeError("embedding 返回数量不一致")
                vectors.extend([x["embedding"] for x in items])
                print(f"embedded {min(i + EMBED_BATCH, len(texts))}/{len(texts)}")
                last_err = None
                break
            except Exception as e:
                last_err = e
                print(f"embed 重试 {attempt + 1}/3: {str(e)[:120]}")
                time.sleep(2 * (attempt + 1))
        if last_err:
            raise last_err
    return vectors


def main():
    docs = [
        json.loads(line)
        for line in CORPUS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"读取文档 {len(docs)} 篇")

    skip_titles = {"测试"}
    chunks = []
    skipped = 0
    for d in docs:
        if d["title"].strip() in skip_titles or len(d["text"].strip()) < 10:
            skipped += 1
            continue
        texts = chunk_text(d["text"], size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        for idx, t in enumerate(texts):
            chunks.append({
                "chunk_id": f"{d['doc_id']}#{idx}",
                "doc_id": d["doc_id"],
                "text": t,
                "metadata": {
                    "doc_id": d["doc_id"],
                    "source_type": d["source_type"],
                    "source_id": int(d["source_id"]),
                    "title": d["title"],
                    "url": d["url"],
                    "game_name": d.get("game_name") or "通用",
                    "chunk_index": idx,
                },
            })

    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"跳过噪声文档 {skipped} 篇，切分为 {len(chunks)} 个 chunk -> {CHUNKS_PATH}")

    vectors = embed_texts([c["text"] for c in chunks])

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(
        COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    col.add(
        ids=[c["chunk_id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
        embeddings=vectors,
    )
    print(f"向量库写入完成，共 {col.count()} 条")


if __name__ == "__main__":
    main()
