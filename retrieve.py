import argparse

import chromadb
import httpx

from settings import (
    CHROMA_DIR,
    COLLECTION,
    EMBED_MODEL,
    LLM_API_KEY,
    LLM_BASE_URL,
)


def embed_query(text: str) -> list[float]:
    r = httpx.post(
        f"{LLM_BASE_URL}/embeddings",
        headers={
            "Authorization": f"Bearer {LLM_API_KEY}",
            "Content-Type": "application/json",
        },
        json={"model": EMBED_MODEL, "input": [text]},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["data"][0]["embedding"]


def search(query: str, top_k: int = 5, game_name: str | None = None):
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    col = client.get_collection(COLLECTION)
    res = col.query(
        query_embeddings=[embed_query(query)],
        n_results=top_k,
        where={"game_name": game_name} if game_name else None,
    )
    out = []
    for i, cid in enumerate(res["ids"][0]):
        meta = res["metadatas"][0][i] or {}
        out.append({
            "score": round(1 - res["distances"][0][i], 4),
            "chunk_id": cid,
            "text": res["documents"][0][i],
            **meta,
        })
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--game", default=None)
    args = parser.parse_args()

    for r in search(args.query, args.top_k, args.game):
        print(f"\n[{r['score']:.3f}] {r['doc_id']} | {r['title']} | {r['url']}")
        print(r["text"][:160].replace("\n", " "))
