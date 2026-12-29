import re

import chromadb

from retrieve import embed_query
from settings import CHROMA_DIR, COLLECTION

MIN_SCORE = 0.30

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_guides",
            "description": "在星游社攻略库中检索攻略、配装、开荒路线、Boss 打法。适用于“怎么打、怎么配、怎么走”类问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或完整问题"},
                    "game_name": {"type": "string", "description": "游戏名，例如 艾尔登法环，可省略"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_news",
            "description": "在星游社资讯库中检索新闻、版本更新、销量、赛事、官方回应。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或完整问题"},
                    "game_name": {"type": "string", "description": "游戏名，例如 星露谷物语，可省略"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_game_info",
            "description": "查询星游社游戏库中的游戏资料：开发商、发行商、平台、发售日期、评分、简介。",
            "parameters": {
                "type": "object",
                "properties": {
                    "game_name": {"type": "string", "description": "游戏名，例如 黑神话悟空、艾尔登法环"},
                },
                "required": ["game_name"],
            },
        },
    },
]


def _where(source_type: str | None = None, game_name: str | None = None):
    conditions = []
    if source_type:
        conditions.append({"source_type": source_type})
    if game_name:
        conditions.append({"game_name": game_name})
    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def _canonical_game_name(name: str) -> str:
    matches = get_game_info(name, top_k=1)
    if matches:
        return matches[0].get("game_name") or name
    return name


def _search(query: str, top_k: int = 4, source_type: str | None = None,
            game_name: str | None = None) -> list[dict]:
    query = (query or "").strip()
    if not query:
        return []

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    col = client.get_collection(COLLECTION)
    if game_name:
        game_name = _canonical_game_name(game_name)
    res = col.query(
        query_embeddings=[embed_query(query)],
        n_results=top_k,
        where=_where(source_type, game_name),
    )

    items: list[dict] = []
    seen: set[str] = set()
    for i, cid in enumerate(res["ids"][0]):
        meta = res["metadatas"][0][i] or {}
        score = round(1 - res["distances"][0][i], 4)
        if score < MIN_SCORE:
            continue
        doc_id = meta.get("doc_id")
        if not doc_id or doc_id in seen:
            continue
        seen.add(doc_id)
        items.append({
            "doc_id": doc_id,
            "chunk_id": cid,
            "title": meta.get("title", ""),
            "url": meta.get("url", ""),
            "source_type": meta.get("source_type", ""),
            "game_name": meta.get("game_name", "通用"),
            "score": score,
            "text": res["documents"][0][i],
        })
    return items


def search_guides(query: str, game_name: str | None = None, top_k: int = 4):
    return _search(query, top_k=top_k, source_type="guide", game_name=game_name)


def search_news(query: str, game_name: str | None = None, top_k: int = 4):
    return _search(query, top_k=top_k, source_type="news", game_name=game_name)


def _norm_name(text: str) -> str:
    return re.sub(r"[\s:：·・\-—_（）()《》]+", "", (text or "").lower())


def get_game_info(game_name: str, top_k: int = 2):
    nq = _norm_name(game_name)
    if not nq:
        return []

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    col = client.get_collection(COLLECTION)
    data = col.get(where={"source_type": "game"}, include=["documents", "metadatas"])

    matches = []
    for cid, text, meta in zip(data["ids"], data["documents"], data["metadatas"]):
        meta = meta or {}
        nt = _norm_name(meta.get("title", ""))
        if not nt:
            continue
        if nq == nt:
            rank = 3
        elif nq in nt:
            rank = 2
        elif nt in nq:
            rank = 1
        else:
            continue
        matches.append((rank, len(nt), cid, text, meta))

    matches.sort(key=lambda x: (-x[0], x[1]))
    items = []
    for rank, _, cid, text, meta in matches[:top_k]:
        items.append({
            "doc_id": meta.get("doc_id", ""),
            "chunk_id": cid,
            "title": meta.get("title", ""),
            "url": meta.get("url", ""),
            "source_type": meta.get("source_type", "game"),
            "game_name": meta.get("game_name", meta.get("title", "")),
            "score": round(0.7 + 0.1 * rank, 4),
            "text": text or "",
        })
    return items


_ALLOWED = {
    "search_guides": ("query", "game_name"),
    "search_news": ("query", "game_name"),
    "get_game_info": ("game_name",),
}
_FUNCS = {
    "search_guides": search_guides,
    "search_news": search_news,
    "get_game_info": get_game_info,
}


def execute_tool(name: str, args: dict | None = None) -> dict:
    if name not in _FUNCS:
        return {"error": f"未知工具: {name}"}
    args = args or {}
    kwargs = {
        k: args[k]
        for k in _ALLOWED[name]
        if k in args and args[k] not in (None, "")
    }
    try:
        items = _FUNCS[name](**kwargs)
    except Exception as e:
        return {"error": f"工具 {name} 执行失败: {e}"}
    return {"items": items, "count": len(items)}
