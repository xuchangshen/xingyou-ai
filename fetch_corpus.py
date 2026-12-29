import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import httpx

TIMEOUT = 15.0
PAGE_SIZE = 50
OUT = Path("data/corpus.jsonl")
STATS = Path("data/corpus_stats.json")


def resolve_base_url() -> str:
    env = os.getenv("GC_BASE_URL")
    if env:
        return env.rstrip("/")

    candidates = ["http://127.0.0.1:8090"]
    try:
        out = subprocess.check_output(
            ["ip", "route", "show", "default"], text=True
        )
        gw = out.split()[2]
        candidates.append(f"http://{gw}:8090")
    except Exception:
        pass

    for base in candidates:
        try:
            r = httpx.get(f"{base}/api/home", timeout=3)
            if r.status_code == 200 and r.json().get("code") == 200:
                return base
        except Exception:
            continue
    raise SystemExit("无法连接星游社后端，请确认 8090 已启动，或设置 GC_BASE_URL")


def get_json(client: httpx.Client, base: str, path: str, params=None):
    r = client.get(f"{base}{path}", params=params or {})
    r.raise_for_status()
    body = r.json()
    if body.get("code") != 200:
        raise RuntimeError(f"{path} 返回异常: {body.get('message')}")
    return body["data"]


def fetch_all(client: httpx.Client, base: str, path: str) -> list[dict]:
    items: list[dict] = []
    page = 1
    while True:
        data = get_json(client, base, path, {"page": page, "size": PAGE_SIZE})
        records = data.get("records") or []
        items.extend(records)
        total = data.get("total", len(items))
        if not records or len(items) >= total:
            break
        page += 1
    return items


def clean(text) -> str:
    if not text:
        return ""
    return "\n".join(line.strip() for line in str(text).splitlines() if line.strip())


def build_doc(
    source_type: str,
    item: dict,
    url: str,
    game_name: str,
    text: str,
    extra: dict | None = None,
) -> dict:
    title = clean(item.get("title") or item.get("name"))
    return {
        "doc_id": f"{source_type}-{item['id']}",
        "source_type": source_type,
        "source_id": item["id"],
        "title": title,
        "url": url,
        "game_name": game_name or "通用",
        "text": clean(text),
        "extra": extra or {},
    }


def main():
    base = resolve_base_url()
    print(f"数据源: {base}")

    with httpx.Client(timeout=TIMEOUT) as client:
        games = fetch_all(client, base, "/api/games")
        news = fetch_all(client, base, "/api/news")
        guides = fetch_all(client, base, "/api/guides")
        posts = fetch_all(client, base, "/api/posts")
        try:
            sections = get_json(client, base, "/api/sections")
        except Exception:
            sections = []

    game_name = {g["id"]: g["name"] for g in games}
    section_name = {s["id"]: s["name"] for s in sections}

    docs: list[dict] = []

    for g in games:
        text = "\n".join([
            f"游戏名称：{g.get('name', '')}",
            f"分类：{g.get('categoryName', '') or ''}",
            f"开发商：{g.get('developer', '')}",
            f"发行商：{g.get('publisher', '')}",
            f"支持平台：{g.get('platform', '')}",
            f"发售日期：{g.get('releaseDate', '')}",
            f"平均评分：{g.get('ratingAvg', '')}（{g.get('ratingCount', 0)} 人评分）",
            f"简介：{g.get('description', '')}",
        ])
        docs.append(build_doc(
            "game", g, f"/games/{g['id']}", g.get("name", ""), text,
            {"rating_avg": g.get("ratingAvg"), "platform": g.get("platform")},
        ))

    for n in news:
        text = "\n".join([
            f"标题：{n.get('title', '')}",
            f"摘要：{n.get('summary', '')}",
            f"正文：{n.get('content', '')}",
        ])
        docs.append(build_doc(
            "news", n, f"/news/{n['id']}",
            n.get("gameName") or game_name.get(n.get("gameId"), ""),
            text,
            {"category": n.get("categoryName"), "publish_time": n.get("publishTime")},
        ))

    for gd in guides:
        text = "\n".join([
            f"标题：{gd.get('title', '')}",
            f"摘要：{gd.get('summary', '')}",
            f"正文：{gd.get('content', '')}",
        ])
        docs.append(build_doc(
            "guide", gd, f"/guides/{gd['id']}",
            gd.get("gameName") or game_name.get(gd.get("gameId"), ""),
            text,
            {"create_time": gd.get("createTime")},
        ))

    for p in posts:
        text = "\n".join([
            f"标题：{p.get('title', '')}",
            f"板块：{p.get('sectionName') or section_name.get(p.get('sectionId'), '')}",
            f"正文：{p.get('content', '')}",
        ])
        docs.append(build_doc(
            "post", p, f"/forum/{p['id']}",
            p.get("gameName") or game_name.get(p.get("gameId"), ""),
            text,
            {"section": p.get("sectionName") or section_name.get(p.get("sectionId")),
             "create_time": p.get("createTime")},
        ))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    counts = Counter(d["source_type"] for d in docs)
    stats = {
        "base_url": base,
        "total_docs": len(docs),
        "by_source": dict(counts),
        "total_chars": sum(len(d["text"]) for d in docs),
    }
    STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
