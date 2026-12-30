import json
import logging
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache

from rag import LLM_MODEL, client
from settings import BASE_DIR

logger = logging.getLogger("xingyou-ai.memory")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_handler)

DB_PATH = BASE_DIR / "data" / "conversations.db"
GAMES_PATH = BASE_DIR / "data" / "chunks.jsonl"
MAX_MESSAGES = 6  # 最近 3 轮问答，防止历史无限膨胀
FOLLOWUP_RE = re.compile(
    r"(它|他|她|这个|那个|上面|刚才|前面|还有呢|继续|除此之外|另外呢|那款|这款|DLC|dlc)"
)
PRONOUN_RE = re.compile(r"(它|他|她|这个|那个|上面|刚才|前面|那款|这款)")
LEAD_FILLER_RE = re.compile(
    r"^(?:那|那么|然后|还有|另外|继续|它|他|她|这个|那个|这款|那款|上面|刚才|前面|请问|的|[，,、。\s])+"
)
_PUNCT_RE = re.compile(r"[\s：:·、,，.。!！?？\-—_（）()《》\[\]【】\"'“”‘’]")


def _norm(text: str) -> str:
    """去掉标点与空白，用于「黑神话悟空」与「黑神话：悟空」的别名比对。"""
    return _PUNCT_RE.sub("", text or "")


@lru_cache(maxsize=1)
def _known_games() -> list[str]:
    """从语料 metadata.game_name 读取规范游戏名，按长度降序便于长名优先匹配。"""
    try:
        names = set()
        with GAMES_PATH.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                name = ((row.get("metadata") or {}).get("game_name") or "").strip()
                if name and name != "通用":
                    names.add(name)
        return sorted(names, key=len, reverse=True)
    except Exception:
        logger.warning("读取语料游戏名失败: %s", GAMES_PATH, exc_info=True)
        return []


def _has_explicit_game(query: str) -> bool:
    norm_q = _norm(query)
    return any(_norm(g) in norm_q for g in _known_games())


def _anchor_game(history: list[dict]) -> str | None:
    """从历史用户消息倒序找出最近提到的规范游戏名（忽略标点差异）。"""
    for m in reversed(history):
        if m["role"] != "user":
            continue
        norm_msg = _norm(m["content"])
        for game in _known_games():
            if _norm(game) in norm_msg:
                return game
    return None


def _last_user_query(history: list[dict]) -> str:
    for m in reversed(history):
        if m["role"] == "user":
            return m["content"]
    return ""


def _deterministic_fallback(query: str, history: list[dict], anchor: str | None) -> str:
    """不依赖模型：用锚定游戏名 + 去掉指代前缀的当前追问，保证实体不丢。"""
    core = LEAD_FILLER_RE.sub("", query).strip() or query
    if anchor:
        return f"{anchor} {core}"
    prev = _last_user_query(history)
    return f"{prev} {core}" if prev else query


@contextmanager
def _db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    try:
        con.execute("""
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        con.execute("CREATE INDEX IF NOT EXISTS idx_turns_conv ON turns(conversation_id, id)")
        yield con
        con.commit()
    finally:
        con.close()


def new_conversation_id() -> str:
    return uuid.uuid4().hex[:12]


def save_turn(conversation_id: str, role: str, content: str) -> None:
    with _db() as con:
        con.execute(
            "INSERT INTO turns(conversation_id, role, content, created_at) VALUES (?,?,?,?)",
            (conversation_id, role, content, datetime.now(timezone.utc).isoformat()),
        )


def load_history(conversation_id: str | None) -> list[dict]:
    if not conversation_id:
        return []
    with _db() as con:
        rows = con.execute(
            "SELECT role, content FROM turns WHERE conversation_id=? ORDER BY id DESC LIMIT ?",
            (conversation_id, MAX_MESSAGES),
        ).fetchall()
    return [{"role": role, "content": content} for role, content in reversed(rows)]


async def rewrite_query(query: str, history: list[dict]) -> str:
    """把带指代的追问改写成独立检索问题；模型结果不可靠时用历史实体确定性兜底。"""
    if not history or not FOLLOWUP_RE.search(query) or _has_explicit_game(query):
        logger.info("改写跳过(单轮/无追问词/已含游戏名): query=%r", query)
        return query

    anchor = _anchor_game(history)
    transcript = "\n".join(
        f"{'用户' if m['role'] == 'user' else '助手'}: {m['content'][:300]}"
        for m in history
    )
    prompt = (
        "根据对话历史，把用户最新一句追问改写成可以独立检索的问题。\n"
        "必须保留对话历史中出现的具体游戏名和专有名词，不得用“它/那/这个”等代词代替。\n"
        "只输出改写后的问题，不超过 60 字，不要回答，不要加解释。\n\n"
        f"【对话历史】\n{transcript}\n\n【最新追问】\n{query}\n\n【独立问题】"
    )
    rewritten = ""
    try:
        resp = await client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=100,
        )
        rewritten = (resp.choices[0].message.content or "").strip()[:100]
    except Exception:
        logger.warning("改写模型调用失败，改用确定性兜底: query=%r, anchor=%r",
                       query, anchor, exc_info=True)

    anchor_ok = (not anchor) or (_norm(anchor) in _norm(rewritten))
    if rewritten and anchor_ok and not PRONOUN_RE.search(rewritten):
        logger.info("改写成功: %r -> %r (anchor=%r)", query, rewritten, anchor)
        return rewritten

    effective = _deterministic_fallback(query, history, anchor)
    logger.info("改写兜底: %r -> %r (model=%r, anchor=%r)", query, effective, rewritten, anchor)
    return effective
