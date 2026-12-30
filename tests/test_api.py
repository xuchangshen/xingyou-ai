import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app as app_module
import memory


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    """测试使用临时 SQLite，且绕过限流，避免污染真实数据与评测。"""
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "conversations.db")
    app_module.app.dependency_overrides[app_module.check_rate_limit] = lambda: None
    yield
    app_module.app.dependency_overrides.clear()


def test_health():
    with TestClient(app_module.app) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_single_turn_without_conversation_id(monkeypatch):
    seen = []

    async def fake_answer(query, game_name=None, top_k=4):
        seen.append(query)
        return {"trace_id": "t1", "answer": "测试回答 [1]", "citations": [], "latency_ms": 1}

    monkeypatch.setattr(app_module, "answer_question", fake_answer)
    with TestClient(app_module.app) as client:
        r = client.post("/api/chat", json={"query": "黑神话悟空支持哪些平台？"})
    assert r.status_code == 200
    assert seen == ["黑神话悟空支持哪些平台？"]
    assert memory.load_history("demo") == []


def test_conversation_history_persisted(monkeypatch):
    calls = []

    async def fake_answer(query, game_name=None, top_k=4):
        calls.append(query)
        return {"trace_id": "t2", "answer": "回答：" + query, "citations": [], "latency_ms": 1}

    async def fake_rewrite(query, history):
        return "黑神话悟空的评分是多少？" if "评分" in query else query

    monkeypatch.setattr(app_module, "answer_question", fake_answer)
    monkeypatch.setattr(app_module, "rewrite_query", fake_rewrite)
    with TestClient(app_module.app) as client:
        r1 = client.post("/api/chat", json={"query": "黑神话悟空支持哪些平台？", "conversation_id": "c1"})
        r2 = client.post("/api/chat", json={"query": "那它的评分是多少？", "conversation_id": "c1"})
    assert r1.status_code == r2.status_code == 200
    assert calls[1] == "黑神话悟空的评分是多少？"
    history = memory.load_history("c1")
    assert len(history) == 4
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]


def test_stream_saves_history(monkeypatch):
    async def fake_stream(query, game_name=None, top_k=4):
        yield ("sources", [])
        yield ("delta", {"delta": "流式回答"})
        yield ("done", {"trace_id": "t3", "latency_ms": 1})

    monkeypatch.setattr(app_module, "stream_answer", fake_stream)
    with TestClient(app_module.app) as client:
        r = client.post("/api/chat/stream", json={"query": "你好", "conversation_id": "c2"})
    assert r.status_code == 200
    assert "流式回答" in r.text
    history = memory.load_history("c2")
    assert len(history) == 2
    assert history[1]["content"] == "流式回答"


def test_refusal_shape_unchanged(monkeypatch):
    from rag import REFUSAL_TEXT

    async def fake_answer(query, game_name=None, top_k=4):
        return {"trace_id": "t4", "answer": REFUSAL_TEXT, "citations": [], "latency_ms": 1}

    monkeypatch.setattr(app_module, "answer_question", fake_answer)
    with TestClient(app_module.app) as client:
        r = client.post("/api/chat", json={"query": "GTA6 评分是多少？"})
    assert r.status_code == 200
    assert r.json()["answer"] == REFUSAL_TEXT
    assert r.json()["citations"] == []


def _fake_completions(content=None, error=None):
    class FakeCompletions:
        async def create(self, **kwargs):
            if error:
                raise error
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
            )

    return SimpleNamespace(completions=FakeCompletions())


def test_rewrite_usable_model_result(monkeypatch):
    monkeypatch.setattr(memory.client, "chat", _fake_completions("黑神话：悟空的评分是多少？"))
    history = [
        {"role": "user", "content": "黑神话悟空支持哪些平台？"},
        {"role": "assistant", "content": "《黑神话：悟空》支持 PC 和 PS5 平台 [1]。"},
    ]
    assert asyncio.run(memory.rewrite_query("那它的评分是多少？", history)) == "黑神话：悟空的评分是多少？"


def test_rewrite_fallback_when_entity_dropped(monkeypatch):
    monkeypatch.setattr(memory.client, "chat", _fake_completions("评分是多少？"))
    history = [
        {"role": "user", "content": "黑神话悟空支持哪些平台？"},
        {"role": "assistant", "content": "《黑神话：悟空》支持 PC 和 PS5 平台 [1]。"},
    ]
    effective = asyncio.run(memory.rewrite_query("那它的评分是多少？", history))
    assert "黑神话：悟空" in effective
    assert "评分" in effective


def test_rewrite_fallback_on_model_error(monkeypatch):
    monkeypatch.setattr(memory.client, "chat", _fake_completions(error=RuntimeError("boom")))
    history = [
        {"role": "user", "content": "黑神话悟空支持哪些平台？"},
        {"role": "assistant", "content": "《黑神话：悟空》支持 PC 和 PS5 平台 [1]。"},
    ]
    effective = asyncio.run(memory.rewrite_query("那它的评分是多少？", history))
    assert "黑神话：悟空" in effective


def test_rewrite_skips_when_game_already_explicit(monkeypatch):
    def forbidden(**kwargs):
        raise AssertionError("已含游戏名时不应调用改写模型")

    monkeypatch.setattr(
        memory.client, "chat", SimpleNamespace(completions=SimpleNamespace(create=forbidden))
    )
    history = [{"role": "user", "content": "黑神话悟空支持哪些平台？"}]
    query = "黑神话悟空 DLC 什么时候出？"
    assert asyncio.run(memory.rewrite_query(query, history)) == query
