import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import httpx
import openai
import pytest

import closedbook.artifacts as artifacts
import closedbook.llm as llm
from closedbook.llm import ChatBackend


def _error(cls, status):
    request = httpx.Request("POST", "http://test/v1/chat/completions")
    return cls("err", response=httpx.Response(status, request=request), body=None)


def _reply(text):
    message = SimpleNamespace(content=text, reasoning_content="thought")
    usage = SimpleNamespace(model_dump=lambda: {"prompt_tokens": 7, "completion_tokens": 3,
                                                "completion_tokens_details": {"reasoning_tokens": 2}})
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=usage,
                           model="served-model")


class FakeCompletions:
    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def create(self, **kwargs):
        self.calls += 1
        step = self.script.pop(0) if self.script else _reply("ok")
        if isinstance(step, Exception):
            raise step
        return step


def _backend(script, **kw):
    b = ChatBackend(name="fake", base_url="http://127.0.0.1:9/v1", model="m", **kw)
    b._client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(script)))
    return b


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def test_api_key_from_env_file(tmp_path, monkeypatch):
    (tmp_path / "keys.env").write_text("# note\nexport SOME_KEY='abc-123'\n\nimport os\napi_key = os.getenv('SOME_KEY')\n")
    monkeypatch.setattr(llm, "ROOT", tmp_path)
    monkeypatch.delenv("SOME_KEY", raising=False)
    assert llm._api_key("SOME_KEY", "keys.env") == "abc-123"
    monkeypatch.setenv("SOME_KEY", "from-env")
    assert llm._api_key("SOME_KEY", "keys.env") == "from-env"
    with pytest.raises(RuntimeError):
        llm._api_key("OTHER_KEY", "keys.env")


def test_rate_limits_are_retried_and_bad_requests_are_not():
    b = _backend([_error(openai.RateLimitError, 429), _error(openai.InternalServerError, 503), _reply("done")])
    out = b.chat([{"role": "user", "content": "hi"}])
    assert out["content"] == "done" and out["reasoning"] == "thought" and out["model"] == "served-model"
    assert b.stats["RateLimitError"] == 1 and b.stats["InternalServerError"] == 1
    assert b.stats["requests"] == 1 and b.stats["reasoning_tokens"] == 2

    b = _backend([_error(openai.BadRequestError, 400)])
    with pytest.raises(openai.BadRequestError):
        b.chat([{"role": "user", "content": "hi"}])
    assert b._client.chat.completions.calls == 1

    b = _backend([_error(openai.RateLimitError, 429)] * 3, retries=2)
    with pytest.raises(openai.RateLimitError):
        b.chat([{"role": "user", "content": "hi"}])
    assert b._client.chat.completions.calls == 3


def test_local_servers_bypass_the_proxy(monkeypatch):
    body = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "served-model",
                       "choices": [{"index": 0, "finish_reason": "stop",
                                    "message": {"role": "assistant", "content": "pong"}}]}).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for var in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(var, "http://127.0.0.1:9")  # nothing listens there
    for var in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(var, raising=False)
    try:
        b = ChatBackend(name="local", base_url=f"http://127.0.0.1:{server.server_port}/v1", model="m", retries=0)
        assert b.chat([{"role": "user", "content": "ping"}])["content"] == "pong"
    finally:
        server.shutdown()


def test_cache_replays_requests_and_separates_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE", tmp_path)
    b = _backend([_reply("first"), _reply("second")], cache=True)
    msgs = [{"role": "user", "content": "q"}]
    assert b.chat(msgs)["content"] == "first"
    assert b.chat(msgs)["content"] == "first"
    assert b.chat(msgs, sample=1)["content"] == "second"
    assert b._client.chat.completions.calls == 2 and b.stats["cache_hits"] == 1
    fresh = _backend([], cache=True)
    assert fresh.chat(msgs, sample=1)["content"] == "second" and fresh._client.chat.completions.calls == 0


def test_freeze_manifest_guards_generator_and_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "QA_ROOT", tmp_path)
    monkeypatch.setenv("DA_QA_VERSION", "v1")
    path = artifacts.rubric_path("RULER/niah_single_1")
    path.parent.mkdir(parents=True)
    rows = [{"id": "a", "rubric": "r", "generator": "gen", "model": "served"},
            {"id": "b", "rubric": None, "generator": "gen", "error": "too long"}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = json.loads(artifacts.freeze({"rubric": "p1", "synthetic_qa": "p2"}).read_text())
    assert manifest["roles"] == {"rubric": {"backend": "gen", "endpoint": None, "reported_models": {"served": 1},
                                            "prompt_sha256": "p1"}}
    assert manifest["files"]["rubrics/RULER__niah_single_1.jsonl"]["records"] == 2
    assert manifest["files"]["rubrics/RULER__niah_single_1.jsonl"]["valid"] == 1
    artifacts.check_writable("rubric", "gen", "p1")
    artifacts.check_writable("synthetic_qa", "other", "p3")
    with pytest.raises(RuntimeError):
        artifacts.check_writable("rubric", "other", "p1")
    with pytest.raises(RuntimeError):
        artifacts.check_writable("rubric", "gen", "p9")
