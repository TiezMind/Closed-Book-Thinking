"""OpenAI-compatible chat backends for every closed-model role (judge, rubrics, synthetic QA).

Backends are named entries of configs/backends.yaml; `roles` maps each role to a backend so
that switching e.g. the rubric generator from a local vLLM server to a hosted API is a config
edit. API keys come from the environment variable named by `api_key_env`, or else from an
`export NAME=...` line of the git-ignored file named by `api_key_file`; keys are never logged
or written. Rate limits and transient errors are retried with jittered exponential backoff;
backends with `cache: true` store every response under data/llm_cache keyed by the full
request, so interrupted runs resume without repeating paid calls.
"""
import hashlib
import json
import os
import random
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "backends.yaml"
CACHE = ROOT / "data" / "llm_cache"
_THINK = re.compile(r"^.*</think>", re.DOTALL)


def _api_key(env, file):
    key = os.environ.get(env)
    if not key and file and (ROOT / file).exists():
        m = re.search(rf"^\s*(?:export\s+)?{re.escape(env)}\s*=\s*['\"]?([^'\"\s]+)", (ROOT / file).read_text(), re.M)
        key = m.group(1) if m else None
    if not key:
        raise RuntimeError(f"API key not found: set {env} in the environment" + (f" or in {file}" if file else ""))
    return key


@dataclass
class ChatBackend:
    name: str
    base_url: str
    model: str
    api_key_env: str | None = None
    api_key_file: str | None = None
    params: dict = field(default_factory=dict)
    extra_body: dict = field(default_factory=dict)
    concurrency: int = 16
    retries: int = 8
    max_backoff: float = 120.0
    timeout: float = 3600.0
    cache: bool = False

    def __post_init__(self):
        from urllib.parse import urlparse

        from openai import DefaultHttpxClient, OpenAI

        key = _api_key(self.api_key_env, self.api_key_file) if self.api_key_env else "EMPTY"
        # Worker shells export http_proxy without exempting loopback, and the proxy answers 403.
        local = urlparse(self.base_url).hostname in ("127.0.0.1", "localhost", "::1")
        http_client = DefaultHttpxClient(trust_env=False) if local else None
        self._client = OpenAI(base_url=self.base_url, api_key=key, timeout=self.timeout, max_retries=0,
                              http_client=http_client)
        self._lock = threading.Lock()
        self.stats = Counter()

    def _count(self, **kv):
        with self._lock:
            self.stats.update(kv)

    def _cache_path(self, messages, params, sample):
        request = {"model": self.model, "messages": messages, "params": params, "extra_body": self.extra_body,
                   "sample": sample}
        key = hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return CACHE / self.name / key[:2] / f"{key}.json"

    def chat(self, messages, sample=0, **overrides):
        """Returns {"content", "reasoning", "finish_reason", "usage", "model"}; content has any
        inline <think> block removed (servers without a reasoning parser). `sample` indexes
        repeated draws of the same request, which are cached separately."""
        params = {**self.params, **overrides}
        path = self._cache_path(messages, params, sample) if self.cache else None
        if path and path.exists():
            self._count(cache_hits=1)
            return json.loads(path.read_text())
        out = self._request(messages, params)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(out, ensure_ascii=False))
            os.replace(tmp, path)
        return out

    def _request(self, messages, params):
        from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

        for attempt in range(self.retries + 1):
            try:
                r = self._client.chat.completions.create(
                    model=self.model, messages=messages, extra_body=self.extra_body or None, **params
                )
                break
            except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as e:
                self._count(**{type(e).__name__: 1})
                if attempt == self.retries:
                    raise
                time.sleep(random.uniform(0, min(self.max_backoff, 2.0**attempt)))
        choice = r.choices[0]
        msg = choice.message
        content = msg.content or ""
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        if reasoning is None and "</think>" in content:
            reasoning, content = content[: content.rindex("</think>")], _THINK.sub("", content)
        usage = r.usage.model_dump() if r.usage else {}
        self._count(requests=1, prompt_tokens=usage.get("prompt_tokens") or 0,
                    completion_tokens=usage.get("completion_tokens") or 0,
                    reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        return {"content": content.strip(), "reasoning": reasoning, "finish_reason": choice.finish_reason,
                "usage": usage, "model": r.model}

    def map(self, fn, items, progress=None, on_result=None):
        """Apply fn(backend, item) to items with `concurrency` threads; returns results in input
        order. on_result is called in completion order, so callers can persist each result as it
        arrives; the first exception cancels the pending items and propagates."""
        results = [None] * len(items)
        pool = ThreadPoolExecutor(self.concurrency)
        try:
            futures = {pool.submit(fn, self, it): i for i, it in enumerate(items)}
            for f in as_completed(futures):
                results[futures[f]] = f.result()
                if on_result:
                    on_result(results[futures[f]])
                if progress:
                    progress.update(1)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        return results


def append_jsonl(f):
    def write(record):
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()

    return write


def load_config(path=None):
    return yaml.safe_load(open(path or os.environ.get("DA_BACKENDS", DEFAULT_CONFIG)))


def get_backend(name_or_role, path=None, **overrides):
    cfg = load_config(path)
    name = cfg.get("roles", {}).get(name_or_role, name_or_role)
    spec = {**cfg["backends"][name], **overrides}
    return ChatBackend(name=name, **spec)
