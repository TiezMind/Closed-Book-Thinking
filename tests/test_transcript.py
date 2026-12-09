import hashlib
import json
import os
import random

import pytest

from closedbook import prompts
from closedbook.transcript import render_da, render_vanilla

ROOT = os.path.join(os.path.dirname(__file__), "..", "models")
MODELS = [m for m in ("Qwen3.5-4B", "Qwen3.6-27B", "gemma-4-31B-it") if os.path.isfile(os.path.join(ROOT, m, "tokenizer.json"))]


@pytest.fixture(scope="module", params=MODELS)
def tok(request):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(os.path.join(ROOT, request.param))


def make_context(rng, n_paras=30):
    words = ["river", "castle", "1997", "Acme", "déjà", "中文", "{question}", "<b>", "\t"]
    return "\n\n".join(" ".join(rng.choice(words) for _ in range(rng.randint(100, 600))) + "." for _ in range(n_paras))


def test_da_layout_regions(tok):
    rng = random.Random(0)
    context = make_context(rng)
    question = "When was Acme founded? {context}"
    r = render_da(tok, context, question)
    L = r.layout
    assert L.num_chunks == len(r.segments) > 3
    assert "".join(r.segments) == context
    assert L.prompt_len == len(r.token_ids)
    assert L.sink_end == 16 <= L.chunk_spans[0][0]
    edges = [s for s, _ in L.chunk_spans] + [L.tail_start]
    assert all(a < b for a, b in zip(edges, edges[1:]))
    assert all(e == s2 for (_, e), (s2, _) in zip(L.chunk_spans, L.chunk_spans[1:]))
    assert L.chunk_spans[-1][1] == L.tail_start

    ids = r.token_ids
    for k, (s, e) in enumerate(L.chunk_spans, 1):
        text = tok.decode(ids[s:e])
        assert f"Magic Chunk {k}\n" in text and text.count("Magic Chunk ") == 1
        assert r.segments[k - 1].strip()[:40] in text and r.segments[k - 1].strip()[-40:] in text
    preamble = tok.decode(ids[: L.chunk_spans[0][0]])
    assert prompts.SYSTEM_PROMPT in preamble and "get_magic_chunk" in preamble
    assert "Magic Chunk" not in preamble
    tail = tok.decode(ids[L.tail_start :])
    assert tail.count(question) == 1 and "Three soft requirements" in tail
    assert "Magic Chunk" not in tail


def test_da_prompt_is_deterministic_and_vanilla_inlines_context(tok):
    rng = random.Random(1)
    context = make_context(rng, 8)
    a, b = render_da(tok, context, "Q?"), render_da(tok, context, "Q?")
    assert a.token_ids == b.token_ids and a.layout == b.layout
    v = render_vanilla(tok, context, "Q?")
    assert context.strip()[:200] in v.text and "Reason through the context step by step." in v.text
    assert v.text.count("{question}") == context.count("{question}")


def test_short_and_empty_contexts(tok):
    r = render_da(tok, "One sentence.", "Q?")
    assert r.layout.num_chunks == 1
    r = render_da(tok, "   ", "Q?")
    assert r.segments == ["<empty_context>"] and r.layout.num_chunks == 1


def test_v1_delivery_text_is_frozen():
    # the text of the v1 headline runs; a new wording must be a new version
    v1 = prompts.DELIVERY["v1"]
    blob = json.dumps([v1.bootstrap, prompts.magic_chunk_tool("v1")], sort_keys=True).encode()
    assert hashlib.sha256(blob).hexdigest() == "218ab349313873e9ddd0b7384166892d34c7748444d9b4bf2fc6c6b1d1d4c20f"


@pytest.mark.parametrize("version", [v for v in prompts.PROMPT_VERSIONS if v != "v1"])
def test_prompt_versions_differ_only_in_the_delivery_preamble(tok, version):
    context = make_context(random.Random(2), 8)
    a = render_da(tok, context, "Q?")
    b = render_da(tok, context, "Q?", prompt_version=version)
    A, B = a.layout, b.layout
    assert a.segments == b.segments and A.num_chunks == B.num_chunks
    assert [a.token_ids[s:e] for s, e in A.chunk_spans] == [b.token_ids[s:e] for s, e in B.chunk_spans]
    assert a.token_ids[A.tail_start :] == b.token_ids[B.tail_start :]
    preamble = tok.decode(b.token_ids[: B.chunk_spans[0][0]])
    d = prompts.DELIVERY[version]
    assert d.bootstrap in preamble and d.tool_description in preamble
