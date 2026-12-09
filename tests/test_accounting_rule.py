"""The prompt-charged accounting (closedbook.accounting), the question-invariance check and the new layouts/arms."""
import os
import random
import re

import pytest

from closedbook import policy_api, rules
from closedbook.accounting import charged, prompt_charges, replay_policy

HERE = os.path.dirname(__file__)
POL = os.path.join(HERE, "..", "policies")
MODELS_DIR = os.path.join(HERE, "..", "models")
MODELS = [m for m in ("Qwen3.6-27B", "gemma-4-31B-it") if os.path.isfile(os.path.join(MODELS_DIR, m, "tokenizer.json"))]
QUESTION = "When was Acme founded?"
ARMS = [("da_v2.py", {}), ("da_v2.py", {"layout": "sealed"}), ("da_v2.py", {"global_view": "index"}),
        ("da_v2_semi.py", {}), ("vanilla.py", {}), ("vanilla.py", {"layout": "sealed"}), ("vanilla_semi.py", {})]


def load(name, options=None):
    return policy_api.load_policy(os.path.join(POL, name), options=options or None)


@pytest.fixture(scope="module", params=MODELS)
def tok(request):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(os.path.join(MODELS_DIR, request.param))


def context(seed=4, n=12):
    rng = random.Random(seed)
    words = ["river", "castle", "1997", "Acme", "déjà", "中文", "<b>", "founded"]
    return "\n\n".join(" ".join(rng.choice(words) for _ in range(rng.randint(200, 700))) + "." for _ in range(n))


def test_prompt_charges_closed_form():
    lay = {"prompt_len": 10, "content": [[2, 7]], "question_start": 8}
    c = prompt_charges(lay)
    assert c == {"prompt_charge": 55 - (3 + 4 + 5 + 6 + 7), "cached_charge": 9 + 10, "content_tokens": 5,
                 "charge_regions": {"before": 1 + 2, "within": 0, "after": 8 + 9 + 10}}
    two = prompt_charges({"prompt_len": 10, "content": [[1, 3], [5, 7]], "question_start": 8})
    assert two["charge_regions"] == {"before": 1, "within": 4 + 5, "after": 8 + 9 + 10}
    assert sum(two["charge_regions"].values()) == two["prompt_charge"]
    # the last prompt token is decode step 0's query: charged even if a span claims it
    assert prompt_charges({"prompt_len": 10, "content": [[0, 10]], "question_start": 9})["prompt_charge"] == 10
    assert charged(1000, lay) == {"attended": 1000 - 10 + 30, "attended_decode": 1000, "attended_cached": 1000 - 10 + 19,
                                  **c}


@pytest.mark.parametrize("name,options", ARMS)
def test_only_delivered_document_tokens_are_free(tok, name, options):
    ctx = context()
    ids, layout = policy_api.render_checked(load(name, options), tok, ctx, QUESTION)
    P = layout["prompt_len"]
    free = {i for s, e in layout["content"] for i in range(s, e)}
    assert P - 1 not in free
    for s, e in layout["content"]:  # free tokens are document text
        assert tok.decode(ids[s:e]).strip() in ctx
    n_ctx = len(tok(ctx, add_special_tokens=False)["input_ids"])
    assert n_ctx - 4 * len(layout["content"]) <= len(free) <= n_ctx  # only boundary tokens are lost
    assert prompt_charges(layout)["prompt_charge"] == sum(i + 1 for i in range(P) if i not in free)
    q = layout["question_start"]
    assert tok.decode(ids[q:q + 8]).lstrip().startswith(QUESTION[:4]) or QUESTION[:4] in tok.decode(ids[q - 1:q + 8])
    assert prompt_charges(layout)["cached_charge"] == sum(i + 1 for i in range(q, P))
    for s, e in layout["content"]:  # delivery wrappers are charged wherever they sit
        assert "Magic Chunk" not in tok.decode(ids[s:e]) and "get_magic_chunk" not in tok.decode(ids[s:e])
    if "~index" in layout["spans"]:
        s, e = layout["spans"]["~index"]
        assert not free & set(range(s, e))


def test_layouts_order_the_charge(tok):
    """Same document: the charge grows with the tokens placed after it (sealed < semi < leaky)."""
    ctx = context(5)
    c = {}
    for layout, (name, options) in {"sealed": ("da_v2.py", {"layout": "sealed"}), "semi": ("da_v2_semi.py", {}),
                                    "leaky": ("da_v2.py", {})}.items():
        _, lay = policy_api.render_checked(load(name, options), tok, ctx, QUESTION)
        c[layout] = (prompt_charges(lay), lay)
    assert c["sealed"][0]["prompt_charge"] < c["semi"][0]["prompt_charge"] < c["leaky"][0]["prompt_charge"]
    assert c["semi"][1]["post_context_tokens"] < 60 < 150 < c["leaky"][1]["post_context_tokens"]
    # cached-document reading: the question comes first in sealed, so the whole document is charged
    assert c["sealed"][0]["cached_charge"] > c["leaky"][0]["cached_charge"] > c["semi"][0]["cached_charge"]


@pytest.mark.parametrize("name,options", ARMS)
def test_frozen_policies_are_question_invariant(tok, name, options):
    policy_api.check_question_invariant(load(name, options), tok, context(), QUESTION)


class _Sneaky:
    """da_v2, plus question-conditioned work outside the model."""

    def __init__(self, how):
        self.base, self.how, self.name = load("da_v2.py"), how, "sneaky"

    def render(self, tok, ctx, question):
        r = self.base.render(tok, ctx, question)
        if self.how == "info":  # pick a chunk by word overlap and pin it through info
            words = set(question.lower().split())
            r.info["pick"] = max(range(len(r.segments)), key=lambda k: len(words & set(r.segments[k].lower().split())))
        elif self.how == "text":  # a question keyword list in the instructions
            r.text = r.text.replace("**Instructions**", "**Instructions**\nKeywords: " + question.lower())
        return r


@pytest.mark.parametrize("how", ["info", "text"])
def test_question_conditioned_render_is_rejected(tok, how):
    parts = context(7).split("\n\n")
    parts[-2] += " The violet-lantern code is 7261940."
    ctx, question = "\n\n".join(parts), "What is the violet-lantern code?"
    with pytest.raises(ValueError):
        policy_api.render_checked(_Sneaky(how), tok, ctx, question, strict=True)
    if how == "info":
        policy_api.render_checked(_Sneaky(how), tok, ctx, question)  # only the editable policy is strict


@pytest.mark.parametrize("name,options,ok", [
    ("da_v2.py", {}, True), ("da_v2_semi.py", {}, True), ("vanilla_semi.py", {}, True),
    ("da_v2.py", {"layout": "sealed"}, False), ("vanilla.py", {"layout": "sealed"}, False)])
def test_strict_render_fixes_the_question_after_the_document(tok, name, options, ok):
    args = (load(name, options), tok, context(), QUESTION)
    policy_api.render_checked(*args)
    if ok:
        policy_api.render_checked(*args, strict=True)
    else:
        with pytest.raises(ValueError, match="precedes the end of the document"):
            policy_api.render_checked(*args, strict=True)


def test_guard_spends_the_prompt_charge_first():
    class P:
        def new_state_machine(self, layout):
            class S:
                state = None

                def feed(self, data):
                    return None
            return S()

        def visible_prompt_spans(self, state, layout):
            return [(0, layout["prompt_len"])]

    lay = {"prompt_len": 1000, "content": [[0, 500]], "question_start": 600}
    meta = {"prompt_len": 1000, "layout": lay, "mask": True, "exit_ids": [1], "close_ids": [2], "prefix_ids": [],
            "budget_tokens": prompt_charges(lay)["prompt_charge"] + 10}
    g = rules.Guard(rules.get_protocol("g1-b0.5"), meta, [b"a", b"b", b"c"], P())
    assert g.attended == prompt_charges(lay)["prompt_charge"]
    assert g.step([]) == 1 and g.fired == ("budget", 0)


