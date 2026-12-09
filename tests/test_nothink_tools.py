"""The non-thinking tool policies (policies/notes_tool_nothink.py, policies/da_v2_tools_nothink.py): the
thinking table's tool policies rendered with thinking off, for protocol g1. CPU only; needs the
models' tokenizers under models/."""
import os
import random
import sys

import pytest
import torch

from closedbook import policy_api, rules
from closedbook.accounting import replay_policy
from closedbook.harness import END_OF_TURN, continuation_stops, harness_meta
from closedbook.tokens import token_bytes_table
from closedbook.transcript import template_family

HERE = os.path.dirname(__file__)
POLICIES = os.path.join(HERE, "..", "policies")
MODELS_DIR = os.path.join(HERE, "..", "models")
MODELS = [m for m in ("Qwen3.6-27B", "gemma-4-31B-it") if os.path.isfile(os.path.join(MODELS_DIR, m, "tokenizer.json"))]
QUESTION = "When was Acme founded?"


def load(name, **options):
    return policy_api.load_policy(os.path.join(POLICIES, name), options=options or None)


def module(policy):
    return sys.modules[type(policy).__module__]


@pytest.fixture(scope="module", params=MODELS)
def tok(request):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(os.path.join(MODELS_DIR, request.param))


@pytest.fixture(scope="module")
def table(tok):
    return token_bytes_table(tok, len(tok))


def context(seed=0, n=25):
    rng = random.Random(seed)
    words = ["river", "castle", "1997", "Acme", "déjà", "{question}", "<b>"]
    return "\n\n".join(" ".join(rng.choice(words) for _ in range(rng.randint(100, 500))) + "." for _ in range(n))


def test_prompts_are_the_thinking_prompts_with_thinking_off(tok):
    ctx = context()
    think = load("notes_tool_think.py", v=2, start=1)
    on = think.render(tok, ctx, QUESTION).text
    off = load("notes_tool_nothink.py").render(tok, ctx, QUESTION).text
    assert off == tok.apply_chat_template(think.messages(ctx, QUESTION), tools=[module(think).tool(2)], tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False)
    da_on = load("da_v2_tools_think.py").render(tok, ctx, QUESTION)
    da_off = load("da_v2_tools_nothink.py").render(tok, ctx, QUESTION)
    assert list(da_on.spans) == list(da_off.spans) and da_on.segments == da_off.segments
    if template_family(tok) == "qwen":  # thinking off: the generation prompt closes an empty thinking block
        assert off == on + "\n</think>\n\n" and da_off.text == da_on.text + "\n</think>\n\n"
    else:  # Gemma: no <|think|> trigger in the system turn; the reply opens with an empty thought channel
        for a, b in ((on, off), (da_on.text, da_off.text)):
            assert "<|think|>" in a and "<|think|>" not in b and b.endswith("<|channel>thought\n<channel|>")


def test_reason_option_rewrites_only_the_last_sentence(tok):
    ctx = context()
    a = load("notes_tool_nothink.py").render(tok, ctx, QUESTION).text
    b = load("notes_tool_nothink.py", reason=1).render(tok, ctx, QUESTION).text
    mod = module(load("notes_tool_nothink.py"))
    assert mod.LAST in a and mod.LAST not in b and b == a.replace(mod.LAST, mod.REASON)
    with pytest.raises(ValueError):
        load("notes_tool_nothink.py", reason=2)


def test_forced_tokens_open_no_thinking(tok):
    for policy in (load("notes_tool_nothink.py"), load("da_v2_tools_nothink.py")):
        info = policy.render(tok, context(), QUESTION).info
        for ids in info["responses"].values():
            text = tok.decode(ids)
            if template_family(tok) == "qwen":
                assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            else:
                assert text.endswith("<tool_response|>") and "<|channel>" not in text
        start = tok.decode(info.get("start_ids") or [])
        assert "think" not in start and "<|channel>" not in start


@pytest.mark.parametrize("policy_file", ["notes_tool_nothink.py", "da_v2_tools_nothink.py"])
def test_render_checked(tok, policy_file):
    policy = load(policy_file)
    assert not getattr(policy, "thinking", False)
    for seed in range(3):
        ids, layout = policy_api.render_checked(policy, tok, context(seed), QUESTION)
        assert layout["prompt_len"] == len(ids)


def drive(tok, table, policy, script):
    """Decode one response under protocol g1 as vLLM runs it (closedbook.controller, closedbook.harness): the policy's
    controller, then the harness's guard; a token neither forces is the next token of `script` (then
    the end of turn); the request ends at a stop token of continuation_stops."""
    protocol = rules.get_protocol("g1")
    family = template_family(tok)
    ids, layout = policy_api.render_checked(policy, tok, context(), QUESTION)
    meta = {**harness_meta(protocol, policy, layout, tok, family), "layout": layout, "mask": True}
    stops = set(continuation_stops(layout, tok, family).get("stop_token_ids") or [meta["eos_id"]])
    controller, guard = policy.new_controller(layout, table), rules.Guard(protocol, meta, table, policy)
    script, out = list(script), []
    while len(out) < 2000:
        logits = controller(out, torch.zeros(len(table)))
        forced = guard.step(out)
        if forced is None and torch.isfinite(logits).sum() == 1:
            forced = int(torch.argmax(logits))
        out.append(forced if forced is not None else
                   script.pop(0) if script else tok.convert_tokens_to_ids(END_OF_TURN[family]))
        if out[-1] in stops:
            break
    return out, layout, meta, protocol


def test_notes_response_hides_after_the_call_and_stops_at_the_answer(tok, table):
    policy = load("notes_tool_nothink.py")
    qwen = template_family(tok) == "qwen"
    close = "\n</parameter>\n</function>\n</tool_call>" if qwen else '<|"|>}<tool_call|>'
    notes = tok("Founded: 1997" + close, add_special_tokens=False)["input_ids"]
    answer = tok("The notes give 1997.\n<answer>1997</answer>", add_special_tokens=False)["input_ids"]
    out, layout, meta, protocol = drive(tok, table, policy, notes + answer)
    info = layout["info"]
    assert out[: len(info["start_ids"])] == info["start_ids"]
    response = info["responses"]["put_away_document"]
    at = len(info["start_ids"]) + len(notes)
    assert out[at: at + len(response)] == response
    assert out[at + len(response): at + len(response) + len(answer)] == answer
    assert tok.decode(out[at + len(response):]).startswith("The notes give 1997.\n<answer>1997</answer>")
    assert len(out) <= at + len(response) + len(answer) + 2  # the end of turn, and Qwen's terminal token
    rec = replay_policy(policy, out, table, layout, 16)
    ps = rec["policy_stats"]
    assert ps["calls"] == 1 and ps["other_calls"] == 0 and ps["hidden_at"] == at
    assert rec["mode_tokens"]["hidden"] == len(out) - at
    assert rules.replay_guard(protocol, meta, table, out, policy)["guard_consistent"]
    start, end = layout["spans"]["~context"]
    vanilla = replay_policy(policy, out, table, layout, 16, mask=False)
    assert vanilla["attended_decode"] - rec["attended_decode"] >= (len(out) - at - 1) * (end - start - 1)


def test_da_response_switches_modes_without_thinking(tok, table):
    policy = load("da_v2_tools_nothink.py")
    if template_family(tok) == "qwen":
        call = "<tool_call>\n<function=focus>\n<parameter=magic_chunks>\n2\n</parameter>\n</function>\n</tool_call>"
    else:
        call = '<|tool_call>call:focus{magic_chunks:<|"|>2<|"|>}<tool_call|>'
    focus = tok(call, add_special_tokens=False)["input_ids"]
    answer = tok("Value: 1997\n<answer>1997</answer>", add_special_tokens=False)["input_ids"]
    out, layout, meta, protocol = drive(tok, table, policy, focus + answer)
    rec = replay_policy(policy, out, table, layout, 16)
    assert rec["policy_stats"]["focus_valid"] == 1 and rec["mode_tokens"]["focus"] > len(answer)
    assert rules.replay_guard(protocol, meta, table, out, policy)["guard_consistent"]
    assert "Value: 1997\n<answer>1997</answer>" in tok.decode(out)
