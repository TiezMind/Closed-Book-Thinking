"""Attended-token accounting (paper Sec. 4 "Metrics" and App. C.8, plus the prompt charge).

Decode step t (0-based) produces output token t. Its query is the last prompt token for
t = 0 and output token t-1 otherwise, and it runs under the state reached after consuming
output tokens 0..t-1. It attends to the visible prompt tokens plus the t generated tokens
before it, so attended(t) = |visible prompt tokens| + t; vanilla is prompt_len + t. The sum over
decode steps is `attended_decode`, the paper's metric. Block-level counts are what the
block-aligned kernel actually reads during decoding.

`attended` (the harness's metric) also charges the prompt. Free: only the document content
tokens exactly as delivered, i.e. the tokens lying wholly inside the segment texts that
render_checked locates (layout["content"]). Every other prompt token (system text, instructions,
question, chunk delivery and wrapper text, index or landmark text, wherever it sits) is charged
the number of tokens it can see in the causal prefill, i + 1 for prompt position i, in the unit
of a decode step. The last prompt token is always charged: its query is decode step 0. So
attended = attended_decode - prompt_len + prompt_charge.

`attended_cached` is the most charitable realistic reading, a deployment that caches the
document-dependent prefix: prompt tokens before the first question token (layout
["question_start"]) are free, every prompt token from it on is charged i + 1 (document tokens
after the question included, since their encoding depends on the question).
"""
from collections import Counter


def _triangle(a, b):
    """sum of (i + 1) for i in [a, b)."""
    return (b * (b + 1) - a * (a + 1)) // 2


def prompt_charges(layout):
    """{"prompt_charge", "cached_charge", "content_tokens", "charge_regions"} of a render_checked
    layout; charge_regions splits prompt_charge into the tokens before the first document token,
    between the first and the last (delivery wrappers), and after the last."""
    P = layout["prompt_len"]
    spans = [(s, min(e, P - 1)) for s, e in layout["content"] if min(e, P - 1) > s]
    free = sum(_triangle(s, e) for s, e in spans)
    n = sum(e - s for s, e in spans)
    q = min(layout["question_start"], P - 1)
    lo, hi = (spans[0][0], spans[-1][1]) if spans else (P - 1, P - 1)
    regions = {"before": _triangle(0, lo), "within": _triangle(lo, hi) - free, "after": _triangle(hi, P)}
    return {"prompt_charge": _triangle(0, P) - free, "cached_charge": _triangle(q, P), "content_tokens": n,
            "charge_regions": regions}


def charged(attended_decode, layout):
    """The prompt-charged totals of a response from its decode-only total."""
    P, c = layout["prompt_len"], prompt_charges(layout)
    return {"attended": attended_decode - P + c["prompt_charge"], "attended_decode": attended_decode,
            "attended_cached": attended_decode - P + c["cached_charge"], **c}

from .protocol import GLOBAL, get_policy, kept_block_tokens, kept_blocks, span_tokens


def vanilla_attended(prompt_len, num_output):
    return num_output * prompt_len + num_output * (num_output - 1) // 2


def replay(output_ids, token_bytes, layout, policy_name="da", block_size=None):
    """Replay the state machine over a finished response and account every decode step."""
    policy = get_policy(policy_name)
    sm = policy.new_state_machine(layout.num_chunks)
    P = layout.prompt_len
    state = sm.state
    attended = attended_block_tokens = 0
    mode_tokens = Counter()
    for t, tok in enumerate(output_ids):
        spans = policy.visible_prompt_spans(state, layout)
        attended += span_tokens(spans) + t
        if block_size:
            n = P + t
            kept = kept_blocks(spans, n, P, block_size)
            attended_block_tokens += (len(kept) - 1) * block_size + ((n - 1) % block_size + 1)
        mode_tokens[state.mode] += 1
        state = sm.feed(token_bytes[tok])
    attempts = sm.focus_attempts
    out = {
        "num_output": len(output_ids),
        "attended": attended,
        "attended_vanilla_equiv": vanilla_attended(P, len(output_ids)),
        "mode_tokens": {m: mode_tokens.get(m, 0) for m in (GLOBAL, "focus", "local")},
        "focus_attempts": len(attempts),
        "focus_valid": sum(a.valid for a in attempts),
    }
    if block_size:
        out["attended_block_tokens"] = attended_block_tokens
    return out


def replay_policy(policy, output_ids, token_bytes, layout, block_size, mask=True):
    """Account a finished response of a policy file (closedbook.policy_api). Step 0's query is the last
    prompt token, computed in the unmasked prefill, so it reads the whole prompt whatever the
    state; later steps read the policy's visible spans (all of the prompt when mask is False).
    attended_block_tokens counts decode steps only."""
    from .policy_api import check_spans

    P = layout["prompt_len"]
    sm = policy.new_state_machine(layout)
    state = sm.state
    attended = attended_block_tokens = 0
    mode_tokens = Counter()
    for t, tok in enumerate(output_ids):
        spans = check_spans(policy.visible_prompt_spans(state, layout), P) if mask and t else [(0, P)]
        attended += span_tokens(spans) + t
        attended_block_tokens += kept_block_tokens(spans, P + t, P, block_size)
        mode_tokens[state.mode] += 1
        state = sm.feed(token_bytes[tok])
    stats = sm.stats() if hasattr(sm, "stats") else {}
    return {**charged(attended, layout), "attended_block_tokens": attended_block_tokens,
            "attended_vanilla_equiv": vanilla_attended(P, len(output_ids)), "mode_tokens": dict(mode_tokens),
            "policy_stats": stats, "accounting": 2}
