"""What each query of a DA response may attend to, outside vLLM (for training masks and analysis).

This is the definition the harness evaluates against: the vLLM plugin masks with it, and the
accounting (closedbook.accounting.replay_policy) counts with it; tests check all three agree.

Sequence layout: prompt tokens 0..P-1 (rendered by the policy, closedbook.policy_api.render_checked),
then response tokens r_0, r_1, ... at positions P, P+1, ...
  - Prompt positions attend causally to the whole prefix (the prefill is never masked).
  - The query at position P-1 (the last prompt token) produces r_0: it sees the whole prompt.
  - The query at position P+t-1 (holding r_{t-1}) produces r_t, t >= 1: it sees the prompt spans
    policy.visible_prompt_spans(state_t, layout), where state_t is the policy's state machine
    after reading r_0..r_{t-1} as bytes, plus every response position up to itself.

For da_v2 the spans are da_v2.visible_spans(mode, chunks, layout, global_view, landmark_tokens):
always-visible spans (attention sink, or with layout=sealed everything before magic chunk 1)
and the tail, plus by mode: global -> per global_view, focus -> the named chunks, local -> nothing.

    from closedbook.visible import load, response_spans, visible_blocks
    policy = load("policies/da_v2.py", {"layout": "sealed"})
    ids, layout = render(policy, tokenizer, context, question)
    spans = response_spans(policy, layout, response_ids, token_bytes)  # spans[t] for r_t
    blocks = visible_blocks(spans[t], P + t, P, block_size)            # KV blocks read for r_t

token_bytes: closedbook.tokens.token_bytes_table(tokenizer, vocab_size) (token id -> raw bytes).
"""
from .policy_api import check_spans, load_policy, render_checked
from .protocol import kept_blocks


def load(policy_file, options=None):
    return load_policy(policy_file, options=options)


def render(policy, tokenizer, context, question):
    """(prompt token ids, layout); raises if the prompt violates the policy contract."""
    return render_checked(policy, tokenizer, context, question)


def response_spans(policy, layout, response_ids, token_bytes):
    """[spans_t for t in range(len(response_ids))]: the prompt spans [(start, end)] the query that
    produces r_t may attend to (sorted, merged); spans_0 is the whole prompt."""
    P = layout["prompt_len"]
    sm = policy.new_state_machine(layout)
    state, out = sm.state, []
    for t, tok in enumerate(response_ids):
        out.append(check_spans(policy.visible_prompt_spans(state, layout), P) if t else [(0, P)])
        state = sm.feed(token_bytes[tok])
    return out


def visible_blocks(prompt_spans, num_tokens, prompt_len, block_size):
    """KV block indices a query at position num_tokens-1 reads with a block-granular kernel: the
    prompt spans rounded outward to blocks, plus every block holding response tokens."""
    return kept_blocks(prompt_spans, num_tokens, prompt_len, block_size)
