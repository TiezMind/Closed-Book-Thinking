"""What training reads from a DA response, shared by the RL rollouts (closedbook.train.verl_agent) and SFT
(closedbook.train.sft): the prompt an arm renders for an item, the request's DA settings, and the replay of a
finished response (mask, per-step reads, modes, focus runs, forced tokens)."""
import functools
import threading

from closedbook.accounting import prompt_charges
from closedbook.harness import harness_meta, parse_arm
from closedbook.rules import Guard
from closedbook.tokens import token_bytes_table
from closedbook.visible import render, response_spans

from .items import example
from .mask import replay_spec, step_attended, step_reads

_lock = threading.Lock()
_token_bytes = {}


@functools.lru_cache(maxsize=None)
def arm(spec):
    a = parse_arm(spec)
    return a, a.load()


@functools.lru_cache(maxsize=512)
def rendered(tokenizer, spec, samples, source, item_id):
    _, policy = arm(spec)
    ex = example(samples, source, item_id)
    ids, layout = render(policy, tokenizer, ex.context, ex.question)
    return tuple(int(i) for i in ids), layout


def token_bytes(tokenizer, vocab_size):
    with _lock:
        if id(tokenizer) not in _token_bytes:
            _token_bytes[id(tokenizer)] = token_bytes_table(tokenizer, vocab_size)
        return _token_bytes[id(tokenizer)]


def settings(a, policy, layout, tokenizer, family, protocol, a_ref):
    """(da, harness, budget): the request's DA settings (the plugin's extra_args["da"]), the meta
    of the protocol's guard (None if it forces nothing) and the read budget in tokens."""
    budget = None if protocol.budget is None else int(protocol.budget * a_ref)
    da = {"policy_file": a.policy_file, "policy_sha": a.policy_sha, "options": dict(a.options),
          "layout": layout, "mask": a.masked}
    return da, harness_meta(protocol, policy, layout, tokenizer, family, budget), budget


def forced_tokens(policy, layout, meta, protocol, output_ids, table):
    """(by_controller, by_guard, fired): per output position the token the policy's controller and
    the guard force there (None where they force nothing; the engine applies the guard's last, so
    it wins, closedbook.controller) and the guard's summary."""
    T = len(output_ids)
    by_controller, by_guard, fired = [None] * T, [None] * T, {"fired": None, "fired_at": None}
    if hasattr(policy, "new_controller"):
        controller = policy.new_controller(layout, table)
        by_controller = [controller.decide(output_ids[:t]) for t in range(T)]
    if meta is not None:
        guard = Guard(protocol, meta, table, policy)
        by_guard = [guard.step(output_ids, t) for t in range(T)]
        fired = guard.summary()
    return by_controller, by_guard, fired


def _jsonable(v):
    if isinstance(v, bytes):
        return v.decode("latin-1")
    if isinstance(v, (set, frozenset)):
        return sorted(_jsonable(x) for x in v)
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if hasattr(v, "__dict__"):
        return {"type": type(v).__name__, **_jsonable(vars(v))}
    return repr(v)


def inconsistency(policy, layout, meta, protocol, output_ids, table):
    """Why a response's replay is not guard_consistent: the tokens the controller and the guard
    force ([position, token] pairs), the positions where the engine's token differs from the forced
    one, and the controller's state just before the first of them (its token table left out)."""
    by_controller, by_guard, fired = forced_tokens(policy, layout, meta, protocol, output_ids, table)
    mismatches = [{"t": t, "expected": g if g is not None else c, "got": o, "by": "guard" if g is not None else "controller"}
                  for t, (c, g, o) in enumerate(zip(by_controller, by_guard, output_ids))
                  if (g if g is not None else c) not in (None, o)]
    state = None
    if mismatches and hasattr(policy, "new_controller"):
        controller = policy.new_controller(layout, table)
        controller.decide(output_ids[: mismatches[0]["t"]])
        state = _jsonable({k: v for k, v in vars(controller).items() if k != "token_bytes"})
    return {"controller_forced": [[t, c] for t, c in enumerate(by_controller) if c is not None],
            "guard_forced": [[t, g] for t, g in enumerate(by_guard) if g is not None],
            "mismatches": mismatches, "controller_state": state, "guard": _jsonable(fired)}


def replay(policy, masked, layout, meta, protocol, output_ids, table, block_size):
    """(spec, trace, forced, stats) of a finished response: the replay mask (closedbook.train.mask.DASpec);
    per decode step the tokens attended (reads, summing to closedbook.accounting's attended), the policy
    mode (first letter) and the focus runs [t0, t1, chunks]; the positions the policy's controller
    or the guard forced; and
    per-response totals: attended counts the decode steps only, attended + charge_offset is the
    prompt-charged total (closedbook.accounting). meta is the guard's ({**da, **harness}), None for a
    protocol that forces nothing."""
    P, T = layout["prompt_len"], len(output_ids)
    spans = response_spans(policy, layout, output_ids, table) if masked else [[(0, P)]] * T
    spec = replay_spec(policy, layout, output_ids, table, block_size, mask=masked, spans=spans)
    reads = step_attended(spans)
    blocks = step_reads(spec)
    sm = policy.new_state_machine(layout)
    state, modes, focus = sm.state, [], []
    for t, tok in enumerate(output_ids):
        modes.append(state.mode)
        chunks = list(getattr(state, "chunks", ()) or ())
        if chunks and focus and focus[-1][1] == t and focus[-1][2] == chunks:
            focus[-1][1] = t + 1
        elif chunks:
            focus.append([t, t + 1, chunks])
        state = sm.feed(table[tok])
    by_controller, by_guard, fired = forced_tokens(policy, layout, meta, protocol, output_ids, table)
    decided = [c if g is None else g for c, g in zip(by_controller, by_guard)]
    forced = [d is not None for d in decided]
    consistent = all(d is None or d == o for d, o in zip(decided, output_ids))
    stats = {"prompt_len": P, "num_output": T, "attended": int(reads.sum()),
             "charge_offset": int(prompt_charges(layout)["prompt_charge"] - P), "attended_block_tokens": int(blocks.sum()),
             "mode_tokens": {m: modes.count(m) for m in set(modes)}, "forced": int(sum(forced)),
             "guard_consistent": bool(consistent), **fired,
             "policy_stats": sm.stats() if hasattr(sm, "stats") else {}}
    return spec, {"reads": reads, "modes": "".join(m[0] for m in modes), "focus": focus}, forced, stats
