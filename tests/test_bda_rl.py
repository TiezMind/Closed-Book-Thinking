import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from closedbook.accounting import replay_policy
from closedbook.policy_api import load_policy
from closedbook.rules import Guard, get_protocol
from closedbook.visible import response_spans
from closedbook.train.advantage import load_recipe
from closedbook.train.mask import DASpec, da_mask_mod, pack, replay_spec, step_attended, step_reads

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
POLICY_FILE = ROOT / "policies" / "da_v2.py"
BYTES = [bytes([i]) for i in range(256)]
RESPONSE = ('<global>\nplan</global>\n<focus magic_chunks="2">look</focus>\n<local>note</local>\n'
            '<focus magic_chunks="1,3">x</focus>\n<answer>42</answer>')
EOS = 0


def layout(prompt_len=333, chunks=((40, 130), (130, 207), (207, 300))):
    spans = {f"chunk:{k}": list(s) for k, s in enumerate(chunks, 1)}
    spans["tail"] = [chunks[-1][1], prompt_len]
    return {"prompt_len": prompt_len, "spans": spans, "info": {"num_chunks": len(chunks)},
            "content": [list(c) for c in chunks], "question_start": chunks[-1][1]}


def ids(text=RESPONSE):
    return list(text.encode("latin-1"))


@pytest.fixture
def recipe(monkeypatch):
    r = load_recipe()
    for k, v in {"LAMBDA": 1.0, "BUDGET": None, "PENALTY_CAP": None, "COST": "cost_to_go", "NORM_BY_STD": False}.items():
        monkeypatch.setattr(r, k, v)
    return r


def test_cost_to_go_charges_later_reads_against_the_other_samples(recipe):
    reads = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0])]
    adv = recipe.advantages([1.0, 1.0], reads, np.array([1.0, 1.0]), ["q", "q"])
    # future reads: a [5, 3, 0], b [5, 0]; each is compared with the other's at the same step
    assert np.allclose(adv[0], [0.0, -3.0, 0.0]) and np.allclose(adv[1], [0.0, 3.0])


def test_cost_is_measured_in_reference_units_and_groups_are_separate(recipe):
    reads = [np.array([2.0, 2.0]), np.array([4.0, 4.0]), np.array([1.0])]
    adv = recipe.advantages([0.0, 0.0, 1.0], reads, np.array([2.0, 4.0, 1.0]), ["q", "q", "r"])
    assert np.allclose(adv[0], [0.0, 0.0]) and np.allclose(adv[1], [0.0, 0.0])
    assert np.allclose(adv[2], [0.0])  # a group of one has no baseline to beat


def test_sequence_cost_is_constant_per_response(recipe, monkeypatch):
    monkeypatch.setattr(recipe, "COST", "sequence")
    reads = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0])]
    adv = recipe.advantages([1.0, 0.0], reads, np.array([1.0, 1.0]), ["q", "q"])
    assert np.allclose(adv[0], 0.5 + 3.0) and np.allclose(adv[1], -0.5 - 3.0)


def test_budget_charges_only_the_excess_over_it(recipe, monkeypatch):
    monkeypatch.setattr(recipe, "BUDGET", 7.0)
    reads = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0])]
    # totals 6 and 9 against 7: a is within budget (no cost), b's excess 2 caps its cost-to-go [5, 0]
    adv = recipe.advantages([1.0, 1.0], reads, np.array([1.0, 1.0]), ["q", "q"], np.array([0.0, 0.0]))
    assert np.allclose(adv[0], [2.0, 0.0, 0.0]) and np.allclose(adv[1], [-2.0, 0.0])
    # a prompt charge of 3 puts a 2 over too: its cost-to-go [5, 3, 0] capped at 2
    adv = recipe.advantages([1.0, 1.0], reads, np.array([1.0, 1.0]), ["q", "q"], np.array([3.0, 0.0]))
    assert np.allclose(adv[0], [0.0, -2.0, 0.0]) and np.allclose(adv[1], [0.0, 2.0])
    with pytest.raises(ValueError, match="offsets"):
        recipe.advantages([1.0, 1.0], reads, np.array([1.0, 1.0]), ["q", "q"])


def test_protocol_ok_follows_the_policy_stats():
    from closedbook.train.traces import format_ok, protocol_ok

    rec = lambda **st: {"policy_stats": st}  # noqa: E731
    assert protocol_ok(rec()) and protocol_ok(rec(focus_attempts=2, focus_valid=2))
    assert not protocol_ok(rec(focus_attempts=2, focus_valid=1)) and not protocol_ok(rec(focus_attempts=0, focus_valid=0))
    assert protocol_ok(rec(note_blocks=1, hidden_at=40)) and not protocol_ok(rec(note_blocks=0, hidden_at=3))
    assert not protocol_ok(rec(note_blocks=1, hidden_at=None))
    ok = {"finish_reason": "stop", "response": "<notes>x</notes><answer>1</answer>", "policy_stats": {"note_blocks": 1, "hidden_at": 5}}
    assert format_ok(ok) and not format_ok({**ok, "response": "<answer>1</answer><answer>2</answer>"})


def test_outcome_only_when_lambda_is_zero(recipe, monkeypatch):
    monkeypatch.setattr(recipe, "LAMBDA", 0.0)
    monkeypatch.setattr(recipe, "NORM_BY_STD", True)
    adv = recipe.advantages([1.0, 0.0], [np.ones(3), np.ones(2)], np.array([np.nan, np.nan]), ["q", "q"])
    assert adv[0].shape == (3,) and np.allclose(adv[0], adv[0][0]) and adv[0][0] > 0 > adv[1][0]


def test_read_cost_needs_the_reference(recipe):
    with pytest.raises(ValueError, match="a_ref"):
        recipe.advantages([1.0, 0.0], [np.ones(2), np.ones(2)], np.array([1.0, np.nan]), ["q", "q"])


def test_apply_masks_forced_tokens(recipe, monkeypatch):
    import closedbook.train.advantage as A

    monkeypatch.setattr(A, "load_recipe", lambda path=None: recipe)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]])
    data = SimpleNamespace(batch={"response_mask": mask}, non_tensor_batch={
        "correct": np.array([1.0, 0.0]), "format_ok": np.array([1.0, 1.0]), "uid": np.array(["q", "q"], dtype=object),
        "da_trace": np.array([{"reads": np.array([1, 2, 3])}, {"reads": np.array([1, 1, 1])}], dtype=object),
        "da_stats": np.array([{"a_ref": 1.0, "charge_offset": 0}, {"a_ref": 1.0, "charge_offset": 0}], dtype=object)})
    out = A.apply(data).batch["advantages"]
    assert out.shape == mask.shape and (out[mask == 0] == 0).all()
    assert torch.allclose(out[0, :2], torch.tensor([0.5 - (5.0 - 2.0), 0.5 - (3.0 - 1.0)]))


def test_probs_diff_is_per_arm_over_policy_tokens():
    from closedbook.train.advantage import probs_diff

    lp = torch.log(torch.tensor([[0.5, 0.5, 0.9], [0.2, 0.2, 0.2], [0.3, 0.3, 0.3]]))
    old = torch.log(torch.tensor([[0.4, 0.5, 0.1], [0.2, 0.2, 0.2], [0.3, 0.1, 0.3]]))
    mask = torch.tensor([[1, 1, 0], [1, 1, 1], [1, 1, 1]])
    batch = SimpleNamespace(batch={"rollout_log_probs": lp, "old_log_probs": old, "response_mask": mask})
    got = probs_diff(batch, ["da", "vanilla", "da"])
    assert got["da/probs_diff_max/da"] == pytest.approx(0.2)  # the forced token (0.8 off) is excluded
    assert got["da/probs_diff_mean/da"] == pytest.approx(0.3 / 5)
    assert got["da/probs_diff_mean/vanilla"] == pytest.approx(0.0, abs=1e-7)


@pytest.mark.parametrize("options", [{}, {"global_view": "landmark", "landmark_tokens": 24}])
def test_step_attended_sums_to_accounting(options):
    policy, lay, out = load_policy(POLICY_FILE, options=options), layout(), ids()
    reads = step_attended(response_spans(policy, lay, out, BYTES))
    ref = replay_policy(policy, out, BYTES, lay, 16)
    assert len(reads) == len(out) and reads[0] == lay["prompt_len"] and int(reads.sum()) == ref["attended_decode"]


def g1_meta(lay):
    return {"prompt_len": lay["prompt_len"], "layout": lay, "mask": True, "exit_ids": ids("\n<answer>"),
            "close_ids": ids("</answer>"), "prefix_ids": [], "budget_tokens": None, "eos_id": EOS}


def simulate(policy, lay, meta, script, limit=4000):
    """A response as the engine produces it under g1: the guard's token where it forces one, the
    script's next token elsewhere."""
    guard, out, forced, it = Guard(get_protocol("g1"), meta, BYTES, policy), [], [], iter(script)
    while len(out) < limit and (not out or out[-1] != EOS):
        f = guard.step(out, len(out))
        forced.append(f is not None)
        out.append(f if f is not None else next(it))
    return out, forced, guard


@pytest.mark.parametrize("script", [ids(RESPONSE) + [EOS], ids("<global>\n" + "abcdefgh" * 400)])
def test_replay_recovers_what_the_guard_forced(script):
    from closedbook.train.replay import replay
    from closedbook.accounting import prompt_charges

    policy, lay = load_policy(POLICY_FILE), layout()
    meta = g1_meta(lay)
    out, forced, guard = simulate(policy, lay, meta, script)
    spec, trace, got, stats = replay(policy, True, lay, meta, get_protocol("g1"), out, BYTES, 16)
    assert got == forced and any(forced) and stats["guard_consistent"]
    assert stats["forced"] == sum(forced) and stats["fired"] == guard.summary()["fired"]
    charge = prompt_charges(lay)["prompt_charge"]  # the guard counts the prompt charge, rollouts decode reads
    assert stats["attended"] == int(trace["reads"].sum()) == guard.attended - charge + lay["prompt_len"]
    assert stats["attended_block_tokens"] == int(step_reads(spec).sum())
    assert len(trace["modes"]) == len(out) and DASpec.from_json(spec.to_json()) == spec


def test_replay_exports_modes_and_focus_runs():
    from closedbook.train.replay import replay

    policy, lay, out = load_policy(POLICY_FILE), layout(), ids()
    spec, trace, forced, stats = replay(policy, True, lay, None, get_protocol("g1"), out, BYTES, 16)
    assert not any(forced) and stats["fired"] is None
    assert set(trace["modes"]) >= {"g", "f", "l"} and sum(stats["mode_tokens"].values()) == len(out)
    assert [run[2] for run in trace["focus"]] == [[2], [1, 3]]
    for t0, t1, _ in trace["focus"]:
        assert set(trace["modes"][t0:t1]) == {"f"}


def test_replay_of_the_nomask_arm_is_causal():
    from closedbook.train.replay import replay

    policy, lay, out = load_policy(POLICY_FILE), layout(), ids()
    P, T = lay["prompt_len"], len(out)
    spec, trace, _, stats = replay(policy, False, lay, None, get_protocol("g1"), out, BYTES, 16)
    assert (trace["reads"] == P + np.arange(T)).all() and stats["attended"] == T * P + T * (T - 1) // 2
    assert spec == replay_spec(policy, lay, out, BYTES, 16, mask=False)


def test_engine_masks_follow_the_packed_micro_batch():
    from closedbook.train.verl_ext import da_block_masks

    policy, out = load_policy(POLICY_FILE), ids()
    lays = [layout(), layout(310, ((70, 150), (150, 240), (240, 302)))]
    specs = [replay_spec(policy, lay, out, BYTES, 16) for lay in lays]
    lengths = [lay["prompt_len"] + len(out) for lay in lays]
    total = sum(lengths) + 7  # a static pad after the sequences
    nested = torch.nested.nested_tensor([torch.zeros(n, dtype=torch.long) for n in lengths], layout=torch.jagged)
    hf = SimpleNamespace(_attn_implementation="da_flex", get_text_config=lambda: SimpleNamespace(layer_types=None))
    engine = SimpleNamespace(use_ulysses_sp=False, model_config=SimpleNamespace(hf_config=hf))
    pads = {"pad_size": 7}
    masks = da_block_masks(engine, {"input_ids": nested}, {"input_ids": torch.zeros(1, total, dtype=torch.long)},
                           pads, [s.to_json() for s in specs])
    q, k = torch.arange(total)[:, None], torch.arange(total)[None, :]
    want = da_mask_mod(pack(specs, lengths, total, "cpu", 16))(0, 0, q, k)
    assert (masks["full_attention"].mask_mod(0, 0, q, k) == want).all() and "sliding_attention" not in masks
    with pytest.raises(ValueError, match="DA spec covers"):
        da_block_masks(engine, {"input_ids": nested}, {"input_ids": torch.zeros(1, total, dtype=torch.long)},
                       pads, [specs[1].to_json(), specs[0].to_json()])
    # Under Ulysses SP the model sees its shard of the sequence; the masks still cover all of it.
    sp = SimpleNamespace(use_ulysses_sp=True, model_config=engine.model_config)
    shard = torch.zeros(1, (total + 1) // 2, dtype=torch.long)
    masks = da_block_masks(sp, {"input_ids": nested}, {"input_ids": shard}, {"pad_size": 7 + total % 2},
                           [s.to_json() for s in specs])
    assert masks["full_attention"].shape[-1] == 2 * shard.shape[-1]


def test_reward_rubric_is_the_harness_rubric(monkeypatch):
    from closedbook.data import Example
    from closedbook.evaluate import qa_hash
    from closedbook.train import reward

    ex = Example("ZS/quality", "q-0", "context", "Which?", answer="B")
    other = Example("ZS/quality", "q-1", "context", "Which?", answer="C", rubric="inline")
    monkeypatch.setattr(reward, "_stored_rubrics", lambda source: {"q-0": (qa_hash(ex), "stored"),
                                                                   "q-1": (qa_hash(other), "stored")})
    assert reward.rubric(ex) == "stored" and reward.rubric(other) == "inline"
    assert reward.scorable(ex) and not reward.scorable(Example("ZS/quality", "q-2", "c", "Which?", answer="A"))
    assert reward.scorable(Example("RULER/x", "r-0", "c", "Which?", meta={"expected": ["7"]}))
    stale = Example("ZS/quality", "q-0", "context", "Which?", answer="D")
    assert reward.rubric(stale) is None


def test_per_source_sample_caps_each_source_reproducibly():
    from closedbook.train.rl import per_source_sample

    keys = {("a", f"x{i}") for i in range(10)} | {("b", "y0"), ("b", "y1")}
    kept = per_source_sample(keys, 3)
    assert sum(s == "a" for s, _ in kept) == 3 and {("b", "y0"), ("b", "y1")} <= kept
    assert per_source_sample(keys | {("c", "z0")}, 3) == kept | {("c", "z0")}
    assert per_source_sample(keys, 0) == keys


def test_relaunched_runs_keep_the_metrics_of_earlier_launches(tmp_path):
    from closedbook.train.rl import keep_metrics, read_metrics

    def launch(steps):
        keep_metrics(tmp_path)
        (tmp_path / "metrics.jsonl").write_text("".join(json.dumps({"step": s, "data": {"x": x}}) + "\n"
                                                        for s, x in steps))

    keep_metrics(tmp_path)  # a first launch: nothing to keep
    launch([(1, 1), (2, 2), (3, 3)])
    launch([(3, 30), (4, 4)])  # resumed from the checkpoint at step 2
    launch([(5, 5)])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["metrics.1.jsonl", "metrics.2.jsonl", "metrics.jsonl"]
    assert read_metrics(tmp_path) == {1: {"x": 1}, 2: {"x": 2}, 3: {"x": 30}, 4: {"x": 4}, 5: {"x": 5}}
