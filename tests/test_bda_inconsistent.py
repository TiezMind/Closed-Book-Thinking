"""Rollouts the engine did not generate as the controller and guard force (guard_consistent False):
diagnosed, regenerated up to closedbook.train.verl_agent.REGENERATIONS times, else kept out of the loss; the run
stops on more than an occasional one."""
import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from closedbook.policy_api import load_policy  # noqa: E402
from closedbook.rules import get_protocol  # noqa: E402
from test_bda_rl import BYTES, EOS, POLICY_FILE, RESPONSE, g1_meta, ids, layout, simulate  # noqa: E402


def test_inconsistency_names_the_position_the_engine_ignored():
    from closedbook.train.replay import inconsistency, replay

    policy, lay = load_policy(POLICY_FILE), layout()
    meta = g1_meta(lay)
    out, forced, _ = simulate(policy, lay, meta, ids("<global>\n" + "abcdefgh" * 400))
    t = forced.index(True)
    bad = [*out[:t], (out[t] + 1) % 256, *out[t + 1:]]
    assert not replay(policy, True, lay, meta, get_protocol("g1"), bad, BYTES, 16)[3]["guard_consistent"]
    why = inconsistency(policy, lay, meta, get_protocol("g1"), bad, BYTES)
    assert why["mismatches"][0] == {"t": t, "expected": out[t], "got": bad[t], "by": "guard"}
    assert [t, out[t]] in why["guard_forced"] and why["controller_forced"] == [] and why["controller_state"] is None
    json.dumps(why)
    assert inconsistency(policy, lay, meta, get_protocol("g1"), out, BYTES)["mismatches"] == []


class Responses:
    """A server manager whose k-th response is consistent or not as scripted."""

    def __init__(self, consistent):
        self.consistent, self.calls = list(consistent), 0

    async def generate(self, request_id, prompt_ids, sampling_params):
        from verl.workers.rollout.replica import TokenOutput

        self.calls += 1
        return TokenOutput(token_ids=[1, 2, 3, EOS], log_probs=[-0.1] * 4, stop_reason="completed", num_preempted=0,
                           extra_fields={"da_kernel_block": 16, "da_attempts": 1, "da_plugin": None,
                                         "da_request": {"finish_reason": "stop", "k": self.calls}})


def agent(monkeypatch, tmp_path, consistent):
    import closedbook.train.verl_agent as A

    protocol = get_protocol("g1")
    script = iter(consistent)
    stats = lambda ok: {"guard_consistent": ok, "attended": 0, "attended_block_tokens": 0}  # noqa: E731
    monkeypatch.setattr(A, "load_arm", lambda spec: (SimpleNamespace(masked=False, policy_sha="s", options=(), id="arm"), object()))
    monkeypatch.setattr(A, "rendered", lambda *a: ((7, 8, 9), {"prompt_len": 3}))
    monkeypatch.setattr(A, "token_bytes", lambda *a: BYTES)
    monkeypatch.setattr(A, "settings", lambda *a: ({}, None, None))
    monkeypatch.setattr(A, "continuation_stops", lambda *a: {})
    monkeypatch.setattr(A, "replay", lambda *a: (SimpleNamespace(to_json=lambda: "{}"), {"reads": []},
                                                 [False, True, False, False], stats(next(script))))
    monkeypatch.setattr(A, "inconsistency", lambda *a: {"mismatches": [{"t": 1, "expected": 5, "got": 2, "by": "controller"}]})
    monkeypatch.setenv("DA_INCONSISTENT_LOG", str(tmp_path / "inc.jsonl"))
    loop = object.__new__(A.DAAgentLoop)
    loop.response_length, loop.family, loop.vocab_size = protocol.max_tokens, "qwen", 256
    loop.tokenizer = SimpleNamespace(decode=lambda ids, **k: "text")
    loop.server_manager = Responses(consistent)
    info = {"protocol": "g1", "arm": "a", "samples": "s", "source": "train/x", "id": "x-1", "a_ref": 1.0}
    out = asyncio.run(loop.run({"temperature": 1.0}, extra_info=info))
    log = tmp_path / "inc.jsonl"
    return out, loop.server_manager.calls, [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def test_a_consistent_rollout_is_unchanged(monkeypatch, tmp_path):
    out, calls, dumped = agent(monkeypatch, tmp_path, [True])
    s = out.extra_fields["da_stats"]
    assert calls == 1 and dumped == [] and out.response_mask == [1, 0, 1, 1]
    assert (s["inconsistent"], s["regenerated"], s["dropped_inconsistent"]) == (0, 0, False)


def test_an_inconsistent_rollout_is_dumped_and_regenerated(monkeypatch, tmp_path):
    out, calls, dumped = agent(monkeypatch, tmp_path, [False, False, True])
    s = out.extra_fields["da_stats"]
    assert calls == 3 and out.response_mask == [1, 0, 1, 1]
    assert (s["inconsistent"], s["regenerated"], s["dropped_inconsistent"]) == (2, 2, False)
    assert [d["attempt"] for d in dumped] == [1, 2]
    d = dumped[0]
    assert d["prompt_ids"] == [7, 8, 9] and d["output_ids"] == [1, 2, 3, EOS] and d["item"]["id"] == "x-1"
    assert d["mismatches"][0]["expected"] == 5 and d["request"]["stop_reason"] == "completed"
    assert d["request"]["num_preempted"] == 0 and d["request"]["extra_fields"]["da_request"]["k"] == 1


def test_a_rollout_still_inconsistent_after_3_regenerations_is_kept_out_of_the_loss(monkeypatch, tmp_path):
    out, calls, dumped = agent(monkeypatch, tmp_path, [False] * 4)
    s = out.extra_fields["da_stats"]
    assert calls == 4 and len(dumped) == 4 and out.response_mask == [0, 0, 0, 0]
    assert (s["inconsistent"], s["regenerated"], s["dropped_inconsistent"]) == (4, 3, True)


def batch(stats, mask=None, keys=None):
    n = len(stats)
    nt = {"correct": np.array([1.0, 0.0, 0.0, 1.0][:n]), "format_ok": np.ones(n),
          "uid": np.array(["q"] * n, dtype=object),
          "da_trace": np.array([{"reads": np.ones(2)} for _ in range(n)], dtype=object),
          "da_stats": np.array([{"a_ref": 1.0, "charge_offset": 0, **s} for s in stats], dtype=object),
          "extra_info": np.array([{"source": k[0], "id": k[1]} for k in keys or [("s", str(i)) for i in range(n)]], dtype=object)}
    return SimpleNamespace(batch={"response_mask": torch.ones(n, 2) if mask is None else mask}, non_tensor_batch=nt)


@pytest.fixture
def outcome_only(monkeypatch):
    import closedbook.train.advantage as A
    from closedbook.train.advantage import load_recipe

    r = load_recipe()
    for k, v in {"LAMBDA": 0.0, "BUDGET": None, "NORM_BY_STD": False}.items():
        monkeypatch.setattr(r, k, v)
    monkeypatch.setattr(A, "load_recipe", lambda path=None: r)
    monkeypatch.setattr(A, "_seen", {"steps": 0, "inconsistent": None})
    monkeypatch.delenv("DA_INCONSISTENT_PRIOR", raising=False)
    monkeypatch.delenv("DA_EXPECT_BATCHES", raising=False)
    return A


def test_a_dropped_rollout_leaves_the_loss_and_its_groups_baseline(outcome_only):
    A = outcome_only
    mask = torch.tensor([[1, 1], [1, 1], [0, 0], [1, 1]])  # the agent loop zeroes a dropped response's mask
    data = batch([{}, {}, {"dropped_inconsistent": True, "inconsistent": 4, "regenerated": 3}, {}], mask)
    adv = A.apply(data).batch["advantages"]
    # baseline over the other three: rewards 1, 0, 1 -> mean 2/3
    assert torch.allclose(adv[:, 0], torch.tensor([1 / 3, -2 / 3, 0.0, 1 / 3]))


def test_regeneration_metrics_count_per_step():
    from closedbook.train.advantage import metrics

    stats = [{"num_output": 2, "mode_tokens": {}, "attended": 1, "charge_offset": 0, "forced": 0, "attempts": 1,
              "fired": None, "a_ref": None, "arm": "a", **s}
             for s in ({}, {"regenerated": 1}, {"regenerated": 3, "dropped_inconsistent": True})]
    m = metrics(SimpleNamespace(batch={}, non_tensor_batch={"da_stats": np.array(stats, dtype=object)}))
    assert m["da/regenerated"] == 4.0 and m["da/dropped_inconsistent"] == 1.0


def test_the_run_stops_on_more_than_2_inconsistent_in_a_step_or_10_in_all(outcome_only, monkeypatch):
    A = outcome_only
    A.apply(batch([{"inconsistent": 4, "dropped_inconsistent": True}, {"inconsistent": 1}]))  # a rollout counts once
    with pytest.raises(RuntimeError, match="3 inconsistent rollouts in this step"):
        A.apply(batch([{"inconsistent": 2}, {"inconsistent": 1}, {"inconsistent": 1}]))
    monkeypatch.setattr(A, "_seen", {"steps": 0, "inconsistent": None})
    monkeypatch.setenv("DA_INCONSISTENT_PRIOR", "1")
    for _ in range(4):
        A.apply(batch([{"inconsistent": 1}, {"inconsistent": 1}]))  # 1 + 8 + ... in all
    A.apply(batch([{"inconsistent": 1}, {}]))  # 10
    with pytest.raises(RuntimeError, match="11 in all"):
        A.apply(batch([{"inconsistent": 1}, {}]))


def test_each_batch_must_draw_the_expected_items(outcome_only, monkeypatch, tmp_path):
    A = outcome_only
    f = tmp_path / "expect.json"
    f.write_text(json.dumps({"first_step": 51, "batches": [[["a", "1"], ["b", "2"]], [["c", "3"], ["d", "4"]]]}))
    monkeypatch.setenv("DA_EXPECT_BATCHES", str(f))
    A.apply(batch([{}, {}, {}, {}], keys=[("b", "2"), ("b", "2"), ("a", "1"), ("a", "1")]))
    with pytest.raises(RuntimeError, match="step 52 draws 1 items not in"):
        A.apply(batch([{}, {}], keys=[("c", "3"), ("e", "5")]))


def test_the_server_records_what_vllm_says_of_each_request():
    from closedbook.train.verl_server import request_record

    o = SimpleNamespace(finish_reason="stop", stop_reason=151645, num_preempted=0, token_ids=[1, 2])
    res = SimpleNamespace(finished=True, num_cached_tokens=64, outputs=[o],
                          metrics=SimpleNamespace(arrival_time=1.0, num_generation_tokens=2, spans=[1]))
    r = request_record(res)
    assert r["finish_reason"] == "stop" and r["vllm_stop_reason"] == 151645 and r["num_output"] == 2
    assert r["metrics"] == {"arrival_time": 1.0, "num_generation_tokens": 2}
    json.dumps(r)
    assert request_record(SimpleNamespace(finished=True, outputs=[], metrics=None))["finish_reason"] is None


def test_recording_passes_the_engines_outputs_through():
    from closedbook.train.verl_server import record_requests

    o = lambda n: SimpleNamespace(finished=n == 3, outputs=[SimpleNamespace(finish_reason="length" if n == 3 else None,  # noqa: E731
                                  stop_reason=None, token_ids=list(range(n)))], metrics=None)

    async def generate(prompt, sampling_params, request_id, priority=0):
        for n in (1, 2, 3):
            yield o(n)

    engine, final = SimpleNamespace(generate=generate), {}
    record_requests(engine, final)

    async def consume():
        return [r async for r in engine.generate(prompt=[0], sampling_params=None, request_id="r1", priority=0)]

    got = asyncio.run(consume())
    assert [len(r.outputs[0].token_ids) for r in got] == [1, 2, 3]
    assert final == {"r1": {"finished": True, "num_cached_tokens": None, "finish_reason": "length",
                            "vllm_stop_reason": None, "num_preempted": None, "num_output": 3, "metrics": None}}
