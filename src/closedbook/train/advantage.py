"""The "bda" advantage estimator and the DA metrics of a rollout batch.

Per response: correctness and format from the reward (closedbook.train.reward, the reward loop's extra info),
per-step reads and the reference cost from the rollout (closedbook.train.verl_agent: da_trace, da_stats); the
recipe (--recipe, $DA_RECIPE, or recipes/qwen3.6-27b-think-notes.py) turns them into per-token advantages.
"""
import functools
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

NAME = "bda"
RECIPE = Path(__file__).resolve().parents[3] / "recipes" / "qwen3.6-27b-think-notes.py"


@functools.lru_cache(maxsize=None)
def load_recipe(path=None):
    path = Path(path or os.environ.get("DA_RECIPE") or RECIPE)
    spec = importlib.util.spec_from_file_location("recipe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unsupported(*args, **kwargs):
    raise RuntimeError("the bda estimator needs the whole batch; closedbook.train.verl_ext routes compute_advantage to closedbook.train.advantage.apply")


def per_response(data):
    """(rewards, reads, a_ref, groups, offsets) of a batch: offsets[i] + reads[i].sum() is response
    i's prompt-charged attended total, in a_ref's units."""
    recipe, nt = load_recipe(), data.non_tensor_batch
    rewards = np.array([recipe.reward(c, f) for c, f in zip(nt["correct"], nt["format_ok"], strict=True)])
    reads = [np.asarray(tr["reads"], dtype=np.float64) for tr in nt["da_trace"]]
    a_ref = np.array([np.nan if s["a_ref"] is None else float(s["a_ref"]) for s in nt["da_stats"]])
    offsets = np.array([float(s["charge_offset"]) for s in nt["da_stats"]])
    return rewards, reads, a_ref, nt["uid"], offsets


MAX_INCONSISTENT_PER_STEP, MAX_INCONSISTENT = 2, 10
_seen = {"steps": 0, "inconsistent": None}


def check_inconsistent(stats):
    """Stops the run when the rollouts closedbook.train.verl_agent found inconsistent (at least once: a rollout
    and its regenerations count once, so a dropped one alone does not stop it) are more than
    MAX_INCONSISTENT_PER_STEP in a step or MAX_INCONSISTENT in all, counting $DA_INCONSISTENT_PRIOR
    ones of earlier launches: at the observed 1 in 11,904 either means a systematic fault, not a
    rare one."""
    if _seen["inconsistent"] is None:
        _seen["inconsistent"] = int(os.environ.get("DA_INCONSISTENT_PRIOR", "0"))
    step = sum(s.get("inconsistent", 0) > 0 for s in stats)
    _seen["inconsistent"] += step
    if step > MAX_INCONSISTENT_PER_STEP or _seen["inconsistent"] > MAX_INCONSISTENT:
        raise RuntimeError(f"{step} inconsistent rollouts in this step, {_seen['inconsistent']} in all "
                           f"(limits {MAX_INCONSISTENT_PER_STEP}, {MAX_INCONSISTENT}): a systematic fault; "
                           f"see {os.environ.get('DA_INCONSISTENT_LOG')}")


def check_batch(nt):
    """With $DA_EXPECT_BATCHES (a JSON {"first_step": s, "batches": [[[source, id], ...], ...]}), the
    k-th batch of this launch must draw exactly the items of batches[k] (as a set), e.g. the other
    arm's at the same steps after a resume; checked before the update."""
    path = os.environ.get("DA_EXPECT_BATCHES")
    if not path:
        return
    expect = json.loads(Path(path).read_text())
    k, _seen["steps"] = _seen["steps"], _seen["steps"] + 1
    got = {(e["source"], e["id"]) for e in nt["extra_info"]}
    want = {tuple(x) for x in expect["batches"][k]}
    if got != want:
        raise RuntimeError(f"step {expect['first_step'] + k} draws {len(got - want)} items not in {path} "
                           f"and misses {len(want - got)}: {sorted(got ^ want)[:6]}")
    print(f"DA_EXPECT_BATCHES: step {expect['first_step'] + k} draws the expected {len(want)} items", flush=True)


def apply(data):
    import torch

    mask = data.batch["response_mask"]
    check_batch(data.non_tensor_batch)
    stats = list(data.non_tensor_batch["da_stats"])
    check_inconsistent(stats)
    rewards, reads, a_ref, groups, offsets = per_response(data)
    # a response kept out of the loss is kept out of its group's baseline too: a group of its own
    groups = np.array([f"dropped:{i}" if s.get("dropped_inconsistent") else g
                       for i, (g, s) in enumerate(zip(groups, stats))], dtype=object)
    adv = load_recipe().advantages(rewards, reads, a_ref, groups, offsets)
    out = torch.zeros(mask.shape, dtype=torch.float32)
    for i, a in enumerate(adv):
        if len(a) > mask.shape[1]:
            raise ValueError(f"response {i}: {len(a)} advantages for {mask.shape[1]} positions")
        out[i, : len(a)] = torch.as_tensor(a, dtype=torch.float32)
    out = out.to(mask.device) * mask
    data.batch["advantages"] = out
    data.batch["returns"] = out
    return data


def metrics(batch):
    nt = batch.non_tensor_batch
    if "da_stats" not in nt:
        return {}
    stats = list(nt["da_stats"])
    tokens = lambda s, m: s["mode_tokens"].get(m, 0)  # noqa: E731
    out = {
        "da/response_tokens": np.mean([s["num_output"] for s in stats]),
        **{f"da/{m}_tokens": np.mean([tokens(s, m) for s in stats])
           for m in sorted({"global"} | {m for s in stats for m in s["mode_tokens"]})},
        "da/attended_decode": np.mean([s["attended"] for s in stats]),
        "da/attended": np.mean([s["attended"] + s["charge_offset"] for s in stats]),
        "da/forced_tokens": np.mean([s["forced"] for s in stats]),
        "da/resubmitted": float(sum((s["attempts"] or 1) > 1 for s in stats)),
        "da/regenerated": float(sum(s.get("regenerated", 0) for s in stats)),
        "da/dropped_inconsistent": float(sum(bool(s.get("dropped_inconsistent")) for s in stats)),
    }
    for reason in ("loop", "length", "budget"):
        out[f"da/fired_{reason}"] = np.mean([s["fired"] == reason for s in stats])
    charged = np.array([s["attended"] + s["charge_offset"] for s in stats], dtype=np.float64)
    top = np.sort(charged)[::-1][: max(1, int(np.ceil(0.01 * len(charged))))]
    out["da/top1pct_share"] = top.sum() / charged.sum() if charged.sum() > 0 else 0.0
    ref = np.array([c / s["a_ref"] for c, s in zip(charged, stats) if s["a_ref"]])
    recipe = load_recipe()
    if len(ref):
        out["da/attended_over_ref"] = ref.mean()
        if recipe.BUDGET is not None:
            out["da/over_budget"] = np.mean(ref > recipe.BUDGET)
            if "correct" in nt and len(ref) == len(stats):
                excess = np.maximum(0.0, ref - recipe.BUDGET)
                penalty = getattr(recipe, "PRICE", recipe.LAMBDA) * excess
                if getattr(recipe, "PENALTY_CAP", None) is not None:
                    penalty = np.minimum(penalty, recipe.PENALTY_CAP)
                out["da/reward"] = np.mean(nt["correct"].astype(np.float64) - penalty)
                if "uid" in nt:
                    uid, correct = np.asarray(nt["uid"]), nt["correct"].astype(np.float64)
                    groups = [uid == u for u in dict.fromkeys(uid.tolist())]
                    out["da/groups_correct_vary"] = np.mean([np.ptp(correct[g]) > 0 for g in groups])
                    out["da/groups_cost_vary"] = np.mean([np.ptp(penalty[g]) > 1e-9 for g in groups])
    for key in ("correct", "format_ok", "judge_error", "judge_retries"):
        if key in nt:
            out[f"da/{key}"] = np.mean(nt[key].astype(np.float64))
    if "correct" in nt and "data_source" in nt:
        correct, sources = nt["correct"].astype(np.float64), np.asarray(nt["data_source"])
        for source in sorted(set(sources.tolist())):
            out[f"da/acc/{source}"] = correct[sources == source].mean()
    out.update(probs_diff(batch, [s["arm"] for s in stats]))
    return {k: float(v) for k, v in out.items()}


def probs_diff(batch, arms):
    """Per arm, |p_rollout - p_actor| over the policy's own tokens: the engine sampled under the DA
    mask and the actor recomputed under the replayed one, so a mask mismatch shows here first."""
    import torch

    b = batch.batch
    if "rollout_log_probs" not in b.keys() or "old_log_probs" not in b.keys():
        return {}
    mask = b["response_mask"].bool()
    diff = (b["rollout_log_probs"].exp() - b["old_log_probs"].exp()).abs()
    out = {}
    for arm in sorted(set(arms)):
        rows = torch.tensor([a == arm for a in arms], device=mask.device)
        m = mask[rows]
        d = diff[rows][m]
        if d.numel():
            out[f"da/probs_diff_mean/{arm}"] = d.mean().item()
            out[f"da/probs_diff_max/{arm}"] = d.max().item()
    return out
