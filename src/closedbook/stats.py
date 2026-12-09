"""Metrics of harness runs and paired comparisons.

Every metric is an equal-weight mean over the sources of a per-source mean over items, as in the
paper's tables, except attended_median (pooled over items). A run is the (arm, seed) outputs of one
model on a tier's items; several seeds are averaged per item first. Comparisons are paired by item
(both sides must cover every item of the tier) and their intervals come from a bootstrap that
resamples items within each source, which keeps the source weights.

Metrics: acc (judge sees the full response; the primary accuracy), acc_answer (judge sees only
the last <answer>; a guard against responses that game the full-response judge), attended (mean
attended tokens per response, paper Sec. 4), decode_steps, format_fail (no <answer>), hit_max
(stopped at max_tokens), guard_fired (the protocol's guard or budget forced the exit),
prompt_tokens, and robust views of the cost: attended_median and attended_p95 (pooled over
items), attended_trim10 (per-source 10% trimmed mean, then averaged over sources). For attributing
a cost change: attended_prompt (attended - attended_decode, the charge of the prompt tokens before
the last) and visible_share (attended_decode over what the same decode steps would see with the
whole prompt visible; 1 for vanilla).
"""
import json

import numpy as np

from .harness import model_info, parse_arm, read_jsonl, run_dir, tier_items
from .rules import REFERENCE_ARM

METRICS = ("acc", "acc_answer", "attended", "attended_median", "attended_trim10", "attended_p95", "attended_decode",
           "attended_cached", "attended_prompt", "visible_share", "decode_steps", "format_fail", "hit_max",
           "guard_fired", "prompt_tokens")
RELATIVE = ("attended", "attended_median", "attended_trim10", "attended_p95", "attended_decode", "attended_cached",
            "attended_prompt", "decode_steps", "prompt_tokens")

# A saving is tagged "concise" when fewer decode steps account for more than this share of it.
CONCISE_SHARE = 0.5


class IncompleteRun(RuntimeError):
    pass


def load_run(model, split, protocol, items, arm_id, seeds):
    """{source: {metric: per-item array}} of an arm on the items, averaged over seeds."""
    per_seed = []
    for s in seeds:
        d = run_dir(model.tag, split, protocol, arm_id, s)
        if (d / "CHECK_FAILED").exists():
            raise IncompleteRun(f"{d}: plugin accounting check failed; its results are not usable")
        gens = {(r["source"], r["id"]): r for r in read_jsonl(d / "generations.jsonl")}
        full = {(r["source"], r["id"]): r for r in read_jsonl(d / "judgments_full.jsonl")}
        ans = {(r["source"], r["id"]): r for r in read_jsonl(d / "judgments_answer.jsonl")}
        out = {}
        for source, exs in items.items():
            keys = [(source, ex.id) for ex in exs]
            lack = [k for k in keys if k not in gens or k not in full or k not in ans]
            if lack:
                raise IncompleteRun(f"{d}: {len(lack)} of {len(keys)} {source} items lack a generation or a "
                                    f"judgment, e.g. {lack[0]}")
            g = [gens[k] for k in keys]
            if any(r.get("accounting") != 2 for r in g):
                raise IncompleteRun(f"{d}: records without the prompt-charged accounting (accounting != 2); regenerate them")
            out[source] = {
                "acc": np.array([full[k]["correct"] for k in keys], float),
                "acc_answer": np.array([ans[k]["correct"] for k in keys], float),
                "attended": np.array([r["attended"] for r in g], float),
                "attended_decode": np.array([r["attended_decode"] for r in g], float),
                "attended_cached": np.array([r["attended_cached"] for r in g], float),
                "attended_prompt": np.array([r["attended"] - r["attended_decode"] for r in g], float),
                "attended_full_decode": np.array([r["attended_vanilla_equiv"] for r in g], float),
                "decode_steps": np.array([r["num_output"] for r in g], float),
                "format_fail": np.array([full[k]["format_failure"] for k in keys], float),
                "hit_max": np.array([r["finish_reason"] == "length" for r in g], float),
                "guard_fired": np.array([bool(r.get("fired")) for r in g], float),
                "prompt_tokens": np.array([r["prompt_tokens"] for r in g], float),
                "judge_error": np.array([full[k]["judge_error"] or ans[k]["judge_error"] for k in keys], float),
            }
        per_seed.append(out)
    return {s: {m: np.mean([r[s][m] for r in per_seed], axis=0) for m in per_seed[0][s]} for s in per_seed[0]}


def _trimmed(x, proportion=0.1):
    x = np.sort(x, axis=-1)
    k = int(proportion * x.shape[-1])
    return x[..., k: x.shape[-1] - k].mean(axis=-1)


def _stat(run, metric, idx=None):
    """The metric of a run; with idx ({source: (B, n) indices}) the B bootstrap replicates."""
    if metric in ("attended_median", "attended_p95"):
        cols = [run[s]["attended"] if idx is None else run[s]["attended"][idx[s]] for s in run]
        q = 0.5 if metric == "attended_median" else 0.95
        return np.quantile(np.concatenate(cols, axis=-1), q, axis=-1)
    if metric == "attended_trim10":
        vals = [_trimmed(run[s]["attended"] if idx is None else run[s]["attended"][idx[s]]) for s in run]
        return np.mean(vals, axis=0)
    if metric == "visible_share":
        return _stat(run, "attended_decode", idx) / _stat(run, "attended_full_decode", idx)
    vals = [run[s][metric].mean() if idx is None else run[s][metric][idx[s]].mean(axis=1) for s in run]
    return np.mean(vals, axis=0)


def summarize(run):
    out = {m: float(_stat(run, m)) for m in METRICS}
    out["judge_errors"] = int(sum(run[s]["judge_error"].sum() for s in run))
    out["items"] = int(sum(len(run[s]["acc"]) for s in run))
    return out


def compare(cand, ref, B=4000, seed=0):
    """Paired comparison: per metric the candidate and reference values, the difference (relative
    change for attended, attended_median, decode_steps, prompt_tokens) and its 90% and 95% bootstrap
    intervals."""
    rng = np.random.default_rng(seed)
    idx = {s: rng.integers(0, len(cand[s]["acc"]), size=(B, len(cand[s]["acc"]))) for s in cand}
    out = {}
    for m in METRICS:
        c, r = _stat(cand, m), _stat(ref, m)
        cb, rb = _stat(cand, m, idx), _stat(ref, m, idx)
        relative = m in RELATIVE
        d, db = (c / r - 1, cb / rb - 1) if relative else (c - r, cb - rb)
        q = np.quantile(db, [0.025, 0.05, 0.95, 0.975])
        out[m] = {"cand": float(c), "ref": float(r), "delta": float(d), "relative": relative,
                  "lo95": float(q[0]), "lo90": float(q[1]), "hi90": float(q[2]), "hi95": float(q[3])}
    out["items"] = int(sum(len(cand[s]["acc"]) for s in cand))
    return out


def bootstrap_reps(a, b=None, relative=False, B=4000, seed=0):
    """Source-stratified paired bootstrap for any per-item measurement: a and b are {source: array}
    over the same items (b None: the mean of a alone). The statistic is the equal-weight mean over
    sources of per-source means; returns the point value of a - b (a / b - 1 with relative) and its
    B replicates. The resampled items depend only on the seed and the per-source item counts, so
    calls with the same seed on the same items share them."""
    rng = np.random.default_rng(seed)
    sources = [s for s in a if len(a[s])]
    idx = {s: rng.integers(0, len(a[s]), size=(B, len(a[s]))) for s in sources}

    def stat(x, boot):
        return np.mean([np.asarray(x[s], float)[idx[s]].mean(axis=1) if boot else np.mean(x[s]) for s in sources],
                       axis=0)

    pa, ba = stat(a, False), stat(a, True)
    if b is None:
        return pa, ba
    pb, bb = stat(b, False), stat(b, True)
    return (pa / pb - 1, ba / bb - 1) if relative else (pa - pb, ba - bb)


def bootstrap_diff(a, b=None, relative=False, B=4000, seed=0):
    """bootstrap_reps' point value and 95% percentile interval."""
    d, db = bootstrap_reps(a, b, relative, B, seed)
    lo, hi = np.quantile(db, [0.025, 0.975])
    sources = [s for s in a if len(a[s])]
    return {"value": float(d), "lo95": float(lo), "hi95": float(hi),
            "items": int(sum(len(a[s]) for s in sources)), "sources": len(sources)}


def attribute(cmp):
    """Split the change of mean attended (candidate - reference, token-steps) exactly into the prompt
    charge, the number of decode steps and the tokens visible per step:
        prompt   the change of attended_prompt
        steps    (S_c - S_r) * V_r, V = attended_decode / decode_steps (both equal-weight means)
        visible  S_c * (V_c - V_r)
    V falls with a smaller visible set and with a shorter prompt. Also the share of a saving due to
    fewer steps and the "concise" tag (more than CONCISE_SHARE of a saving from fewer steps)."""
    total = cmp["attended"]["cand"] - cmp["attended"]["ref"]
    s_c, s_r = cmp["decode_steps"]["cand"], cmp["decode_steps"]["ref"]
    v_c, v_r = cmp["attended_decode"]["cand"] / s_c, cmp["attended_decode"]["ref"] / s_r
    parts = {"prompt": cmp["attended_prompt"]["cand"] - cmp["attended_prompt"]["ref"],
             "steps": (s_c - s_r) * v_r, "visible": s_c * (v_c - v_r)}
    steps_share = parts["steps"] / total if total < 0 else None
    return {"total": total, "ref": cmp["attended"]["ref"], **parts, "steps_share": steps_share,
            "concise": steps_share is not None and steps_share > CONCISE_SHARE}


def format_attribution(att, cmp):
    ref = att["ref"]
    share = "n/a (no saving)" if att["steps_share"] is None else f"{att['steps_share']:.0%}"
    return (f"Change of mean attended {att['total'] / ref:+.1%} of the reference: prompt {att['prompt'] / ref:+.1%}, "
            f"decode steps {att['steps'] / ref:+.1%}, visible per step {att['visible'] / ref:+.1%}. Decode steps "
            f"{cmp['decode_steps']['ref']:.0f} -> {cmp['decode_steps']['cand']:.0f}; visible share "
            f"{cmp['visible_share']['ref']:.3f} -> {cmp['visible_share']['cand']:.3f}. Share of the saving from fewer "
            f"steps: {share}" + (" -> tagged **concise**." if att["concise"] else "."))


def format_comparison(cmp):
    lines = ["| metric | candidate | reference | delta | 90% CI | 95% CI |", "|---|---|---|---|---|---|"]
    for m in METRICS:
        v = cmp[m]
        fmt = (lambda x: f"{x / 1e6:.3f}M") if m.startswith("attended") or m == "prompt_tokens" else (lambda x: f"{x:.4f}" if abs(x) < 10 else f"{x:.1f}")
        dfmt = (lambda x: f"{x:+.2%}") if v["relative"] else (lambda x: f"{x:+.4f}")
        lines.append(f"| {m} | {fmt(v['cand'])} | {fmt(v['ref'])} | {dfmt(v['delta'])} | [{dfmt(v['lo90'])}, "
                     f"{dfmt(v['hi90'])}] | [{dfmt(v['lo95'])}, {dfmt(v['hi95'])}] |")
    return "\n".join(lines)


def main(argv=None):
    import argparse

    from .harness import load_tiers

    ap = argparse.ArgumentParser(prog="python -m closedbook.stats")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report", help="metrics of arms on a tier")
    p.add_argument("--arms", nargs="+", required=True)
    p = sub.add_parser("compare", help="paired comparison of a candidate arm with a reference arm")
    p.add_argument("--candidate", required=True)
    p.add_argument("--reference", default=REFERENCE_ARM)
    p = sub.add_parser("noise", help="seed-to-seed comparison of one arm (seeds[0] vs each other seed)")
    p.add_argument("--arm", default=REFERENCE_ARM)
    for p in sub.choices.values():
        p.add_argument("--model", required=True)
        p.add_argument("--tier", required=True, choices=sorted(load_tiers()))
        p.add_argument("--seeds", nargs="+", type=int, default=[0])
        p.add_argument("--protocol", default="g1")
        p.add_argument("--json", action="store_true", help="print JSON instead of tables")
    a = ap.parse_args(argv)
    model, _ = model_info(a.model)
    split, items = tier_items(a.tier, model)
    if a.cmd == "report":
        rows = {}
        for spec in a.arms:
            arm = parse_arm(spec)
            rows[arm.id] = summarize(load_run(model, split, a.protocol, items, arm.id, a.seeds))
        if a.json:
            print(json.dumps(rows, indent=1))
        else:
            cols = list(next(iter(rows.values())))
            print("| arm | " + " | ".join(cols) + " |\n|---" * (len(cols) + 1) + "|")
            for k, v in rows.items():
                print(f"| {k} | " + " | ".join(f"{x:.4g}" if isinstance(x, float) else str(x) for x in v.values()) + " |")
        return
    if a.cmd == "noise":
        arm = parse_arm(a.arm)
        base = load_run(model, split, a.protocol, items, arm.id, a.seeds[:1])
        res = {f"s{a.seeds[0]}-vs-s{s}": compare(load_run(model, split, a.protocol, items, arm.id, [s]), base)
               for s in a.seeds[1:]}
        print(json.dumps(res, indent=1) if a.json else "\n\n".join(f"{k}\n{format_comparison(v)}" for k, v in res.items()))
        return
    cand, ref = parse_arm(a.candidate), parse_arm(a.reference)
    cmp = compare(load_run(model, split, a.protocol, items, cand.id, a.seeds),
                  load_run(model, split, a.protocol, items, ref.id, a.seeds))
    if a.json:
        print(json.dumps({"comparison": cmp, "attribution": attribute(cmp)}, indent=1))
    else:
        print(f"{cand.id} vs {ref.id} on {model.tag} {a.tier} {a.protocol} (seeds {a.seeds})\n{format_comparison(cmp)}"
              f"\n\n{format_attribution(attribute(cmp), cmp)}")


if __name__ == "__main__":
    main()
