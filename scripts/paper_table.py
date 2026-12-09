"""Accuracy and decode-time tables of harness runs, as in the paper.

A row is one model and arm on a tier's items under a protocol, seeds averaged per item; sources weigh
equally. Each row is compared with its table's reference row on the same items: the difference in
accuracy (judge on the final <answer>, points), the decode-time ratio (candidate mean / reference mean
of the roofline decode latency, closedbook.metrics) and the end-to-end ratio (prefill + decode), each
with a 95% source-stratified paired bootstrap interval (B = 10,000, seed 0; closedbook.stats.bootstrap_reps:
every comparison resamples the same items). Also reported: the full-response accuracy, the share of
valid responses (an <answer> after the thinking, no guard, at most one tool call, the protocol followed)
and mean decode steps.

    python scripts/paper_table.py [--config configs/paper_tables.yaml] [--tables NAME ...] [--tier test]
        [--seeds 0 1] [--root outputs/harness] [--out outputs/tables/paper]

A row of the config names `model` (a directory under models/ or $DA_MODEL_CACHE; a trained checkpoint
takes its base model's items through da_base.json), `protocol` and `arm`: a policy file with options, or
an arm id <name>@<sha10>[#options] to read outputs that exist already. Writes <out>.md and <out>.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from closedbook.harness import OUT, model_info, tier_items  # noqa: E402
from closedbook.metrics import decode_constants, decode_seconds, load, prefill_constants, prefill_seconds, smean  # noqa: E402
from closedbook.stats import bootstrap_reps  # noqa: E402

B, SEED = 10_000, 0
RELATIVE = ("time", "e2e", "steps")


def measures(run, base):
    """{measure: {source: per-item array}} of a load() result."""
    t = decode_seconds(run, decode_constants(base))
    k = prefill_constants(base)
    return {"acc": {s: r["acc_answer"] for s, r in run.items()}, "acc_full": {s: r["acc_full"] for s, r in run.items()},
            "time": t, "e2e": {s: t[s] + prefill_seconds(r["prompt_tokens"], k) for s, r in run.items()},
            "steps": {s: r["steps"] for s, r in run.items()}}


def compare(x, y):
    """Candidate vs reference per measure: (point, low, high), in points or as a ratio."""
    out = {}
    for k in x:
        d, reps = bootstrap_reps(x[k], y[k], relative=k in RELATIVE, B=B, seed=SEED)
        lo, hi = np.quantile(reps, [0.025, 0.975])
        out[k] = tuple(float(1 + v) for v in (d, lo, hi)) if k in RELATIVE else tuple(float(100 * v) for v in (d, lo, hi))
    return out


def fmt(k, v):
    return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" if k in RELATIVE else f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]"


def table(name, spec, tier, seeds, root):
    rows, data = {}, {}
    for label, row in spec["rows"].items():
        model, _ = model_info(row["model"])
        split, items = tier_items(tier, model)
        run = load(model, items, row["protocol"], row["arm"], seeds, root, split)
        if run is None:
            raise SystemExit(f"{name} / {label}: outputs incomplete under {root} ({row})")
        data[label] = measures(run, model.base)
        rows[label] = {"model": model.tag, "protocol": row["protocol"], "arm": row["arm"],
                       "items": int(sum(len(r["acc_answer"]) for r in run.values())),
                       "acc_answer": smean(run, "acc_answer"), "acc_full": smean(run, "acc_full"),
                       "valid": smean(run, "valid"), "steps": smean(run, "steps"),
                       "judge_errors": float(sum(r["judge_error"].sum() for r in run.values()))}
    ref = spec["reference"]
    for label in rows:
        if label != ref:
            rows[label]["vs_reference"] = compare(data[label], data[ref])
    return {"reference": ref, "rows": rows}


def markdown(results, tier, seeds):
    lines = [f"# Paper tables ({tier}, seeds {list(seeds)})", "",
             "Accuracy: judge on the final `<answer>`; Δ in points vs the reference row. Ratios: candidate mean / "
             "reference mean of the roofline decode time (decode) and of prefill + decode (end-to-end). "
             "Intervals: 95% source-stratified paired bootstrap (B = 10,000).", ""]
    for name, t in results.items():
        lines += [f"## {name}", "", "| row | model · arm (protocol) | acc | Δacc | decode time | end-to-end | steps | acc (full) | valid |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for label, r in t["rows"].items():
            c = r.get("vs_reference")
            lines.append(f"| {label} | {r['model']} · {r['arm']} ({r['protocol']}) | {100 * r['acc_answer']:.1f}% | "
                         f"{fmt('acc', c['acc']) if c else '—'} | {fmt('time', c['time']) if c else '1'} | "
                         f"{fmt('e2e', c['e2e']) if c else '1'} | {r['steps']:.0f} | {100 * r['acc_full']:.1f}% | "
                         f"{100 * r['valid']:.1f}% |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "paper_tables.yaml"))
    ap.add_argument("--tables", nargs="*", help="names in the config (default: all)")
    ap.add_argument("--tier", default="test")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--root", default=str(OUT), help="harness output root")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "tables" / "paper"))
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())["tables"]
    names = a.tables or list(cfg)
    results = {n: table(n, cfg[n], a.tier, a.seeds, a.root) for n in names}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(results, indent=1))
    out.with_suffix(".md").write_text(markdown(results, a.tier, a.seeds) + "\n")
    print(markdown(results, a.tier, a.seeds))


if __name__ == "__main__":
    main()
