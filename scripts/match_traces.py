"""Matched SFT traces of two arms : from one `closedbook.train.traces select`
output holding both arms' picks, keep the items every arm has a trace of and whose longest trace (prompt + response
tokens) is at most --max-total, then write one file per arm. This is the rule of the paper's
SFT data (Qwen3.6-27B thinking mode: 3,492 items kept at --max-total 32768).

Usage: python scripts/match_traces.py <select output> --arm <arm id>=<out jsonl> --arm ... [--max-total 32768]
"""
import argparse
import json
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces")
    ap.add_argument("--arm", action="append", required=True, help="<arm id>=<output jsonl> (repeat, one per arm)")
    ap.add_argument("--max-total", type=int, default=32768)
    a = ap.parse_args()
    outs = dict(x.rsplit("=", 1) for x in a.arm)  # arm ids hold "=" (options)
    by_item = defaultdict(dict)
    for line in open(a.traces):
        r = json.loads(line)
        if r["arm"] in outs:
            by_item[(r["source"], r["id"])][r["arm"]] = r
    keep = sorted(k for k, arms in by_item.items() if len(arms) == len(outs)
                  and max(r["prompt_tokens"] + r["num_output"] for r in arms.values()) <= a.max_total)
    stats = {"items_any_arm": len(by_item), "items_all_arms": sum(len(v) == len(outs) for v in by_item.values()),
             "kept": len(keep), "max_total": a.max_total}
    for arm, path in outs.items():
        with open(path, "w") as f:
            for k in keep:
                f.write(json.dumps(by_item[k][arm], ensure_ascii=False) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
