"""Metrics of judged runs (paper Sec. 4 "Metrics", Tables 2, 3 and Fig. 6).

Accuracy counts format failures as incorrect; accuracy and attended tokens are averaged
within each source and then equally across sources.

Attended tokens have heavy tails: a response that never leaves global mode until the generation
budget runs out attends the whole context at every step. Besides the paper's per-source mean
(`attended_M`, primary), the per-source median, the 1% trimmed mean (int(0.01 n) responses cut
at each end, so none below 100 responses) and the mean over responses that did not hit the
generation budget are reported as a sensitivity analysis, each computed per arm.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .data import SOURCES
from .judge import extract_answer, input_suffix
from .roofline import MODELS, wall_time

MISSING_ANSWER_KINDS = ("tool_call", "mode_block", "length", "other")
ATTENDED_STATS = ("attended_M", "attended_median_M", "attended_trim1_M", "attended_uncut_M")
_MODE_CLOSE = re.compile(r"</(?:global|focus|local)>")
# Qwen writes tool calls as text (<tool_call>...); Gemma's tool-call tokens are special and are
# skipped in the decoded response, leaving call:get_magic_chunk{...}.
_TOOL_CALL = re.compile(r"<tool_call>|call:get_magic_chunk\b")


def tool_calls(response):
    return len(_TOOL_CALL.findall(response))


def missing_answer(response, finish_reason):
    """Why a response has no final <answer>, or None if it has one: "length" (generation budget
    exhausted), "tool_call" (a tool call after the last mode block), "mode_block" (the turn ends
    right after a closing mode tag) or "other"."""
    if extract_answer(response) is not None:
        return None
    if finish_reason == "length":
        return "length"
    tail = response[max((m.end() for m in _MODE_CLOSE.finditer(response)), default=0):]
    if _TOOL_CALL.search(tail):
        return "tool_call"
    return "other" if tail.strip() else "mode_block"


def load_run(run_dir, judge_input="answer"):
    run_dir = Path(run_dir)
    gens = pd.DataFrame([json.loads(line) for line in open(run_dir / "generations.jsonl")])
    gens["missing_answer"] = [missing_answer(r, f) for r, f in zip(gens["response"], gens["finish_reason"])]
    gens["tool_calls"] = gens["response"].map(tool_calls).where(gens["arm"] != "vanilla")
    jpath = run_dir / f"judgments{input_suffix(judge_input)}.jsonl"
    if jpath.exists():
        cols = ["correct", "format_failure", "judge_error"]
        j = pd.DataFrame([json.loads(line) for line in open(jpath)])
        gens = gens.merge(j[["source", "id", "arm", *cols]], on=["source", "id", "arm"], how="left")
        gens[cols] = gens[cols].astype(float)
    return gens


def trimmed_mean(values, proportion):
    """Mean after dropping int(proportion * n) values at each end (as scipy.stats.trim_mean)."""
    x = np.sort(np.asarray(values, dtype=float))
    k = int(proportion * len(x))
    return float(x[k : len(x) - k].mean())


def per_source(df):
    g = df.groupby(["arm", "source"])
    uncut = df[df["finish_reason"] != "length"].groupby(["arm", "source"])
    out = pd.DataFrame({
        "n": g.size(),
        "accuracy": g["correct"].mean() * 100 if "correct" in df else float("nan"),
        "attended_M": g["attended"].mean() / 1e6,
        "attended_median_M": g["attended"].median() / 1e6,
        "attended_trim1_M": g["attended"].apply(lambda s: trimmed_mean(s, 0.01)) / 1e6,
        "attended_uncut_M": uncut["attended"].mean() / 1e6,
        "decode_steps": g["num_output"].mean(),
        "prompt_tokens": g["prompt_tokens"].mean(),
        "hit_max_tokens": g["finish_reason"].apply(lambda s: (s == "length").mean() * 100),
        "missing_answer": g["missing_answer"].apply(lambda s: s.notna().mean() * 100),
        **{f"missing_{k}": g["missing_answer"].apply(lambda s, k=k: (s == k).mean() * 100) for k in MISSING_ANSWER_KINDS},
    })
    if "format_failure" in df:
        out["format_failure"] = g["format_failure"].mean() * 100
        out["judge_error"] = g["judge_error"].mean() * 100
        out["unjudged"] = g["correct"].apply(lambda s: int(s.isna().sum()))
    if "focus_attempts" in df:
        out["focus_attempts"] = g["focus_attempts"].mean()
        out["focus_success"] = g["focus_valid"].sum() / g["focus_attempts"].sum() * 100
        out["focus_success_strict"] = g["focus_valid"].sum() / (g["focus_attempts"].sum() + g["tool_calls"].sum()) * 100
    return out.reset_index()


def headline(ps, model=None):
    """Equal-weight average over sources per arm, category averages, reduction vs vanilla."""
    rows = []
    for arm, g in ps.groupby("arm"):
        row = {"arm": arm, "sources": len(g), "accuracy": g["accuracy"].mean(),
               **{c: g[c].mean() for c in ATTENDED_STATS if c in g},
               "decode_steps": g["decode_steps"].mean(), "missing_answer": g["missing_answer"].mean()}
        for cat in ("single-span", "multi-span"):
            gc = g[g["source"].map(lambda s: SOURCES[s].category) == cat]
            row[f"accuracy_{cat}"] = gc["accuracy"].mean() if len(gc) else float("nan")
        if model in MODELS:
            t = wall_time(model, row["decode_steps"], row["attended_M"] * 1e6)
            row.update({f"roofline_{k}_ms": v * 1e3 for k, v in t.items()})
        if "focus_attempts" in g and g["focus_attempts"].notna().any():
            row["focus_attempts"] = g["focus_attempts"].mean()
        rows.append(row)
    h = pd.DataFrame(rows).set_index("arm")
    for base in ("vanilla", "danm"):
        if base in h.index:
            for c in ATTENDED_STATS:
                if c in h:
                    h[c.removesuffix("_M") + f"_vs_{base}_%"] = (h[c] / h.loc[base, c] - 1) * 100
    return h


def focus_success(df, arm="da", count_tool_calls=False):
    """Valid focus calls over all focus calls, pooled over the arm's responses (Fig. 6). With
    count_tool_calls, each tool call in a response also counts as a failed focus call."""
    d = df[df["arm"] == arm]
    attempts = d["focus_attempts"].sum() if "focus_attempts" in d else 0
    if count_tool_calls:
        attempts += d["tool_calls"].sum()
    return float(d["focus_valid"].sum() / attempts * 100) if attempts else float("nan")
