"""Per-response measurements of harness runs and the roofline cost model of the paper's tables.

load() reads one arm's generations and both judgments (the judge sees only the final <answer>, or the
whole response) on a tier's items and returns per-source arrays, seeds averaged per item: acc_answer
(the primary accuracy), acc_full, steps (decode steps, forced tool-response tokens included),
attended_decode, prompt_tokens, valid, adherent and the format fields of response_fields().

Decode time is the roofline decode latency of Declarative Attention (Ho et al., Sec. 5.4 and App. C;
closedbook.roofline), per response

    T = D * (2 N / (F MFU) + s_local / (W MBU)) + A * b_kv / (W MBU)

with D decode steps, A the KV token positions read while decoding (attended_decode; the prompt is
prefill and is not in the model), N the nominal active parameters, b_kv the global-attention KV bytes
per token and s_local the fixed per-step read of the efficient layers (sliding-window KV or the Gated
DeltaNet state), on one B200 in bf16 (F = 2.25 PFLOPS, W = 8 TB/s, MFU 0.40, MBU 0.70).
decode_constants() derives b_kv and s_local from a model's config by the formulas of that paper's
Table 4, which give its constants for Qwen3.6-27B and Gemma-4-31B. prefill_seconds() prices the prompt
under the same hardware (compute-bound) for end-to-end ratios.
"""
import bisect
import json
from pathlib import Path

import numpy as np

from .harness import OUT, model_path, parse_arm, read_jsonl
from .roofline import MBU, MFU, PEAK_BW, PEAK_FLOPS, ModelCost

NOMINAL_PARAMS = {"Qwen3.5-4B": 4e9, "Qwen3.5-9B": 9e9, "Qwen3.6-27B": 27e9, "gemma-4-E4B-it": 4e9,
                  "gemma-4-12B-it": 12e9, "gemma-4-31B-it": 31e9}  # E4B: effective parameters
_TB = {}


def token_bytes(model):
    if model.tag not in _TB:
        from transformers import AutoConfig, AutoTokenizer

        from .tokens import token_bytes_table

        tok = AutoTokenizer.from_pretrained(model.path)
        _TB[model.tag] = token_bytes_table(tok, AutoConfig.from_pretrained(model.path).get_text_config().vocab_size)
    return _TB[model.tag]


def answer_token(tb, ids, start):
    """Index of the token holding the start of the last `<answer>` at or after token `start`, or None."""
    if start is None:
        return None
    pos, offs = 0, []
    for t in ids[start:]:
        offs.append(pos)
        pos += len(tb[t])
    at = b"".join(tb[t] for t in ids[start:]).rfind(b"<answer>")
    return None if at < 0 else start + bisect.bisect_right(offs, at) - 1


def response_fields(r, model, info):
    """Per-response measurements (floats). info is the policy's render info (forced start and tool
    responses), {} when unknown; it only enters `forced`."""
    ps, mt = r.get("policy_stats") or {}, r.get("mode_tokens") or {}
    D = r["num_output"]
    th = r.get("think") or {}
    post = th.get("post_start", 0) if "think" in r else 0
    ans = answer_token(token_bytes(model), r["output_ids"], post)
    if "hidden_at" in ps:  # closed-book: the step from which the document is hidden
        h = ps["hidden_at"]
        adherent = h is not None and ans is not None and h <= ans
        after = D - h if h is not None else 0
    else:  # DA (mode switches) or vanilla
        adherent = (ps.get("focus_valid") or 0) > 0
        after = sum(v for k, v in mt.items() if k != "global")
    forced = len(info.get("start_ids") or ())
    if info.get("responses"):
        per_call = np.mean([len(v) for v in info["responses"].values()])
        forced += (ps.get("calls", 0) + ps.get("other_calls", 0)) * per_call
        forced += int(r["output_ids"][-1] == info["terminal_id"])
    return {"adherent": float(adherent), "hidden_any": float(ps.get("hidden_at") is not None),
            "after": float(after), "after_share": after / D, "steps": float(D), "forced": float(forced),
            "think_tokens": float(th.get("think_tokens", 0)), "no_answer": float(ans is None),
            "unclosed": float("think" in r and th.get("post_start") is None),
            "loop": float(r.get("fired") == "loop"), "length": float(r.get("fired") == "length" or r["finish_reason"] == "length"),
            "other_calls": float(ps.get("other_calls", 0) > 0), "multi_calls": float(ps.get("calls", 0) > 1),
            "notes_tokens": float(h - ps["opened_at"]) if ps.get("opened_at") is not None and ps.get("hidden_at") else np.nan,
            "attended_decode": float(r["attended_decode"]), "prompt_tokens": float(r["prompt_tokens"]),
            "valid": float(ans is not None and r.get("fired") is None and r["finish_reason"] != "length"
                           and ps.get("other_calls", 0) == 0 and ps.get("calls", 0) <= 1
                           and (adherent if "hidden_at" in ps else True))}


def arm_dir(spec):
    """(output directory name, render info) of an arm: a policy file with options, or an arm id
    <name>@<sha10>[#options] as is (existing outputs, info unknown)."""
    if "@" in spec:
        return spec, None
    arm = parse_arm(spec)
    return arm.id, arm


def load(model, items, protocol, spec, seeds, root=OUT, split="test"):
    """{source: {field: per-item array}} (seeds averaged), or None if any response or judgment is missing."""
    name, arm = arm_dir(spec)
    info = {}
    if arm is not None and hasattr(pol := arm.load(), "new_controller"):
        from transformers import AutoTokenizer

        info = pol.render(AutoTokenizer.from_pretrained(model.path), "C", "Q").info
    per_seed = []
    for s in seeds:
        d = Path(root) / model.tag / split / protocol / name / f"s{s}"
        if (d / "CHECK_FAILED").exists():
            raise SystemExit(f"{d}: CHECK_FAILED")
        gens = {(r["source"], r["id"]): r for r in read_jsonl(d / "generations.jsonl")}
        ja = {(r["source"], r["id"]): r for r in read_jsonl(d / "judgments_answer.jsonl")}
        jf = {(r["source"], r["id"]): r for r in read_jsonl(d / "judgments_full.jsonl")}
        out = {}
        for src, exs in items.items():
            keys = [(src, ex.id) for ex in exs]
            if any(k not in gens or k not in ja or k not in jf for k in keys):
                return None
            rows = [response_fields(gens[k], model, info) for k in keys]
            f = {k: [x[k] for x in rows] for k in rows[0]}
            f["acc_answer"] = [ja[k]["correct"] for k in keys]
            f["acc_full"] = [jf[k]["correct"] for k in keys]
            f["judge_error"] = [bool(ja[k].get("judge_error") or jf[k].get("judge_error")) for k in keys]
            out[src] = {k: np.asarray(v, float) for k, v in f.items()}
        per_seed.append(out)
    return {s: {k: np.mean([r[s][k] for r in per_seed], axis=0) for k in per_seed[0][s]} for s in per_seed[0]}


def smean(run, k):
    """Equal-weight mean over sources of per-source means (NaN entries skipped)."""
    return float(np.mean([np.nanmean(run[s][k]) if np.isfinite(run[s][k]).any() else np.nan for s in run]))


def _text_config(name):
    t = json.loads((Path(model_path(name)) / "config.json").read_text())
    return t.get("text_config", t)


def decode_constants(name):
    """ModelCost of a base model from its config, by the formulas of DA's Table 4."""
    t = _text_config(name)
    types = t["layer_types"]
    if "linear_attention" in types:  # Qwen: full attention + Gated DeltaNet
        lg, ll = types.count("full_attention"), types.count("linear_attention")
        b_kv = 2 * lg * t["num_key_value_heads"] * t["head_dim"] * 2
        nk, nv, dk, dv = (t["linear_num_key_heads"], t["linear_num_value_heads"], t["linear_key_head_dim"],
                          t["linear_value_head_dim"])
        state = nv * dk * dv * 2 + (t["linear_conv_kernel_dim"] - 1) * (2 * nk * dk + nv * dv) * 2
        s_local = ll * state
    else:  # Gemma: global + sliding-window attention
        lg, ls = types.count("full_attention"), types.count("sliding_attention")
        n_glob = t.get("num_global_key_value_heads") or t["num_key_value_heads"]
        b_kv = 2 * lg * n_glob * t["global_head_dim"] * 2
        s_local = ls * t["sliding_window"] * 2 * t["num_key_value_heads"] * t["head_dim"] * 2
    return ModelCost(NOMINAL_PARAMS[name], b_kv, float(s_local))


def decode_seconds(run, c):
    """{source: per-item roofline decode time (s)} of a load() result under ModelCost c."""
    bw = PEAK_BW * MBU
    per_step = 2 * c.active_params / (PEAK_FLOPS * MFU) + c.local_bytes_per_step / bw
    return {s: r["steps"] * per_step + r["attended_decode"] * c.kv_bytes_per_token / bw for s, r in run.items()}


def prefill_constants(name):
    t = _text_config(name)
    types, hq = t["layer_types"], t["num_attention_heads"]
    k = {"N": NOMINAL_PARAMS[name], "Hq": hq, "Lg": types.count("full_attention"), "Ls": 0, "W": 0, "ds": 0, "gdn": 0.0}
    if "linear_attention" in types:
        k["dg"] = t["head_dim"]
        k["gdn"] = (types.count("linear_attention") * 6 * t["linear_num_value_heads"] * t["linear_key_head_dim"]
                    * t["linear_value_head_dim"])
    else:
        k.update(dg=t["global_head_dim"], Ls=types.count("sliding_attention"), W=t["sliding_window"], ds=t["head_dim"])
    return k


def prefill_seconds(P, k):
    """Per-item compute-bound prefill time (s) of prompt lengths P: linear layers 2 N P, full attention
    L_g 4 H_q d_g P(P+1)/2, sliding window L_s 4 H_q d sum_i min(i+1, W), Gated DeltaNet ~6 H_v d_k d_v P."""
    W = k["W"]
    swa_pairs = np.where(P >= W, W * (W + 1) / 2 + (P - W) * W, P * (P + 1) / 2) if W else 0 * P
    flops = (2 * k["N"] * P + k["Lg"] * 4 * k["Hq"] * k["dg"] * P * (P + 1) / 2
             + k["Ls"] * 4 * k["Hq"] * k["ds"] * swa_pairs + k["gdn"] * P)
    return flops / (PEAK_FLOPS * MFU)
