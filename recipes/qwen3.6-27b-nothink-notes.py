"""Training recipe of the paper run qwen3.6-27b-nothink-notes: every tunable of SFT and RL, and only those. What a response costs (exact per-step KV
reads: closedbook.train.mask, closedbook.accounting) and whether it is correct (closedbook.train.reward: rubric judge or rule) are
computed outside this file. closedbook.train.rl reads the settings; closedbook.train.advantage calls reward() and
advantages() on every rollout batch.
"""
import numpy as np

# Rollouts, as the harness evaluates them: harness arm specs, one per item, and a closedbook.rules protocol.
ARMS = ("policies/notes_tool_nothink.py#reason=0",)  # closed-book, tool form, thinking off (DEV-A pick)
PROTOCOL = "g1"  # non-thinking, 8,192-token response cap
SEED = 0
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}

# SFT warm start (closedbook.train.sft) on the selected teacher traces (closedbook.train.traces select).
SFT_LR = 1e-6  # the paper's runs (LR probe on DEV-A)
SFT_EPOCHS = 1
SFT_BATCH = 32  # sequences per optimizer step
SFT_WARMUP = 0.05  # fraction of the steps
SFT_WEIGHT_DECAY = 0.0
SFT_TOKENS_PER_GPU = 32768  # 27B: half the 4B setting; raised to the longest sequence if shorter

# GRPO / DAPO.
GROUP = 8  # samples per prompt
PROMPTS_PER_STEP = 16  # 27B on 8 GPUs: 128 rollouts per step for a step within 15 min
MINI_BATCHES = 2  # optimizer steps per rollout batch
LR = 1e-6
CLIP_LOW, CLIP_HIGH = 0.2, 0.28
KL_COEF = 0.0  # > 0 adds a reference model and a KL loss
ENTROPY_COEF = 0.0
LOSS_AGG = "token-mean"

# Reward and advantage.
FORMAT_PENALTY = 0.0  # mu: charged when the response has no <answer> (which scores incorrect anyway)
# Reward correct - min(PENALTY_CAP, PRICE * max(0, attended / a_ref - BUDGET)) (prompt-charged attended,
# a_ref the base student's vanilla_semi on the item): at PRICE 0.1, 0.05 off at 1.0x a_ref. The outcome
# baseline is the group mean (itself included), the cost's the other samples' mean, so LAMBDA = PRICE *
# (GROUP - 1) / GROUP puts both on that reward's scale; that needs NORM_BY_STD off. The cap bounds the
# charged excess at PENALTY_CAP / PRICE (in a_ref units); None leaves it unbounded.
PRICE = 1.0
PENALTY_CAP = 3.0
LAMBDA = PRICE * (GROUP - 1) / GROUP  # weight of the read cost, measured in units of the item's reference cost a_ref
BUDGET = 0.25  # f: charge only the prompt-charged total above f * a_ref (a hinge); None charges every read
COST = "cost_to_go"  # "cost_to_go" (per token) or "sequence" (ablation)
NORM_BY_STD = False  # GRPO: divide the outcome advantage by the group's standard deviation


def reward(correct, format_ok):
    return float(correct) - FORMAT_PENALTY * (1.0 - float(format_ok))


def advantages(rewards, reads, a_ref, groups, offsets=None):
    """Per-token advantages [array of len(reads[i])] of responses i with outcome rewards[i], reads
    reads[i][t] (KV tokens attended at decode step t, the step producing token t), prompt-charged
    total offsets[i] + sum(reads[i]) (closedbook.accounting) and reference cost a_ref[i] in the same units;
    groups[i] names the prompt. Outcome: group-relative (GRPO). Cost: the tokens before step t fix
    what step t reads, so token t is charged the reads of steps t+1 onward (cost-to-go), against
    the mean over the group's other samples of their own cost-to-go at the same step (a baseline
    independent of token t); COST="sequence" charges every token the whole response's cost against
    the other samples' mean. With BUDGET, a response's cost is its total's excess over
    BUDGET * a_ref, and token t's cost-to-go the part of that excess the steps after t read,
    min(cost-to-go, excess); PENALTY_CAP bounds the excess at PENALTY_CAP / PRICE."""
    rewards, groups = np.asarray(rewards, dtype=np.float64), np.asarray(groups)
    out = [None] * len(rewards)
    for g in dict.fromkeys(groups.tolist()):
        idx = np.flatnonzero(groups == g)
        r = rewards[idx]
        outcome = r - r.mean()
        if NORM_BY_STD and len(idx) > 1:
            outcome = outcome / (r.std(ddof=1) + 1e-6)
        if LAMBDA == 0:
            for k, i in enumerate(idx):
                out[i] = np.full(len(reads[i]), outcome[k])
            continue
        if any(not np.isfinite(a_ref[i]) or a_ref[i] <= 0 for i in idx):
            raise ValueError("the read cost needs every item's reference cost a_ref")
        costs = [np.asarray(reads[i], dtype=np.float64) / a_ref[i] for i in idx]
        cap = np.full(len(idx), np.inf)
        if BUDGET is not None:
            if offsets is None:
                raise ValueError("a read budget needs the responses' prompt charges (offsets)")
            cap = np.array([max(0.0, offsets[i] / a_ref[i] + c.sum() - BUDGET) for i, c in zip(idx, costs)])
        if PENALTY_CAP is not None:
            cap = np.minimum(cap, PENALTY_CAP / PRICE)
        if COST == "sequence":
            total = np.minimum([c.sum() for c in costs], cap)
            others = (total.sum() - total) / (len(idx) - 1) if len(idx) > 1 else total
            for k, i in enumerate(idx):
                out[i] = np.full(len(costs[k]), outcome[k] - LAMBDA * (total[k] - others[k]))
            continue
        future = [np.minimum(np.append(np.cumsum(c[::-1])[::-1][1:], 0.0), cap[k]) if len(c) else c
                  for k, c in enumerate(costs)]
        m = np.zeros((len(idx), max(len(f) for f in future)))
        for k, f in enumerate(future):
            m[k, : len(f)] = f
        others = (m.sum(0) - m) / (len(idx) - 1) if len(idx) > 1 else m
        for k, i in enumerate(idx):
            out[i] = outcome[k] - LAMBDA * (future[k] - others[k, : len(future[k])])
    return out
