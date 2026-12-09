# Gemma nothink/notes; mechanics from outputs/rl/_recipes/grpo-27b-notes-nothink.py.
"""Training recipe of the paper run gemma-4-31b-nothink-notes: every tunable of SFT and RL, and only those. What a response costs (exact per-step KV
reads: closedbook.train.mask, closedbook.accounting) and whether it is correct (closedbook.train.reward: rubric judge or rule) are
computed outside this file. closedbook.train.rl reads the settings; closedbook.train.advantage calls reward() and
advantages() on every rollout batch.
"""
import numpy as np
ARMS = ('policies/notes_tool_nothink.py#reason=0',)
PROTOCOL = 'g1'
SEED = 0
SAMPLING = {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1}
SFT_LR = 1e-06
SFT_EPOCHS = 1
SFT_BATCH = 32
SFT_WARMUP = 0.05
SFT_WEIGHT_DECAY = 0.0
SFT_TOKENS_PER_GPU = 32768
GROUP = 8
PROMPTS_PER_STEP = 16
MINI_BATCHES = 2
LR = 1e-06
CLIP_LOW, CLIP_HIGH = (0.2, 0.28)
KL_COEF = 0.0
ENTROPY_COEF = 0.0
LOSS_AGG = 'token-mean'
FORMAT_PENALTY = 0.0
PRICE = 1.0
PENALTY_CAP = 3.0
LAMBDA = PRICE * (GROUP - 1) / GROUP
BUDGET = 0.25
COST = 'cost_to_go'
NORM_BY_STD = False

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
    rewards, groups = (np.asarray(rewards, dtype=np.float64), np.asarray(groups))
    out = [None] * len(rewards)
    for g in dict.fromkeys(groups.tolist()):
        idx = np.flatnonzero(groups == g)
        r = rewards[idx]
        outcome = r - r.mean()
        if NORM_BY_STD and len(idx) > 1:
            outcome = outcome / (r.std(ddof=1) + 1e-06)
        if LAMBDA == 0:
            for k, i in enumerate(idx):
                out[i] = np.full(len(reads[i]), outcome[k])
            continue
        if any((not np.isfinite(a_ref[i]) or a_ref[i] <= 0 for i in idx)):
            raise ValueError("the read cost needs every item's reference cost a_ref")
        costs = [np.asarray(reads[i], dtype=np.float64) / a_ref[i] for i in idx]
        cap = np.full(len(idx), np.inf)
        if BUDGET is not None:
            if offsets is None:
                raise ValueError("a read budget needs the responses' prompt charges (offsets)")
            cap = np.array([max(0.0, offsets[i] / a_ref[i] + c.sum() - BUDGET) for i, c in zip(idx, costs)])
        if PENALTY_CAP is not None:
            cap = np.minimum(cap, PENALTY_CAP / PRICE)
        if COST == 'sequence':
            total = np.minimum([c.sum() for c in costs], cap)
            others = (total.sum() - total) / (len(idx) - 1) if len(idx) > 1 else total
            for k, i in enumerate(idx):
                out[i] = np.full(len(costs[k]), outcome[k] - LAMBDA * (total[k] - others[k]))
            continue
        future = [np.minimum(np.append(np.cumsum(c[::-1])[::-1][1:], 0.0), cap[k]) if len(c) else c for k, c in enumerate(costs)]
        m = np.zeros((len(idx), max((len(f) for f in future))))
        for k, f in enumerate(future):
            m[k, :len(f)] = f
        others = (m.sum(0) - m) / (len(idx) - 1) if len(idx) > 1 else m
        for k, i in enumerate(idx):
            out[i] = outcome[k] - LAMBDA * (future[k] - others[k, :len(future[k])])
    return out
