"""Correctness of a rollout, fixed outside the recipe (recipe.reward only weighs it).

Synthetic items that carry expected values (Example.meta["expected"], RULER-style) are scored by
rule (closedbook.train.data.ruler.score: every expected value and none of the distractors in meta["forbidden"]
appears in the answer as a whole token). Other items go to the rubric judge on the <answer> block
(closedbook.judge, judge_input="answer") with the rubric the harness would use (reward.rubric). A response without <answer> is a format failure and incorrect,
as in the harness.

The judge is the "reward_judge" role of $DA_BACKENDS (configs/train_backends.yaml): Doubao-Seed-2.1-Pro
with reasoning off, not the harness's evaluation judge (97.3%
agreement with it on 443 DEV responses, 1.7 s median per verdict, no GPU), so that training does
not optimize against the judge the paper reports.

verl reward function: reward.custom_reward_function.path=pkg://closedbook.train.reward, name=compute_score.
verl runs $DA_REWARD_WORKERS reward processes, each calling compute_score from a thread pool;
together they keep at most the backend's configured concurrency (or $DA_REWARD_CONCURRENCY, if
lower: runs sharing the endpoint split it) of judge requests in flight.

A judge that cannot be reached (network errors, API errors past the backend's own retries) stalls the
rollout's reward: the call is retried with jittered exponential backoff (up to 5 min apart) for as
long as it takes, never scored by default. Every failure is appended to $DA_REWARD_LOG with the time
and the attempt, and a line starting with ALARM once a call has failed for ALARM_AFTER seconds; the
rollout reports its retries as judge_retries (da/judge_retries per step).
"""
import functools
import math
import os
import random
import threading
import time

from closedbook.dev import QA_VERSION
from closedbook.evaluate import load_rubrics, rubric_for
from closedbook.judge import extract_answer, judge
from closedbook.llm import get_backend
from closedbook.rules import get_protocol

from .data.ruler import score as rule_score
from .items import example

JUDGE = "reward_judge"
ALARM_AFTER = 600.0


@functools.cache
def _backend(name):
    backend = get_backend(name)
    workers = int(os.environ.get("DA_REWARD_WORKERS", "1"))
    total = min(backend.concurrency, int(os.environ.get("DA_REWARD_CONCURRENCY", backend.concurrency)))
    return backend, threading.BoundedSemaphore(max(1, math.ceil(total / workers)))


@functools.cache
def _stored_rubrics(source):
    return load_rubrics(source, QA_VERSION)


def rubric(ex):
    """The rubric the harness judges a DEV item with: the item's own, else the stored one of its QA hash."""
    return rubric_for(ex, _stored_rubrics(ex.source))


def scorable(ex):
    return ex.meta.get("expected") is not None or bool(rubric(ex))


def _log(line):
    path = os.environ.get("DA_REWARD_LOG")
    if path:
        with open(path, "a") as f:
            f.write(f"{time.strftime('%F %T')} pid {os.getpid()} {line}\n")


def judged(b, ex, response, rubric_text, max_wait=300.0):
    """(verdict, retries): judge() retried until the judge answers."""
    start, retries, alarmed = time.time(), 0, False
    while True:
        try:
            return judge(b, ex.question, response, rubric_text, judge_input="answer"), retries
        except Exception as e:  # noqa: BLE001 (any failure to reach the judge stalls, never scores)
            retries += 1
            waited = time.time() - start
            _log(f"judge error on {ex.source}/{ex.id}, attempt {retries}, {waited:.0f} s: {e!r}"[:500])
            if waited > ALARM_AFTER and not alarmed:
                alarmed = True
                _log(f"ALARM judge unreachable for {waited:.0f} s ({ex.source}/{ex.id}); the step is stalled")
            time.sleep(random.uniform(0, min(max_wait, 2.0 ** min(retries, 9))))


def score(ex, response, backend=JUDGE):
    answer = extract_answer(response)
    if answer is None:
        return {"correct": 0.0, "format_ok": 0.0, "judge_error": 0.0, "judge_retries": 0.0}
    expected = ex.meta.get("expected")
    if expected is not None:
        ok = rule_score(answer, expected, ex.meta.get("forbidden", ()))
        return {"correct": float(ok), "format_ok": 1.0, "judge_error": 0.0, "judge_retries": 0.0}
    r = rubric(ex)
    if not r:
        raise ValueError(f"{ex.source} {ex.id} has neither expected values nor a rubric")
    b, slots = _backend(backend)
    with slots:
        v, retries = judged(b, ex, response, r)
    return {"correct": float(v["correct"]), "format_ok": 1.0, "judge_error": float(v["judge_error"]),
            "judge_retries": float(retries)}


def compute_score(data_source, solution_str, ground_truth, extra_info=None, judge_backend=JUDGE, **kwargs):
    """Under a thinking protocol the rollout's judged_text (closedbook.train.verl_agent) is scored, not the
    whole response."""
    info = extra_info or {}
    if get_protocol(info["protocol"]).thinking:
        if "judged_text" not in info:
            raise ValueError(f"protocol {info['protocol']} thinks, but the rollout exported no judged_text")
        solution_str = info["judged_text"]
    s = score(example(info["samples"], info["source"], info["id"]), solution_str, judge_backend)
    return {"score": s["correct"], **s}
