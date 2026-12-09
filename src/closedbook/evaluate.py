"""Rubric generation for sampled examples and judging of generation runs.

Rubrics are stored once per example in the current QA version (closedbook.artifacts), shared by all
models and arms; examples that ship with a rubric (itsnamgyu qmsum) use it directly. Each
stored rubric carries a hash of the question and reference answer it was written for, and is
only used for an example whose QA still matches.
"""
import hashlib
import json
import sys
from pathlib import Path

from .artifacts import check_writable, prompt_sha, rubric_path
from .data import SAMPLES, Example, read_samples
from .judge import input_suffix, judge, make_rubric
from .llm import append_jsonl
from .prompts import RUBRIC_SYSTEM_PROMPT, RUBRIC_USER_PROMPT

RUBRIC_PROMPT_SHA = prompt_sha(RUBRIC_SYSTEM_PROMPT, RUBRIC_USER_PROMPT)


def qa_hash(ex):
    return hashlib.sha256(f"{ex.question}\x00{ex.answer}".encode()).hexdigest()[:16]


def load_rubrics(source, version=None):
    """id -> (qa hash, rubric) for the stored rubrics that parsed."""
    path = rubric_path(source, version)
    if not path.exists():
        return {}
    return {r["id"]: (r.get("qa_sha"), r["rubric"]) for r in map(json.loads, open(path)) if r.get("rubric")}


def rubric_for(ex, stored):
    qa, rubric = stored.get(ex.id, (None, None))
    return ex.rubric or (rubric if qa == qa_hash(ex) else None)


def sampled_examples(source, model_tags=None, limit=None):
    """Union over the models' sample files, so one rubric serves every model."""
    tags = model_tags or sorted(p.name for p in SAMPLES.iterdir() if p.is_dir())
    seen = {}
    for tag in tags:
        try:
            for ex in read_samples(tag, source)[:limit]:
                seen.setdefault(ex.id, ex)
        except FileNotFoundError:
            continue
    return list(seen.values())


def generate_rubrics(backend, source, model_tags=None, limit=None, progress=None, version=None, examples=None):
    """Rubrics for the drawn examples of the given sample sets (or for `examples`) that lack one."""
    from openai import BadRequestError

    check_writable("rubric", backend.name, RUBRIC_PROMPT_SHA, version)
    have = load_rubrics(source, version)
    pool = examples if examples is not None else sampled_examples(source, model_tags, limit)
    todo = [ex for ex in pool if not rubric_for(ex, have)]
    if progress is not None:
        progress.total = len(todo)

    def work(b, ex: Example):
        record = {"id": ex.id, "qa_sha": qa_hash(ex), "generator": b.name}
        try:
            return {**record, **make_rubric(b, ex.context, ex.question, ex.answer)}
        except BadRequestError as e:
            return {**record, "rubric": None, "error": str(e)[:500]}

    path = rubric_path(source, version)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        return backend.map(work, todo, progress, on_result=append_jsonl(f))


def _key(record):
    return record["source"], record["id"], record["arm"]


def judge_run(backend, run_dir, sample_tag=None, progress_factory=None, judge_input="answer", reuse_from=None):
    """Judge <run_dir>/generations.jsonl into the run's judgments file for judge_input (resumable).

    With reuse_from, a run judged with the same input, a response identical to one there (same
    source, id, arm and text) keeps its verdict: the judge samples, so judging it again would add
    judge noise between runs that share responses, like the vanilla arm across prompt versions.
    """
    run_dir = Path(run_dir)
    judgments = f"judgments{input_suffix(judge_input)}.jsonl"
    gens = [json.loads(line) for line in open(run_dir / "generations.jsonl")]
    out_path = run_dir / judgments
    done = {_key(r) for r in map(json.loads, open(out_path))} if out_path.exists() else set()
    gens = [g for g in gens if _key(g) not in done]
    if reuse_from and gens:
        todo = {_key(g): g["response"] for g in gens}
        theirs = {_key(g): g["response"] for g in map(json.loads, open(Path(reuse_from) / "generations.jsonl"))}
        reused = [{**j, "reused_from": str(reuse_from)} for j in map(json.loads, open(Path(reuse_from) / judgments))
                  if _key(j) in todo and todo[_key(j)] == theirs.get(_key(j))]
        with open(out_path, "a") as f:
            for j in reused:
                append_jsonl(f)(j)
        print(f"reused {len(reused)} verdicts from {reuse_from}", file=sys.stderr)
        gens = [g for g in gens if _key(g) not in {_key(j) for j in reused}]
    if not gens:
        return []
    tag = sample_tag or gens[0]["model"]
    rubric, question = {}, {}
    for source in sorted({g["source"] for g in gens}):
        stored = load_rubrics(source)
        for ex in read_samples(tag, source):
            question[(source, ex.id)] = ex.question
            rubric[(source, ex.id)] = rubric_for(ex, stored)
    missing = sorted({(g["source"], g["id"]) for g in gens if not rubric.get((g["source"], g["id"]))})
    if missing:
        # Left unjudged in every arm, so the arms stay paired; `da report` counts them per source.
        print(f"warning: {len(missing)} examples have no rubric and stay unjudged, e.g. {missing[:3]}; "
              "rerun `da rubrics` and then `da judge` to fill them in", file=sys.stderr)
        gens = [g for g in gens if rubric.get((g["source"], g["id"]))]
        if not gens:
            return []

    def work(b, g):
        key = (g["source"], g["id"])
        v = judge(b, question[key], g["response"], rubric[key], judge_input=judge_input)
        return {"source": g["source"], "id": g["id"], "arm": g["arm"], "judge": b.name, **v}

    progress = progress_factory(len(gens)) if progress_factory else None
    with open(out_path, "a") as f:
        return backend.map(work, gens, progress, on_result=append_jsonl(f))
