"""Command line entry point: `closedbook <stage> ...` (see README)."""
import argparse
import json
from pathlib import Path

from .data import GENERATED_QA, ORIGINAL_QA, RELEASED_QA, SOURCES
from .judge import JUDGE_INPUTS, input_suffix

GROUPS = {"all": list(SOURCES), "original": ORIGINAL_QA, "released": RELEASED_QA, "generated": GENERATED_QA}


def _sources(names):
    out = []
    for n in names:
        out += GROUPS.get(n, [n])
    unknown = [n for n in out if n not in SOURCES]
    if unknown:
        raise SystemExit(f"unknown sources: {unknown}")
    return list(dict.fromkeys(out))


def _length_filter(model_path):
    from transformers import AutoConfig, AutoTokenizer

    from .data import CONTEXT_LIMIT, LengthFilter

    native = AutoConfig.from_pretrained(model_path).get_text_config().max_position_embeddings
    return LengthFilter(AutoTokenizer.from_pretrained(model_path), CONTEXT_LIMIT[native])


def _progress(total, desc):
    from tqdm import tqdm

    return tqdm(total=total, desc=desc, mininterval=30)


def cmd_sample(a):
    from .data import draw, read_samples, write_samples

    lf = _length_filter(a.model)
    tag = a.tag or Path(a.model).name
    for source in _sources(a.sources):
        pool = SOURCES[source].load()
        exclude = {ex.id for t in a.exclude_tags for ex in read_samples(t, source)}
        picked = draw(pool, lf, n=a.n, seed=a.seed, exclude=exclude)
        path = write_samples(tag, source, picked)
        print(f"{source:26s} pool={len(pool):5d} drawn={len(picked):4d} -> {path}", flush=True)


def cmd_synth(a):
    from .llm import get_backend
    from .synthetic import generate, select_documents

    backend = get_backend(a.backend)
    filters = [_length_filter(m) for m in a.filter_models]
    for source in _sources(a.sources):
        docs = select_documents(source, filters, a.max_docs, seed=a.seed)
        res = generate(backend, source, docs, progress=_progress(2 * len(docs), source))
        print(f"{source}: {sum(r['question'] is not None for r in res)}/{len(res)} QA written; "
              f"backend {dict(backend.stats)}", flush=True)


def cmd_rubrics(a):
    from .evaluate import generate_rubrics
    from .llm import get_backend

    backend = get_backend(a.backend)
    for source in _sources(a.sources):
        res = generate_rubrics(backend, source, a.models, limit=a.limit, progress=_progress(0, source))
        print(f"{source}: {sum(bool(r['rubric']) for r in res)}/{len(res)} rubrics written; "
              f"backend {dict(backend.stats)}", flush=True)


def cmd_freeze(a):
    from .artifacts import freeze
    from .evaluate import RUBRIC_PROMPT_SHA
    from .synthetic import PROMPT_SHA

    path = freeze({"synthetic_qa": PROMPT_SHA, "rubric": RUBRIC_PROMPT_SHA})
    print(open(path).read())


def cmd_judge(a):
    from .evaluate import judge_run
    from .llm import get_backend

    res = judge_run(get_backend(a.backend), a.run, a.sample_tag, lambda n: _progress(n, "judge"),
                    judge_input=a.judge_input, reuse_from=a.reuse_from)
    print(f"judged {len(res)} responses", flush=True)


def cmd_report(a):
    import pandas as pd

    from .aggregate import focus_success, headline, load_run, per_source

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
    df = load_run(a.run, a.judge_input)
    ps = per_source(df)
    model = a.model or df["model"].iloc[0]
    h = headline(ps, model)
    h["focus_success_pooled"] = [focus_success(df, arm) for arm in h.index]
    h["focus_success_strict_pooled"] = [focus_success(df, arm, count_tool_calls=True) for arm in h.index]
    print(ps.round(3).to_string(index=False))
    print()
    print(h.round(3).to_string())
    out = Path(a.out or a.run)
    out.mkdir(parents=True, exist_ok=True)
    suffix = input_suffix(a.judge_input)
    ps.to_csv(out / f"per_source{suffix}.csv", index=False)
    h.to_csv(out / f"headline{suffix}.csv")
    json.dump({"per_source": ps.to_dict("records"), "headline": h.reset_index().to_dict("records")},
              open(out / f"report{suffix}.json", "w"), indent=1, default=float)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="closedbook")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("sample", help="length-filter and draw examples per source for one model")
    p.add_argument("--model", required=True)
    p.add_argument("--tag", help="sample-set name (default: model directory name)")
    p.add_argument("--sources", nargs="+", default=["all"])
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exclude-tags", nargs="+", default=[], help="skip examples drawn in these sample sets")
    p.set_defaults(fn=cmd_sample)

    p = sub.add_parser("synth", help="generate synthetic QA for the generated-QA sources")
    p.add_argument("--sources", nargs="+", default=["generated"])
    p.add_argument("--max-docs", type=int, required=True, help="documents per source (two QA each)")
    p.add_argument("--filter-models", nargs="+", required=True, help="documents must fit every model's limit")
    p.add_argument("--backend", default="synthetic_qa")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_synth)

    p = sub.add_parser("rubrics", help="generate rubrics for sampled examples lacking one")
    p.add_argument("--sources", nargs="+", default=["all"])
    p.add_argument("--models", nargs="*", help="sample-set tags to cover (default: all)")
    p.add_argument("--limit", type=int, help="only the first N drawn examples per source")
    p.add_argument("--backend", default="rubric")
    p.set_defaults(fn=cmd_rubrics)

    p = sub.add_parser("freeze", help="write MANIFEST.json for the current QA version (commit the directory)")
    p.set_defaults(fn=cmd_freeze)

    p = sub.add_parser("judge", help="judge a generation run")
    p.add_argument("--run", required=True)
    p.add_argument("--sample-tag")
    p.add_argument("--backend", default="judge")
    p.add_argument("--judge-input", choices=JUDGE_INPUTS, default="answer",
                   help="what the judge sees: the last <answer> block or the full response; each input has "
                        "its own judgments file (judgments.jsonl, judgments_full.jsonl)")
    p.add_argument("--reuse-from", help="a run judged with the same input: identical responses keep its verdicts")
    p.set_defaults(fn=cmd_judge)

    p = sub.add_parser("report", help="aggregate a judged run")
    p.add_argument("--run", required=True)
    p.add_argument("--model", help="roofline model key (default: run's model)")
    p.add_argument("--judge-input", choices=JUDGE_INPUTS, default="answer")
    p.add_argument("--out", help="directory for the CSV and JSON tables (default: the run directory)")
    p.set_defaults(fn=cmd_report)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
