"""The 15 context sources of paper Table 1, the length filter and the fixed-seed draw (App. D.1).

Every loader returns `Example`s with the raw context and a question in the form it takes in
the prompt's {question} slot. Original-QA sources carry a reference answer (their rubric is
generated later); the itsnamgyu qmsum QA ships with rubrics; the other synthetic sources are
read from the current QA version (closedbook.artifacts), written by closedbook.synthetic.
"""
import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .artifacts import synthetic_path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
SAMPLES = ROOT / "data" / "samples"

# 256K native input - 8K generation - 4K DA template; 128K models: 116K (App. D.1).
CONTEXT_LIMIT = {262144: 244 * 1024, 131072: 116 * 1024}
SAMPLES_PER_SOURCE = 128
SEED = 0


@dataclass
class Example:
    source: str
    id: str
    context: str
    question: str
    answer: str | None = None
    rubric: str | None = None
    meta: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Source:
    name: str
    category: str  # "single-span" or "multi-span" (Table 1 grouping)
    qa: str  # "original" or "synthetic"
    load: Callable[[], list]

    @property
    def slug(self):
        return self.name.replace("/", "__")


def _jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def _ruler(task):
    import pandas as pd

    name = f"RULER/{task}"
    out = []
    for n in (4096, 8192, 16384):
        df = pd.read_parquet(RAW / f"simonjegou/ruler/{n}/test-00000-of-00001.parquet")
        for i, r in df[df.task == task].iterrows():
            out.append(Example(name, f"{n}-{i}", r.context, r.question.strip(), ", ".join(r.answer), meta={"ruler_length": n}))
    return out


def _qmsum():
    """itsnamgyu/longbench_synthetic_v2 QA (Gemini-3-Flash, generated per transcript half)
    on the full LongBench v1 transcript, which matches Table 1's 13.7K mean length."""
    import pandas as pd

    transcripts = _jsonl(RAW / "zai-org/LongBench/data/qmsum.jsonl")
    df = pd.read_parquet(RAW / "itsnamgyu/longbench_synthetic_v2/qmsum/test-00000-of-00001.parquet")
    return [
        Example("LBv1/qmsum", f"{r.source_index}-{r.context_index}", transcripts[r.source_index]["context"], r.question,
                rubric=r.rubric, meta={"doc_id": int(r.source_index)})
        for r in df.itertuples()
    ]


def _lbv2_rows(domain):
    rows = json.load(open(RAW / "zai-org/LongBench-v2/data.json"))
    return [r for r in rows if r["domain"] == domain]


def _lbv2_mc(name, domain):
    out = []
    for r in _lbv2_rows(domain):
        choices = {k: r[f"choice_{k}"] for k in "ABCD"}
        question = r["question"].strip() + "\n\n" + "\n".join(f"({k}) {v}" for k, v in choices.items())
        answer = f"({r['answer']}) {choices[r['answer']]}"
        out.append(Example(name, r["_id"], r["context"], question, answer, meta={"sub_domain": r["sub_domain"]}))
    return out


def _loogle(task):
    return _jsonl(RAW / f"bigai-nlco/LooGLE/data/{task}.jsonl")


def _longdep_qa():
    return [
        Example("LooGLE/longdep_qa", r["id"], r["context"], r["question"].strip(), r["answer"].strip(),
                meta={"doc_id": r["doc_id"], "evidence": r["evidence"]})
        for r in _loogle("longdep_qa")
    ]


def _shortdep_cloze():
    out = []
    for r in _loogle("shortdep_cloze"):
        masks = sorted({int(m) for m in re.findall(r"<mask-(\d+)>", r["question"])})
        if masks != list(range(len(r["answer"]))):
            continue  # 72 of 2880 rows name fewer masks than answers
        answer = "; ".join(f"<mask-{i}>: {a}" for i, a in enumerate(r["answer"]))
        out.append(Example("LooGLE/shortdep_cloze", r["id"], r["context"], r["question"].strip(), answer,
                           meta={"doc_id": r["doc_id"]}))
    return out


def _zero_scrolls(task, split):
    out = []
    for r in _jsonl(RAW / f"tau/zero_scrolls/{task}/{split}.jsonl"):
        text = r["input"]
        doc = text[r["document_start_index"] : r["document_end_index"]]
        if task == "quality":
            query = text[r["query_start_index"] : r["query_end_index"]]
            question = query.removeprefix("Question and Possible Answers:\n").strip()
            options = dict(re.findall(r"\(([A-D])\) (.*)", question))
            answer = f"({r['output']}) {options[r['output']]}"
        else:  # space_digest: the task statement lives in the header, the query is empty
            question = text[: r["document_start_index"]].removesuffix("\n\nReviews:\n").strip()
            answer = r["output"].strip()
        out.append(Example(f"ZS/{task}", r["id"], doc, question, answer))
    return out


def _synthetic(name):
    """Generated QA joined with the source's full contexts (see closedbook.synthetic)."""
    path = synthetic_path(name)
    if not path.exists():
        return []
    contexts = {c["doc_id"]: c["context"] for c in synthetic_contexts(name)}
    return [
        Example(name, f"{q['doc_id']}-{q['question_index']}", contexts[q["doc_id"]], q["question"], q["answer"],
                q.get("rubric"), meta={"doc_id": q["doc_id"], "evidence": q.get("evidence"), "generator": q.get("generator")})
        for q in _jsonl(path)
        if q.get("question")
    ]


def synthetic_contexts(name):
    """The documents synthetic QA is generated from: [{"doc_id", "context"}]."""
    if name == "LooGLE/summarization":
        return [{"doc_id": r["doc_id"], "context": r["context"]} for r in _loogle("summarization")]
    domain = {"LBv2/singledoc_qa": "Single-Document QA", "LBv2/multidoc_qa": "Multi-Document QA"}[name]
    seen, out = set(), []
    for r in _lbv2_rows(domain):
        if r["context"] not in seen:
            seen.add(r["context"])
            out.append({"doc_id": r["_id"], "context": r["context"]})
    return out


SOURCES = {
    s.name: s
    for s in [
        Source("RULER/niah_single_1", "single-span", "original", lambda: _ruler("niah_single_1")),
        Source("RULER/niah_single_2", "single-span", "original", lambda: _ruler("niah_single_2")),
        Source("RULER/niah_single_3", "single-span", "original", lambda: _ruler("niah_single_3")),
        Source("RULER/niah_multikey_2", "single-span", "original", lambda: _ruler("niah_multikey_2")),
        Source("RULER/niah_multikey_3", "single-span", "original", lambda: _ruler("niah_multikey_3")),
        Source("LBv1/qmsum", "single-span", "synthetic", _qmsum),
        Source("LBv2/multidoc_qa", "single-span", "synthetic", lambda: _synthetic("LBv2/multidoc_qa")),
        Source("LooGLE/summarization", "single-span", "synthetic", lambda: _synthetic("LooGLE/summarization")),
        Source("LBv2/code_repo", "single-span", "original", lambda: _lbv2_mc("LBv2/code_repo", "Code Repository Understanding")),
        Source("ZS/quality", "single-span", "original", lambda: _zero_scrolls("quality", "validation")),
        Source("LBv2/singledoc_qa", "multi-span", "synthetic", lambda: _synthetic("LBv2/singledoc_qa")),
        Source("LBv2/dialogue_history", "multi-span", "original",
               lambda: _lbv2_mc("LBv2/dialogue_history", "Long-dialogue History Understanding")),
        Source("LooGLE/longdep_qa", "multi-span", "original", _longdep_qa),
        Source("LooGLE/shortdep_cloze", "multi-span", "original", _shortdep_cloze),
        Source("ZS/space_digest", "multi-span", "original", lambda: _zero_scrolls("space_digest", "test")),
    ]
}
ORIGINAL_QA = [n for n, s in SOURCES.items() if s.qa == "original"]
GENERATED_QA = ["LBv2/multidoc_qa", "LooGLE/summarization", "LBv2/singledoc_qa"]
RELEASED_QA = [n for n in SOURCES if n not in GENERATED_QA]  # original QA + the authors' qmsum QA


class LengthFilter:
    """Context token counts under one tokenizer, memoised per distinct context."""

    def __init__(self, tokenizer, limit):
        self.tokenizer, self.limit, self._n = tokenizer, limit, {}

    def tokens(self, context):
        key = hashlib.sha1(context.encode()).hexdigest()
        if key not in self._n:
            self._n[key] = len(self.tokenizer(context, add_special_tokens=False)["input_ids"])
        return self._n[key]

    def __call__(self, context):
        return self.tokens(context) <= self.limit


def draw(examples, length_filter, n=SAMPLES_PER_SOURCE, seed=SEED, exclude=frozenset()):
    """The first n examples passing the filter in a seeded permutation of the id-sorted pool,
    so models whose filters agree get identical draws. Ids in exclude are skipped, which draws
    a disjoint set (e.g. a dev set next to the evaluation draw) from the same permutation."""
    pool = sorted(examples, key=lambda e: e.id)
    random.Random(seed).shuffle(pool)
    picked = []
    for ex in pool:
        if len(picked) == n:
            break
        if ex.id not in exclude and length_filter(ex.context):
            ex.meta["context_tokens"] = length_filter.tokens(ex.context)
            picked.append(ex)
    return picked


def samples_path(model_tag, source):
    return SAMPLES / model_tag / f"{source.replace('/', '__')}.jsonl"


def write_samples(model_tag, source, examples):
    path = samples_path(model_tag, source)
    if path.parent.is_symlink():
        raise RuntimeError(f"{path.parent} links to draws owned elsewhere (TEST); refusing to write")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
    return path


def read_samples(model_tag, source):
    return [Example(**d) for d in _jsonl(samples_path(model_tag, source))]
