"""DEV splits for the research loop; TEST is the reproduction's evaluation draws (frozen, see closedbook.splits).

DEV is disjoint from TEST by item and, where the pool allows, by document, and is split into DEV-A
(the loop) and DEV-B (confirmation), which are document-disjoint from each other. Per source:

- spare pool items (RULER x5, qmsum, longdep_qa, shortdep_cloze, space_digest): the seeded permutation
  of the pool used for TEST, skipping TEST ids, documents of TEST items and the reproduction's prompt-dev
  draw, with at most MAX_PER_DOC questions per document;
- new QA from unused documents, with the generator and prompt of the v1 artifacts (closedbook.synthetic) under
  the DEV QA version: multidoc_qa, singledoc_qa, summarization (unused documents of the same corpora),
  ZS/quality (the ZeroSCROLLS test-split stories, whose labels are hidden), LBv2/code_repo (the
  repositories over the length limit, cut at a blank line to a length drawn from the TEST lengths);
- LBv2/dialogue_history has no unused document, so its new QA is written on the TEST dialogues and every
  item carries test_doc_overlap=True (exclude them from anything that trains on DEV).

New-QA items are free-form questions, including for the three sources whose TEST questions are
multiple choice (quality, code_repo, dialogue_history). Every item passes the 244K length filter under
both loop tokenizers (Qwen3.5/3.6 and Gemma-4); per-tokenizer counts are kept in meta.context_tokens.
"""
import hashlib
import json
import random

from . import artifacts
from .data import (RAW, SAMPLES, SEED, SOURCES, Example, LengthFilter, _jsonl, _lbv2_rows, read_samples,
                   samples_path, synthetic_contexts, write_samples)
from .llm import ROOT

# dev2 supersedes dev1, whose spare draws of LBv1/qmsum and LooGLE/{longdep_qa,shortdep_cloze}
# shared 69 contexts with TEST items: the exclusion by document id missed them (LBv1 qmsum's doc ids
# are per query, not per meeting). Exclusion now also compares context hashes. LBv1/qmsum has only
# 35 distinct meetings, 33 of them in TEST draws, so its DEV items keep sharing meetings with TEST
# (different queries) and are flagged test_doc_overlap, like LBv2/dialogue_history's. The LooGLE
# sources share documents with each other, so context hashes are excluded across all sources; the
# remaining LooGLE documents (32 for longdep_qa, 40 for shortdep_cloze) need more questions per
# document to fill the quota.
OVERLAP_ALLOWED = ("LBv1/qmsum",)
MAX_PER_DOC_OVERRIDE = {"LooGLE/longdep_qa": 4, "LooGLE/shortdep_cloze": 3}
DEV_VERSION = "dev2"
QA_VERSION = "doubao-seed-2.1-pro-dev2"
QUOTA = {"dev-a": 64, "dev-b": 32}  # questions per source
TAGS = {"dev-a": f"{DEV_VERSION}-a", "dev-b": f"{DEV_VERSION}-b"}
MAX_PER_DOC = 2
LIMIT = 244 * 1024
TOKENIZERS = {"qwen": ROOT / "models" / "Qwen3.6-27B", "gemma4": ROOT / "models" / "gemma-4-31B-it"}
TEST_TAGS = ("Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.6-27B", "gemma-4-12B-it", "gemma-4-31B-it", "gemma-4-E4B-it")
REPRO_DEV_TAG = "dev"  # the reproduction's prompt-version dev draw (256 items, used to choose v2)
SPARE = ("RULER/niah_single_1", "RULER/niah_single_2", "RULER/niah_single_3", "RULER/niah_multikey_2",
         "RULER/niah_multikey_3", "LBv1/qmsum", "LooGLE/longdep_qa", "LooGLE/shortdep_cloze", "ZS/space_digest")
GENERATED = ("LBv2/multidoc_qa", "LooGLE/summarization", "LBv2/code_repo", "ZS/quality", "LBv2/singledoc_qa",
             "LBv2/dialogue_history")
MANIFEST = ROOT / "data" / "splits" / f"{DEV_VERSION}.json"


class Lengths:
    """Context token counts under both loop tokenizers."""

    def __init__(self):
        from transformers import AutoTokenizer

        self.filters = {k: LengthFilter(AutoTokenizer.from_pretrained(p), LIMIT) for k, p in TOKENIZERS.items()}

    def tokens(self, context):
        return {k: f.tokens(context) for k, f in self.filters.items()}

    def fits(self, context):
        return all(f(context) for f in self.filters.values())


def doc_of(ex):
    return str(ex.meta.get("doc_id", ex.id))


def context_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def test_exclusions(source, contexts=False):
    """(ids, doc ids) of every TEST draw, plus the ids of the reproduction's prompt-dev draw; with
    contexts, also the sha256 of every TEST context of any source (TEST samples of some sources
    lack doc ids, and some sources share documents)."""
    ids, docs, shas = set(), set(), set()
    for tag in TEST_TAGS:
        for ex in read_samples(tag, source):
            ids.add(ex.id)
            docs.add(doc_of(ex))
        if contexts:
            for other in SOURCES:
                shas |= {context_sha(ex.context) for ex in read_samples(tag, other)}
    if (SAMPLES / REPRO_DEV_TAG / f"{source.replace('/', '__')}.jsonl").exists():
        ids |= {ex.id for ex in read_samples(REPRO_DEV_TAG, source)}
    return (ids, docs, shas) if contexts else (ids, docs)


class _Assigner:
    """Assigns whole documents to DEV-A or DEV-B, keeping both near their quota ratio."""

    def __init__(self, quota):
        self.quota, self.count, self.doc_split = dict(quota), {s: 0 for s in quota}, {}

    def full(self):
        return all(self.count[s] >= self.quota[s] for s in self.quota)

    def split_for(self, doc):
        if doc not in self.doc_split:
            open_ = [s for s in self.quota if self.count[s] < self.quota[s]]
            if not open_:
                return None
            self.doc_split[doc] = min(open_, key=lambda s: self.count[s] / self.quota[s])
        s = self.doc_split[doc]
        return s if self.count[s] < self.quota[s] else None


def draw_spare(source, lengths, quota=QUOTA):
    """{split: [Example]} from the source's spare pool items."""
    ids, docs, shas = test_exclusions(source, contexts=True)
    pool = sorted(SOURCES[source].load(), key=lambda e: e.id)
    random.Random(SEED).shuffle(pool)
    out, per_doc, assign = {s: [] for s in quota}, {}, _Assigner(quota)
    for ex in pool:
        if assign.full():
            break
        doc = doc_of(ex)
        overlap = context_sha(ex.context) in shas
        if (ex.id in ids or doc in docs or (overlap and source not in OVERLAP_ALLOWED)
                or per_doc.get(doc, 0) >= MAX_PER_DOC_OVERRIDE.get(source, MAX_PER_DOC) or not lengths.fits(ex.context)):
            continue
        split = assign.split_for(doc)
        if split is None:
            continue
        ex.meta.update(doc_id=doc, context_tokens=lengths.tokens(ex.context), test_doc_overlap=overlap)
        out[split].append(ex)
        assign.count[split] += 1
        per_doc[doc] = per_doc.get(doc, 0) + 1
    return out


def _cut_at_blank_line(text, max_tokens, lengths):
    """End of the longest prefix that ends at a blank line and has at most max_tokens tokens under
    both tokenizers, or None."""
    tok = lengths.filters["gemma4"].tokenizer
    head = text[: max_tokens * 8]
    offsets = tok(head, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    end = offsets[max_tokens][0] if len(offsets) > max_tokens else len(head)
    while (cut := text.rfind("\n\n", 0, end)) > 0:
        if max(lengths.tokens(text[: cut + 2]).values()) <= max_tokens:
            return cut + 2
        end = cut
    return None


def dev_documents(source, lengths):
    """Candidate documents for new QA, in seeded order: [{"doc_id", "context", "origin", ...}]."""
    _, test_docs = test_exclusions(source)
    rng = random.Random(SEED)
    if source in ("LBv2/multidoc_qa", "LBv2/singledoc_qa", "LooGLE/summarization"):
        docs = [{**d, "origin": f"{source} corpus"} for d in synthetic_contexts(source) if str(d["doc_id"]) not in test_docs]
    elif source == "ZS/quality":
        seen = {}
        for r in _jsonl(RAW / "tau/zero_scrolls/quality/test.jsonl"):
            doc = r["input"][r["document_start_index"]: r["document_end_index"]]
            key = "zsq-" + hashlib.sha1(doc.encode()).hexdigest()[:12]
            seen.setdefault(key, {"doc_id": key, "context": doc, "origin": f"tau/zero_scrolls quality test, item {r['id']}"})
        docs = list(seen.values())
    elif source == "LBv2/code_repo":
        test_lengths = sorted(ex.meta["context_tokens"] for ex in read_samples("gemma-4-31B-it", source))
        docs = []
        for r in sorted(_lbv2_rows("Code Repository Understanding"), key=lambda r: r["_id"]):
            if r["_id"] in test_docs:
                continue
            docs.append({"doc_id": r["_id"], "full": r["context"], "target": rng.choice(test_lengths)})
    elif source == "LBv2/dialogue_history":
        docs = [{"doc_id": ex.id, "context": ex.context, "origin": "LBv2 dialogue (TEST document)", "test_doc_overlap": True}
                for ex in read_samples("Qwen3.6-27B", source)]
    else:
        raise ValueError(f"{source} draws spare pool items")
    docs.sort(key=lambda d: str(d["doc_id"]))
    rng.shuffle(docs)
    out = []
    for d in docs:
        if "full" in d:
            full = d.pop("full")
            chars = _cut_at_blank_line(full, d.pop("target"), lengths)
            if chars is None:
                continue
            d.update(context=full[:chars], chars=chars, origin="LBv2 code repository, truncated")
        if lengths.fits(d["context"]):
            d.setdefault("test_doc_overlap", False)
            d["context_tokens"] = lengths.tokens(d["context"])
            out.append(d)
    return out


def doc_quota(n_docs, quota=QUOTA):
    """Documents per split for a generated source (two questions per document)."""
    want = {s: q // 2 for s, q in quota.items()}
    if n_docs >= sum(want.values()):
        return want
    a = round(n_docs * want["dev-a"] / sum(want.values()))
    return {"dev-a": a, "dev-b": n_docs - a}


def documents_path(source):
    return artifacts.qa_dir(QA_VERSION) / "documents" / f"{source.replace('/', '__')}.jsonl"


def select_documents(source, lengths, margin=4):
    """The documents to write QA for (quota plus a margin for failed generations), recorded in the
    QA version's documents/ file, which pins each context by origin, cut and sha256."""
    docs = dev_documents(source, lengths)
    n = sum(doc_quota(len(docs)).values())
    picked = docs[: n + margin]
    path = documents_path(source)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for d in picked:
            rec = {k: v for k, v in d.items() if k != "context"}
            rec["sha256"] = hashlib.sha256(d["context"].encode()).hexdigest()
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return picked


def draw_generated(source, docs, quota=QUOTA):
    """{split: [Example]} from the generated QA of the selected documents, whole documents per split."""
    qa = {}
    path = artifacts.synthetic_path(source, QA_VERSION)
    for q in (_jsonl(path) if path.exists() else []):
        if q.get("question"):
            qa.setdefault(str(q["doc_id"]), {})[q["question_index"]] = q
    usable = [d for d in docs if qa.get(str(d["doc_id"]))]
    dq = doc_quota(len(usable), quota)
    out, i = {s: [] for s in quota}, 0
    for split in ("dev-a", "dev-b"):
        for d in usable[i: i + dq[split]]:
            for qi, q in sorted(qa[str(d["doc_id"])].items()):
                meta = {"doc_id": str(d["doc_id"]), "origin": d["origin"], "context_tokens": d["context_tokens"],
                        "test_doc_overlap": d["test_doc_overlap"], "evidence": q.get("evidence"),
                        "generator": q.get("generator")}
                if "chars" in d:
                    meta["chars"] = d["chars"]
                out[split].append(Example(source, f"{d['doc_id']}-{qi}", d["context"], q["question"], q["answer"], meta=meta))
        i += dq[split]
    return out


def read_split(split, source):
    return read_samples(TAGS[split], source)


def build(sources, backend_name="synthetic_qa", rubric_backend="rubric", rubrics=True):
    """Draw (and for GENERATED sources, write QA for) DEV items, then their rubrics; resumable."""
    from tqdm import tqdm

    from .evaluate import generate_rubrics
    from .llm import get_backend
    from .synthetic import generate

    lengths = Lengths()
    for source in sources:
        if source in SPARE:
            drawn = draw_spare(source, lengths)
        else:
            docs = select_documents(source, lengths)
            backend = get_backend(backend_name)
            generate(backend, source, docs, progress=tqdm(total=2 * len(docs), desc=f"qa {source}", mininterval=30),
                     version=QA_VERSION)
            drawn = draw_generated(source, docs)
        for split, exs in drawn.items():
            write_samples(TAGS[split], source, exs)
        print(f"{source:24s} " + " ".join(f"{s}={len(e)}" for s, e in drawn.items()), flush=True)
        if rubrics:
            rb = get_backend(rubric_backend)
            exs = [ex for e in drawn.values() for ex in e]
            res = generate_rubrics(rb, source, version=QA_VERSION, examples=exs,
                                   progress=tqdm(total=0, desc=f"rubric {source}", mininterval=30))
            print(f"{source}: {sum(bool(r['rubric']) for r in res)}/{len(res)} rubrics written", flush=True)


def freeze():
    """Freeze the DEV QA version and write the split manifest (item lists and sample-file hashes)."""
    from .evaluate import RUBRIC_PROMPT_SHA, load_rubrics, qa_hash, rubric_for
    from .synthetic import PROMPT_SHA

    artifacts.freeze({"synthetic_qa": PROMPT_SHA, "rubric": RUBRIC_PROMPT_SHA}, QA_VERSION, extra_kinds=("documents",))
    out = {"version": DEV_VERSION, "qa_version": QA_VERSION, "quota": QUOTA, "max_per_doc": MAX_PER_DOC,
           "max_per_doc_override": MAX_PER_DOC_OVERRIDE,
           "length_limit": LIMIT, "tokenizers": {k: p.name for k, p in TOKENIZERS.items()},
           "excluded_draws": list(TEST_TAGS) + [REPRO_DEV_TAG], "splits": {}, "files": {}}
    for split in QUOTA:
        out["splits"][split] = {}
        for source in SOURCES:
            exs = read_split(split, source)
            stored = load_rubrics(source, QA_VERSION)
            missing = [ex.id for ex in exs if not rubric_for(ex, stored)]
            if missing:
                raise RuntimeError(f"{split} {source}: {len(missing)} items without a rubric, e.g. {missing[:3]}")
            out["splits"][split][source] = [
                {"id": ex.id, "doc_id": doc_of(ex), "qa_sha": qa_hash(ex),
                 "context_sha256": hashlib.sha256(ex.context.encode()).hexdigest()[:16],
                 "context_tokens": ex.meta["context_tokens"], "test_doc_overlap": ex.meta["test_doc_overlap"]}
                for ex in exs]
            p = samples_path(TAGS[split], source)
            out["files"][f"{TAGS[split]}/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return MANIFEST


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m closedbook.dev")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="draw DEV items (writing QA where needed) and their rubrics; resumable")
    p.add_argument("--sources", nargs="+", default=["all"], help="source names, or all / spare / generated")
    p.add_argument("--no-rubrics", action="store_true")
    sub.add_parser("freeze", help="freeze the DEV QA version and write data/splits/<version>.json")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        groups = {"all": list(SPARE) + list(GENERATED), "spare": list(SPARE), "generated": list(GENERATED)}
        sources = [s for n in a.sources for s in groups.get(n, [n])]
        build(sources, rubrics=not a.no_rubrics)
    else:
        print(freeze())


if __name__ == "__main__":
    main()
