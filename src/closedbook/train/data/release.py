"""Sample files, split manifest, frozen QA version and READY markers of train1.

The first batch (READY_BATCH1) holds every item complete at that time; its per-item hashes are
kept under WORK/batch1, and the final sample files must contain each of those items unchanged.
"""
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone

from closedbook import artifacts
from closedbook.data import Example
from closedbook.evaluate import RUBRIC_PROMPT_SHA, load_rubrics, qa_hash, rubric_for
from closedbook.synthetic import PROMPT_SHA, halves

from . import ruler
from .common import (BACKEND, HELDOUT_FRACTION, QA_VERSION, SAMPLES_DIR, SEED, SPLIT_MANIFEST, VERSION, WORK,
                     file_sha256, read_jsonl, sha256, slug, write_json, write_jsonl)
from .corpora import CORPORA, PG19_GCS, file_hashes
from .dedup import INDEX_STATS
from .documents import DEDUP_STATS, QA_SOURCES, load_contexts, load_documents, load_needed, materialize
from .qa import CALLS, qa_records

SOURCES = QA_SOURCES + ruler.SOURCES
READY_BATCH1 = SAMPLES_DIR / "READY_BATCH1"
READY_FINAL = SAMPLES_DIR / "READY_FINAL"
BATCH1 = WORK / "batch1.json"
RULER_TEMPLATES_SHA = sha256(json.dumps([ruler.KINDS, ruler.NEEDLE, ruler.MULTI_NEEDLE, ruler.VT_NEEDLE, ruler.QUESTION]))


def _evidence_found(evidence, excerpt):
    """Share of the evidence strings found verbatim (whitespace- and case-normalized) in the half."""
    ev = [" ".join(e.split()).lower() for e in evidence if isinstance(e, str) and e.strip()]
    text = " ".join(excerpt.split()).lower()
    return round(sum(e in text for e in ev) / len(ev), 3) if ev else None


def qa_samples(source):
    docs = {r["doc_id"]: r for r in load_documents(source)}
    rank = {d: i for i, d in enumerate(docs)}
    contexts, stored = load_contexts(source), load_rubrics(source, QA_VERSION)
    out = []
    for q in qa_records(source):
        if not q.get("question"):
            continue
        d = docs[q["doc_id"]]
        ex = Example(source=source, id=f"{q['doc_id']}-{q['question_index']}", context=contexts[q["doc_id"]],
                     question=q["question"], answer=q["answer"])
        ex.rubric = rubric_for(ex, stored)
        if not ex.rubric:
            continue
        ex.meta = {"doc_id": d["doc_id"], "question_index": q["question_index"], "split": d["split"],
                   "category": q["category"], "context_tokens": d["context_tokens"], "bin": d["bin"],
                   "corpus": d["corpus"], "origin": d["origin"], "qa_sha": qa_hash(ex), "evidence": q["evidence"],
                   "evidence_found": _evidence_found(q["evidence"], halves(ex.context)[q["question_index"]]),
                   "generator": q["generator"], "model": q.get("model"), "qa_version": QA_VERSION}
        out.append(ex)
    return sorted(out, key=lambda e: (rank[e.meta["doc_id"]], e.meta["question_index"]))


def ruler_samples(source):
    contexts = load_contexts(source)
    return [Example(source=source, id=r["doc_id"], context=contexts[r["doc_id"]], question=r["question"],
                    answer=r["answer"], rubric=r["rubric"],
                    meta={"doc_id": r["doc_id"], "split": r["split"], "category": "ruler", "task": r["task"],
                          "context_tokens": r["context_tokens"], "bin": r["bin"], "expected": r["expected"],
                          "forbidden": r["forbidden"], "scorer": "closedbook.train.data.ruler.score", "ruler": r["ruler"],
                          "origin": r["origin"]})
            for r in load_documents(source)]


def samples(source):
    return ruler_samples(source) if source in ruler.SOURCES else qa_samples(source)


def _line(ex):
    return json.dumps(ex.to_dict(), ensure_ascii=False)


def write_samples(batch1=False):
    """Write every source's complete items; with batch1, also READY_BATCH1 and the batch snapshot."""
    if batch1 and READY_BATCH1.exists():
        raise RuntimeError(f"{READY_BATCH1} exists; the first batch is written once")
    files, snapshot = {}, {}
    for s in SOURCES:
        exs = samples(s)
        path = SAMPLES_DIR / f"{slug(s)}.jsonl"
        write_jsonl(path, [e.to_dict() for e in exs])
        files[path.name] = {"source": s, "items": len(exs), "splits": dict(Counter(e.meta["split"] for e in exs)),
                            "sha256": file_sha256(path)}
        snapshot[path.name] = {e.id: sha256(_line(e)) for e in exs}
    if batch1:
        write_json(BATCH1, snapshot)
        write_json(READY_BATCH1, {"version": VERSION, "batch": 1, "written_at": _now(), "files": files,
                                  "items": sum(f["items"] for f in files.values()),
                                  "qa_items": sum(f["items"] for f in files.values() if f["source"] in QA_SOURCES)})
    return files


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def check_batch1():
    """Items of the first batch missing from, or changed in, the current sample files."""
    if not BATCH1.exists():
        return {}
    bad = {}
    for name, ids in json.loads(BATCH1.read_text()).items():
        now = {r["id"]: sha256(json.dumps(r, ensure_ascii=False)) for r in read_jsonl(SAMPLES_DIR / name)}
        diff = [i for i, h in ids.items() if now.get(i) != h]
        if diff:
            bad[name] = diff
    return bad


def _calls():
    total = Counter()
    for f in sorted(CALLS.glob("*.json")):
        r = json.loads(f.read_text())
        total.update({f"{r['stage']}.{k}": v for k, v in r["stats"].items()})
    return dict(total)


def _corpus_pin(c):
    pin = {"repo": c.repo, "revision": c.revision, "license": c.license, "files": file_hashes(c)}
    if c.name == "pg19":
        pin["books"] = {"source": PG19_GCS, "count": len(read_jsonl(c.path("books.jsonl"))),
                        "books_jsonl_sha256": file_sha256(c.path("books.jsonl")),
                        "metadata_csv_sha256": file_sha256(c.path("metadata.csv"))}
    return pin


def split_manifest(files):
    splits, models = {}, Counter()
    for s in SOURCES:
        for r in read_jsonl(SAMPLES_DIR / f"{slug(s)}.jsonl"):
            ex = Example(**r)
            m = ex.meta
            if m.get("model"):
                models[m["model"]] += 1
            splits.setdefault(m["split"], {}).setdefault(s, []).append(
                {"id": ex.id, "doc_id": m["doc_id"], "qa_sha": qa_hash(ex),
                 "context_sha256": hashlib.sha256(ex.context.encode()).hexdigest()[:16],
                 "context_tokens": m["context_tokens"], "category": m["category"]})
    return {
        "version": VERSION, "qa_version": QA_VERSION, "created_at": _now(), "seed": SEED,
        "heldout_fraction": HELDOUT_FRACTION,
        "counts": {sp: {s: len(v) for s, v in per.items()} for sp, per in splits.items()},
        "generators": {"qa_and_rubrics": {"backend": BACKEND, "reported_models": dict(models),
                                          "qa_prompt_sha256": PROMPT_SHA, "rubric_prompt_sha256": RUBRIC_PROMPT_SHA},
                       "ruler": {"module": "closedbook.train.data.ruler", "templates_sha256": RULER_TEMPLATES_SHA}},
        "corpora": {n: _corpus_pin(c) for n, c in CORPORA.items()},
        "dedup": {"index": {k: v for k, v in json.loads(INDEX_STATS.read_text()).items() if k != "created_at"},
                  **json.loads(DEDUP_STATS.read_text())},
        "doubao_calls": _calls(),
        "samples": files,
        "splits": splits,
    }


def freeze():
    """Final sample files, MANIFEST.json of the QA version, the split manifest and READY_FINAL;
    refuses while QA or rubric generation is unfinished."""
    from .qa import qa_complete, status

    total = status()["total"]
    if not qa_complete() or total["rubric_records"] < total["qa_valid"]:
        raise RuntimeError(f"QA or rubrics unfinished: {total}")
    files = write_samples()
    bad = check_batch1()
    if bad:
        raise RuntimeError(f"first-batch items changed or missing: { {k: v[:5] for k, v in bad.items()} }")
    manifest = artifacts.freeze({"synthetic_qa": PROMPT_SHA, "rubric": RUBRIC_PROMPT_SHA}, QA_VERSION,
                                extra_kinds=("documents",))
    write_json(SPLIT_MANIFEST, split_manifest(files))
    write_json(READY_FINAL, {"version": VERSION, "written_at": _now(), "files": files,
                             "items": sum(f["items"] for f in files.values()), "qa_manifest": str(manifest),
                             "split_manifest": str(SPLIT_MANIFEST)})
    return READY_FINAL


def _quantiles(xs):
    xs = sorted(xs)
    return {q: xs[min(len(xs) - 1, int(q / 100 * len(xs)))] for q in (0, 10, 50, 90, 100)} if xs else {}


def report():
    """Counts, token-length distribution, QA and rubric failure rates and Doubao calls of the
    current sample files and artifacts."""
    from .qa import rubric_records

    out = {"sources": {}, "tokens": {}, "qa": {}, "doubao_calls": _calls()}
    toks = {"qwen": [], "gemma4": []}
    hist = Counter()
    for s in SOURCES:
        rows = read_jsonl(SAMPLES_DIR / f"{slug(s)}.jsonl")
        per = out["sources"][s] = {"items": dict(Counter(r["meta"]["split"] for r in rows)),
                                   "documents": {sp: len({r["meta"]["doc_id"] for r in rows if r["meta"]["split"] == sp})
                                                 for sp in ("train", "heldout")},
                                   "categories": dict(Counter(r["meta"]["category"] for r in rows)),
                                   "bins": dict(sorted(Counter(r["meta"]["bin"] for r in rows).items()))}
        for r in rows:
            for k in toks:
                toks[k].append(r["meta"]["context_tokens"][k])
            hist[min(15, max(r["meta"]["context_tokens"].values()) // 2048) * 2] += 1
        if s in QA_SOURCES:
            qa, rub = qa_records(s), rubric_records(s)
            ev = [r["meta"]["evidence_found"] for r in rows if r["meta"]["evidence_found"] is not None]
            text = [r["question"] + r["answer"] for r in rows]
            out["qa"][s] = {"qa_items": len(qa), "qa_parse_failed": sum(not q.get("question") and not q.get("error") for q in qa),
                            "qa_api_errors": sum(bool(q.get("error")) for q in qa),
                            "rubric_records": len(rub), "rubric_failed": sum(not r.get("rubric") for r in rub),
                            "evidence_all_found": round(sum(e == 1 for e in ev) / max(1, len(ev)), 3),
                            "evidence_none_found": round(sum(e == 0 for e in ev) / max(1, len(ev)), 3),
                            "non_english": sum(sum(ord(ch) > 127 for ch in t) > 0.1 * len(t) for t in text)}
            per["documents_with_both_questions"] = sum(n == 2 for n in Counter(r["meta"]["doc_id"] for r in rows).values())
    out["tokens"] = {"quantiles": {k: _quantiles(v) for k, v in toks.items()},
                     "histogram_2k_by_max": {f"{k}K-{k + 2}K": hist[k] for k in range(8, 32, 2)}}
    return out


def rebuild():
    """Re-materialize every context from the raw corpora and compare it with its documents/ hash."""
    recs = {s: load_documents(s) for s in SOURCES}
    docs = load_needed([r for rs in recs.values() for r in rs])
    out = {}
    for s, rs in recs.items():
        make = ruler.materialize if s in ruler.SOURCES else materialize
        bad = [r["doc_id"] for r in rs if sha256(make(r, docs)) != r["sha256"]]
        out[s] = {"records": len(rs), "mismatches": len(bad), "examples": bad[:5]}
    return out
