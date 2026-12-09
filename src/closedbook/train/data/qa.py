"""Doubao QA and rubrics for the train1 documents.

QA is generated as closedbook.synthetic.generate does it (one question per halves() half, QA_PROMPT via
qa_messages, parse_qa, up to three attempts with sample=attempt, the same record fields), except
that the span category comes from the document's documents/ record instead of the source, and is
stored in each record. Rubrics come from closedbook.evaluate.generate_rubrics (the paper's rubric prompt,
each bound to the qa_sha of the question and answer it was written for). An item whose attempts
all failed keeps its failure record and is not requested again: the retry would hit the cache.
"""
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from closedbook import artifacts
from closedbook.data import Example
from closedbook.evaluate import generate_rubrics as _generate_rubrics
from closedbook.evaluate import load_rubrics, qa_hash
from closedbook.llm import ChatBackend, append_jsonl, get_backend
from closedbook.synthetic import halves, parse_qa, qa_messages

from .common import BACKEND, QA_VERSION, WORK, read_jsonl, write_json
from .documents import QA_SOURCES, documents_path, load_contexts, load_documents

CALLS = WORK / "calls"
MAX_CONCURRENCY = 48


def qa_records(source):
    return read_jsonl(artifacts.synthetic_path(source, QA_VERSION))


def rubric_records(source):
    return read_jsonl(artifacts.rubric_path(source, QA_VERSION))


def _documents(pilot=0):
    """(source, record) of the QA documents (the first `pilot` per source if given), sources
    interleaved so that any prefix covers every source."""
    per = {s: load_documents(s)[: pilot or None] for s in QA_SOURCES}
    return [(s, per[s][i]) for i in range(max(map(len, per.values()))) for s in QA_SOURCES if i < len(per[s])]


def _log_calls(stage, backend, **extra):
    CALLS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    write_json(CALLS / f"{stage}-{stamp}.json", {"stage": stage, "backend": backend.name, "stats": dict(backend.stats),
                                                 **extra})


def generate_qa(pilot=0, concurrency=32, attempts=3):
    from openai import BadRequestError
    from tqdm import tqdm

    from closedbook.synthetic import PROMPT_SHA

    backend = get_backend(BACKEND, concurrency=min(concurrency, MAX_CONCURRENCY))
    artifacts.check_writable("synthetic_qa", backend.name, PROMPT_SHA, QA_VERSION)
    contexts = {s: load_contexts(s) for s in QA_SOURCES}
    tried = {s: {(q["doc_id"], q["question_index"]) for q in qa_records(s)} for s in QA_SOURCES}
    items = [(s, r["doc_id"], i, h, r["category"]) for s, r in _documents(pilot)
             for i, h in enumerate(halves(contexts[s][r["doc_id"]])) if (r["doc_id"], i) not in tried[s]]
    if not items:
        return

    def work(b, item):
        source, doc_id, index, excerpt, category = item
        record = {"doc_id": doc_id, "question_index": index, "question": None, "generator": b.name,
                  "category": category}
        try:
            for attempt in range(attempts):
                out = b.chat(qa_messages(excerpt, category), sample=attempt)
                record["model"] = out.get("model")
                qa = parse_qa(out["content"])
                if qa:
                    return source, {**record, **qa}
        except BadRequestError as e:
            record["error"] = str(e)[:500]
        return source, record

    files = {}
    for s in QA_SOURCES:
        path = artifacts.synthetic_path(s, QA_VERSION)
        path.parent.mkdir(parents=True, exist_ok=True)
        files[s] = append_jsonl(open(path, "a"))
    try:
        backend.map(work, items, tqdm(total=len(items), desc="qa", mininterval=30, file=sys.stdout),
                    on_result=lambda res: files[res[0]](res[1]))
    finally:
        _log_calls("qa", backend, items=len(items), pilot=pilot)


def qa_complete():
    """Every source has its documents and every half of every document has a QA record (valid or
    failed)."""
    for s in QA_SOURCES:
        if not documents_path(s).exists():
            return False
        have = {(q["doc_id"], q["question_index"]) for q in qa_records(s)}
        if any((r["doc_id"], i) not in have for r in load_documents(s) for i in (0, 1)):
            return False
    return True


def qa_examples(source, contexts=None, docs=None):
    """Examples (without rubric) of a source's valid QA records, restricted to `docs` if given."""
    contexts = contexts if contexts is not None else load_contexts(source)
    return [Example(source=source, id=f"{q['doc_id']}-{q['question_index']}", context=contexts[q["doc_id"]],
                    question=q["question"], answer=q["answer"])
            for q in qa_records(source) if q.get("question") and (docs is None or q["doc_id"] in docs)]


class _Limit:
    """A concurrency cap that can be raised while in use."""

    def __init__(self, n):
        self.n, self.used, self.cv = n, 0, threading.Condition()

    def set(self, n):
        with self.cv:
            self.n = n
            self.cv.notify_all()

    def __enter__(self):
        with self.cv:
            self.cv.wait_for(lambda: self.used < self.n)
            self.used += 1

    def __exit__(self, *exc):
        with self.cv:
            self.used -= 1
            self.cv.notify()


class _Shared:
    """A view of a backend whose chat calls count against a limit shared with other views, so the
    per-source generate_rubrics calls run in parallel under one cap."""

    map = ChatBackend.map

    def __init__(self, backend, limit):
        self._backend, self._limit = backend, limit
        self.name, self.concurrency = backend.name, MAX_CONCURRENCY

    def chat(self, *args, **kwargs):
        with self._limit:
            return self._backend.chat(*args, **kwargs)


def generate_rubrics(follow=False, concurrency=16, pilot=0, poll=60):
    """Rubrics for every valid QA item that has none, all sources in parallel; with follow, repeat
    until QA generation is complete and every item has been tried, raising the cap to the maximum
    once QA is done."""
    backend = get_backend(BACKEND)
    limit = _Limit(min(concurrency, MAX_CONCURRENCY))
    docs = {s: {r["doc_id"] for r in load_documents(s)[:pilot]} for s in QA_SOURCES} if pilot else {}

    def run(s):
        tried = {(r["id"], r.get("qa_sha")) for r in rubric_records(s)}
        todo = [ex for ex in qa_examples(s, docs=docs.get(s)) if (ex.id, qa_hash(ex)) not in tried]
        if not todo:
            return 0
        n = len(_generate_rubrics(_Shared(backend, limit), s, version=QA_VERSION, examples=todo))
        print(f"{datetime.now():%H:%M:%S} rubrics {s}: +{n}", flush=True)
        return n

    total = 0
    try:
        with ThreadPoolExecutor(len(QA_SOURCES)) as pool:
            while True:
                done = qa_complete()
                if follow and done:
                    limit.set(MAX_CONCURRENCY)
                n = sum(pool.map(run, QA_SOURCES))
                total += n
                if not follow or (done and n == 0):
                    break
                if n == 0:
                    time.sleep(poll)
    finally:
        _log_calls("rubrics", backend, rubrics=total, pilot=pilot)


def status():
    out = {}
    for s in QA_SOURCES:
        docs, qa = load_documents(s), qa_records(s)
        valid = [q for q in qa if q.get("question")]
        stored = load_rubrics(s, QA_VERSION)
        bound = sum(stored.get(f"{q['doc_id']}-{q['question_index']}", (None,))[0]
                    == qa_hash(Example(s, "", "", q["question"], q["answer"])) for q in valid)
        out[s] = {"documents": len(docs), "qa_items": 2 * len(docs), "qa_records": len(qa), "qa_valid": len(valid),
                  "qa_errors": sum(bool(q.get("error")) for q in qa), "rubric_records": len(rubric_records(s)),
                  "rubrics": bound}
    out["total"] = {k: sum(v[k] for v in out.values()) for k in next(iter(out.values()))}
    return out
