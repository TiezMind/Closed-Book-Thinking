"""Synthetic QA for LBv2/multidoc_qa, LBv2/singledoc_qa and LooGLE/summarization.

The paper generates these with Gemini-3-Flash but does not publish the generation prompt.
The prompt below is ours. The procedure follows the authors' released qmsum QA
(itsnamgyu/longbench_synthetic_v2): each document is split into two halves and one question
is written per half; evaluation then uses the full document. Rubrics are produced afterwards
by the paper's rubric prompt, as for the original-QA sources.
"""
import json
import random

from .artifacts import check_writable, prompt_sha, synthetic_path
from .data import SEED, SOURCES, synthetic_contexts
from .judge import json_objects
from .llm import append_jsonl

SPAN_REQUIREMENT = {
    "single-span": "The information needed to answer must sit in one contiguous passage of the excerpt "
    "(a few sentences), and the question must pin that passage down unambiguously.",
    "multi-span": "Answering must require combining information from at least two passages that are far apart "
    "in the excerpt; neither passage alone may suffice.",
}

QA_PROMPT = """You are writing an evaluation question for long-context language models.

**Document excerpt**
{excerpt}

**Task**
Write one question about the document excerpt above, together with its reference answer.

**Requirements**
1. The question must be answerable from the excerpt alone and not from general knowledge.
2. The answer must be specific and verifiable: names, numbers, dates, decisions, or short explanations stated in the text.
3. {span_requirement}
4. The question must be self-contained: name the entities it asks about instead of referring to "the excerpt" or "the text above".
5. The reference answer must be concise (at most three sentences) and must not contradict any other part of the document.
6. Quote the supporting evidence verbatim from the excerpt.
7. Write the question and the answer in the language of the excerpt.

**Output**
Output a single JSON object and nothing else:
{"question": str, "answer": str, "evidence": [str, ...]}"""


PROMPT_SHA = prompt_sha(QA_PROMPT, *SPAN_REQUIREMENT.values())


def halves(text):
    """Split near the middle at the nearest paragraph (else line, else space) boundary."""
    mid = len(text) // 2
    for sep in ("\n\n", "\n", " "):
        left, right = text.rfind(sep, 0, mid), text.find(sep, mid)
        cands = [i for i in (left, right) if i > 0]
        if cands:
            cut = min(cands, key=lambda i: abs(i - mid)) + len(sep)
            return [text[:cut], text[cut:]]
    return [text[:mid], text[mid:]]


def qa_messages(excerpt, category):
    from .prompts import fill

    return [{"role": "user", "content": fill(QA_PROMPT, excerpt=excerpt, span_requirement=SPAN_REQUIREMENT[category])}]


def parse_qa(content):
    for obj in reversed(json_objects(content)):
        q, a = obj.get("question"), obj.get("answer")
        if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
            ev = obj.get("evidence")
            return {"question": q.strip(), "answer": a.strip(), "evidence": ev if isinstance(ev, list) else []}
    return None


def select_documents(name, length_filters, max_docs, seed=SEED):
    """Documents in a seeded order that pass every model's length filter."""
    docs = sorted(synthetic_contexts(name), key=lambda d: d["doc_id"])
    random.Random(seed).shuffle(docs)
    picked = []
    for d in docs:
        if len(picked) == max_docs:
            break
        if all(f(d["context"]) for f in length_filters):
            picked.append(d)
    return picked


def generate(backend, name, docs, attempts=3, progress=None, version=None):
    """Append one QA per document half to a QA version (default: the configured one), skipping
    items that have one."""
    from openai import BadRequestError

    check_writable("synthetic_qa", backend.name, PROMPT_SHA, version)
    path = synthetic_path(name, version)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        done = {(q["doc_id"], q["question_index"]) for q in map(json.loads, open(path)) if q.get("question")}
    category = SOURCES[name].category
    items = [(d["doc_id"], i, h) for d in docs for i, h in enumerate(halves(d["context"])) if (d["doc_id"], i) not in done]

    def work(b, item):
        doc_id, index, excerpt = item
        record = {"doc_id": doc_id, "question_index": index, "question": None, "generator": b.name}
        try:
            for attempt in range(attempts):
                out = b.chat(qa_messages(excerpt, category), sample=attempt)
                record["model"] = out.get("model")
                qa = parse_qa(out["content"])
                if qa:
                    return {**record, **qa}
        except BadRequestError as e:
            record["error"] = str(e)[:500]
        return record

    with open(path, "a") as f:
        return backend.map(work, items, progress, on_result=append_jsonl(f))
