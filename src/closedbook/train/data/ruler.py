"""RULER-style synthetic retrieval tasks (sources train/ruler-<task>), deterministic from the seed.

Five tasks after RULER (Hsieh et al., 2024), worded by this module: niah_single (one key with a
number, word or UUID value), niah_multikey (the target among 3-7 distractor keys of the same
kind), niah_multivalue (four values of one key), niah_multiquery (four keys asked at once) and
variable_tracking (a chain of assignments among 1-2 distractor chains). Haystacks are paragraph-
aligned excerpts of unused dedup-clean training documents (never Paul Graham essays or RULER's
noise); needles go in at sentence boundaries at uniformly random depths. Each documents/ record
holds the haystack spans, the needles with their offsets and the item itself (question, answer,
templated rubric, expected and forbidden values), so contexts rebuild from the raw corpora.
"""
import multiprocessing as mp
import os
import random
import re
import uuid
from collections import Counter

from .common import BINS, HELDOUT_FRACTION, MIN_TOKENS, SLACK, bin_of, read_jsonl, seeded_key, sha256, write_jsonl
from .dedup import EVAL_THRESHOLD, EvalIndex, shingles
from .documents import HAYSTACK, contexts_path, documents_path
from .text import PARA, cut, nearest
from .words import ADJECTIVES, NOUNS

TASKS = {"niah_single": 250, "niah_multikey": 200, "niah_multivalue": 200, "niah_multiquery": 200,
         "variable_tracking": 150}
SOURCES = [f"train/ruler-{t}" for t in TASKS]
_G = {}  # inherited by forked workers: lengths, evaluation index, haystack pool by corpus
VALUE_TYPES = ("number", "word", "uuid")
KINDS = {"number": ("access code", "reference number", "serial number", "account number"),
         "word": ("password", "code word", "passphrase"),
         "uuid": ("identifier", "tracking ID", "reference key")}
NEEDLE = ("The {kind} for {key} is {value}.",
          "Note for later: the {kind} for {key} is {value}.",
          "Keep in mind that the {kind} assigned to {key} is {value}.",
          "For {key}, the {kind} is {value}.")
MULTI_NEEDLE = ("One of the {kind}s for {key} is {value}.",
                "Among the {kind}s for {key} is {value}.",
                "The {kind}s for {key} include {value}.")
VT_NEEDLE = (("Set the variable {var} to {value}.", "Set the variable {var} to the value of {src}."),
             ("Let {var} = {value}.", "Let {var} = {src}."))
QUESTION = {
    "one": ("What is the {kind} for {key}?",
            "According to the text, what is the {kind} for {key}?",
            "Which {kind} does the text give for {key}?"),
    "values": ("What are all the {kind}s for {key} mentioned in the text?",
               "The text gives several {kind}s for {key}. List all of them."),
    "queries": ("What are the {kind}s for {keys}? Give the one for each.",
                "List the {kind} for each of the following: {keys}."),
    "vt": ("The text assigns values to variables, some of them by copying another variable. Which variables "
           "end up holding the value {value}? List all of them.",
           "Follow the variable assignments in the text. Which variables have the value {value}? List every one."),
}
MULTI_VALUES = 4
MULTI_QUERIES = 4
DISTRACTORS = (3, 7)
VT_CHAIN = 5
VT_DISTRACTOR_CHAINS = (1, 2)
_BOUNDARY = re.compile(r"(?<=[.!?]) (?=[A-Z\"“])|\n\n")


def score(answer_text, expected, forbidden=()):
    """True iff every expected value occurs in the answer as a whole token (case-insensitive) and
    none of the forbidden values (distractors) does; with forbidden=() this is RULER's
    string_match_all, except that a value inside a longer number or word does not count."""
    a = (answer_text or "").lower()

    def has(v):
        return re.search(rf"(?<![0-9a-z]){re.escape(str(v).lower())}(?![0-9a-z])", a) is not None

    return all(map(has, expected)) and not any(map(has, forbidden))


def _join(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


class _Draw:
    """Distinct keys, values and variable names for one item."""

    def __init__(self, rng):
        self.rng, self.used = rng, set()

    def _fresh(self, make):
        while True:
            v = make()
            if v not in self.used:
                self.used.add(v)
                return v

    def key(self):
        while True:
            a, n = self.rng.choice(ADJECTIVES), self.rng.choice(NOUNS)
            if a != n and not {a, n, f"{a}-{n}"} & self.used:
                self.used.update((a, n, f"{a}-{n}"))
                return f"{a}-{n}"

    def value(self, vtype):
        if vtype == "number":
            return self._fresh(lambda: str(self.rng.randrange(1_000_000, 10_000_000)))
        if vtype == "word":
            return self._fresh(lambda: self.rng.choice(NOUNS))
        return self._fresh(lambda: str(uuid.UUID(int=self.rng.getrandbits(128), version=4)))

    def var(self):
        return self._fresh(lambda: "".join(self.rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(5)))


def _spec(task, i, rng):
    """The item without its haystack: needles as (text, chain), question, answer, rubric, values."""
    draw = _Draw(rng)
    vtype = VALUE_TYPES[i % 3] if task == "niah_single" else rng.choice(VALUE_TYPES)
    kind = rng.choice(KINDS[vtype])
    info = {"value_type": vtype, "kind": kind}
    exact = "each value must match exactly, apart from letter case"
    if task in ("niah_single", "niah_multikey"):
        t, q = rng.randrange(len(NEEDLE)), rng.randrange(len(QUESTION["one"]))
        key, value = draw.key(), draw.value(vtype)
        others = [(draw.key(), draw.value(vtype)) for _ in range(rng.randint(*DISTRACTORS) if task == "niah_multikey" else 0)]
        needles = [(NEEDLE[t].format(kind=kind, key=k, value=v), None) for k, v in [(key, value)] + others]
        rubric = [f"- The correct answer is {value}, the {kind} the text gives for {key}.",
                  f"- The response is CORRECT if it gives {value} as the {kind} for {key}; the value must match "
                  f"exactly, apart from letter case.",
                  "- The response is WRONG if it gives a different value, several candidate values, or no value."]
        if others:
            rubric.append(f"- The text also gives {kind}s for other keys ({_join(k for k, _ in others)}); the response "
                          f"is WRONG if it gives any of their values ({_join(v for _, v in others)}), instead of "
                          f"{value} or in addition to it.")
        info.update(keys=[key], distractor_keys=[k for k, _ in others], template=t, question_template=q)
        return dict(needles=needles, question=QUESTION["one"][q].format(kind=kind, key=key), answer=value,
                    rubric=rubric, expected=[value], forbidden=[v for _, v in others], info=info)
    if task == "niah_multivalue":
        t, q = rng.randrange(len(MULTI_NEEDLE)), rng.randrange(len(QUESTION["values"]))
        key = draw.key()
        values = [draw.value(vtype) for _ in range(MULTI_VALUES)]
        rubric = [f"- The correct answer lists all {len(values)} {kind}s the text gives for {key}: {_join(values)}.",
                  f"- The response is CORRECT if it contains all {len(values)} values, in any order and with any "
                  f"wording; {exact}.",
                  f"- The response is WRONG if any of the {len(values)} values is missing or altered."]
        info.update(keys=[key], template=t, question_template=q)
        return dict(needles=[(MULTI_NEEDLE[t].format(kind=kind, key=key, value=v), None) for v in values],
                    question=QUESTION["values"][q].format(kind=kind, key=key), answer=", ".join(values),
                    rubric=rubric, expected=values, forbidden=[], info=info)
    if task == "niah_multiquery":
        t, q = rng.randrange(len(NEEDLE)), rng.randrange(len(QUESTION["queries"]))
        pairs = [(draw.key(), draw.value(vtype)) for _ in range(MULTI_QUERIES)]
        rubric = [f"- The correct answer gives the {kind} for each of the {len(pairs)} keys: "
                  + "; ".join(f"{k}: {v}" for k, v in pairs) + ".",
                  f"- The response is CORRECT if it gives all {len(pairs)} values, {exact}, and does not attribute a "
                  f"value to the wrong key.",
                  "- The response is WRONG if any value is missing, altered, or attributed to the wrong key."]
        info.update(keys=[k for k, _ in pairs], template=t, question_template=q)
        return dict(needles=[(NEEDLE[t].format(kind=kind, key=k, value=v), None) for k, v in pairs],
                    question=QUESTION["queries"][q].format(kind=kind, keys=_join(k for k, _ in pairs)),
                    answer="; ".join(f"{k}: {v}" for k, v in pairs), rubric=rubric,
                    expected=[v for _, v in pairs], forbidden=[], info=info)
    t, q = rng.randrange(len(VT_NEEDLE)), rng.randrange(len(QUESTION["vt"]))
    init, copy = VT_NEEDLE[t]
    chains = []
    for c in range(1 + rng.randint(*VT_DISTRACTOR_CHAINS)):
        value = draw._fresh(lambda: str(rng.randrange(10_000, 100_000)))
        names = [draw.var() for _ in range(VT_CHAIN if c == 0 else rng.randint(3, VT_CHAIN))]
        chains.append((value, names))
    needles = [(init.format(var=names[0], value=value) if j == 0 else copy.format(var=v, src=names[j - 1]), c)
               for c, (value, names) in enumerate(chains) for j, v in enumerate(names)]
    (value, names), others = chains[0], [v for _, ns in chains[1:] for v in ns]
    rubric = [f"- The correct answer lists the {len(names)} variables that hold the value {value}: {_join(names)}.",
              f"- The response is CORRECT if it lists all {len(names)} of these variables, in any order.",
              f"- The response is WRONG if any of them is missing, or if it also lists variables of the other "
              f"assignment chains ({_join(others)}), which do not hold {value}."]
    info = {"value": value, "chains": [{"value": v, "variables": ns} for v, ns in chains], "template": t,
            "question_template": q}
    return dict(needles=needles, question=QUESTION["vt"][q].format(value=value), answer=", ".join(names),
                rubric=rubric, expected=names, forbidden=others, info=info)


def _haystack(rng, docs, budget, min_tokens, lengths):
    """(text, spans) of paragraph-aligned excerpts of random documents joined by blank lines, cut
    at a paragraph end to at most `budget` tokens; None if under min_tokens."""
    parts, chars, used = [], 0, set()
    while chars < budget * 6 and len(used) < len(docs):
        d = docs[rng.randrange(len(docs))]
        if d["key"] in used:
            continue
        used.add(d["key"])
        body = d["body"]
        s = rng.choice([0] + [m.end() for m in re.finditer(PARA, body[: len(body) // 2])])
        parts.append((d, s, len(body)))
        chars += len(body) - s + len(PARA)
    joined = PARA.join(d["body"][s:e] for d, s, e in parts)
    end = cut(joined, 0, budget, lengths, min_tokens)
    if end is None:
        return None
    spans, off = [], 0
    for d, s, e in parts:
        spans.append((d, s, min(e, s + end - off)))
        off += e - s + len(PARA)
        if off > end:
            break
    text = PARA.join(d["body"][s:e] for d, s, e in spans)
    assert text == joined[:end]
    return text, [{"corpus": d["corpus"], "file": d["file"], "row": d["row"], "id": d["key"],
                   "body_sha256": d["body_sha256"], "cut": [s, e]} for d, s, e in spans]


def insert(haystack, needles):
    """The haystack with each {"offset", "text"} needle inserted (needles sorted by offset)."""
    out, prev = [], 0
    for n in needles:
        out += [haystack[prev: n["offset"]], n["text"]]
        prev = n["offset"]
    return "".join(out + [haystack[prev:]])


def _place(rng, haystack, needles):
    """Needles at sentence boundaries nearest to uniformly random depths; a chain's needles keep
    their order."""
    cands = [0] + [m.end() for m in _BOUNDARY.finditer(haystack)]
    depths = [rng.random() for _ in needles]
    for c in {c for _, c in needles if c is not None}:
        idx = [j for j, (_, cc) in enumerate(needles) if cc == c]
        for j, d in zip(idx, sorted(depths[j] for j in idx)):
            depths[j] = d
    placed = [(nearest(cands, d * len(haystack)), j) for j, d in enumerate(depths)]
    return [{"offset": o, "text": needles[j][0] + " ", "depth": round(o / len(haystack), 4)} for o, j in sorted(placed)]


def _item(task, i, k, rng, docs, lengths, index, attempts=6):
    spec = _spec(task, i, rng)
    need = max(lengths.tokens(" ".join(t for t, _ in spec["needles"])).values()) + 2 * len(spec["needles"])
    lo, hi = BINS[k]
    budget = rng.randrange(lo + SLACK, hi) - need
    for _ in range(attempts):
        got = _haystack(rng, docs, budget, MIN_TOKENS - need, lengths)
        if got is None:
            continue
        hay, spans = got
        needles = _place(rng, hay, spec["needles"])
        ctx = insert(hay, needles)
        tok = lengths.tokens(ctx)
        if bin_of(tok) != k:
            budget -= max(0, max(tok.values()) - hi + 16)
            continue
        f = index.overlap(shingles(ctx))
        if f > EVAL_THRESHOLD:
            continue
        doc_id = f"ruler-{task}-{i:04d}"
        rec = {"doc_id": doc_id, "source": f"train/ruler-{task}", "task": task,
               "origin": {"generator": "closedbook.train.data.ruler", "seed_key": seeded_key("ruler", task, i),
                          "haystack": spans, "needles": needles},
               "question": spec["question"], "answer": spec["answer"], "rubric": "\n".join(spec["rubric"]),
               "expected": spec["expected"], "forbidden": spec["forbidden"], "ruler": spec["info"],
               "bin": k, "context_tokens": tok, "chars": len(ctx), "sha256": sha256(ctx),
               "dedup": {"eval_overlap_context": round(f, 6)}, "category": "ruler"}
        return rec, ctx
    raise RuntimeError(f"ruler {task} #{i}: no haystack fits bin {k}")


def _job(job):
    task, i, k, corpus = job
    return _item(task, i, k, random.Random(seeded_key("ruler", task, i)), _G["pool"][corpus], _G["lengths"],
                 _G["index"])


def build(lengths, workers=48):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    pool = {}
    for r in read_jsonl(HAYSTACK):
        pool.setdefault(r["corpus"], []).append(r)
    for c in pool:
        pool[c].sort(key=lambda r: seeded_key("haystack", c, r["key"]))
    corpora = sorted(pool)
    _G.update(lengths=lengths, index=EvalIndex(), pool=pool)
    jobs = {}
    for task, n in TASKS.items():
        rng = random.Random(seeded_key("ruler", task))
        bins = [k for k in range(len(BINS)) for _ in range(n // len(BINS) + (k < n % len(BINS)))]
        rng.shuffle(bins)
        order = corpora * (n // len(corpora) + 1)
        jobs[task] = [(task, i, k, order[i]) for i, k in enumerate(bins)]
    with mp.get_context("fork").Pool(workers) as p:
        done = iter(p.map(_job, [j for js in jobs.values() for j in js], chunksize=2))
    out = {}
    for task, n in TASKS.items():
        source = f"train/ruler-{task}"
        items = [next(done) for _ in range(n)]
        held = set(sorted((r["doc_id"] for r, _ in items), key=lambda d: seeded_key("split", source, d))
                   [: round(n * HELDOUT_FRACTION)])
        for r, _ in items:
            r["split"] = "heldout" if r["doc_id"] in held else "train"
        write_jsonl(documents_path(source), [r for r, _ in items])
        write_jsonl(contexts_path(source), [{"doc_id": r["doc_id"], "sha256": r["sha256"], "context": c} for r, c in items])
        out[source] = {"items": n, "bins": dict(Counter(r["bin"] for r, _ in items)),
                       "corpora": dict(Counter(r["origin"]["haystack"][0]["corpus"] for r, _ in items))}
        print(source, out[source], flush=True)
    return out


def materialize(rec, docs):
    """The context of a RULER documents/ record, from raw documents {(corpus, key): Doc}."""
    parts = []
    for h in rec["origin"]["haystack"]:
        d = docs[(h["corpus"], h["id"])]
        if sha256(d.body) != h["body_sha256"]:
            raise RuntimeError(f"{rec['doc_id']}: body of {h['corpus']}/{h['id']} changed (reader or raw file)")
        parts.append(d.body[h["cut"][0]: h["cut"][1]])
    return insert(PARA.join(parts), rec["origin"]["needles"])
