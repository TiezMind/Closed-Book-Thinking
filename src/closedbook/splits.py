"""Held-out documents of every evaluation split, for deduplicating training data against them.

`python -m closedbook.splits manifest` writes data/splits/heldout.jsonl: one record per distinct context
of the TEST draws (the six models' samples), the reproduction's prompt-dev draw and DEV (dev1-a,
dev1-b), with

  source (of the first item seen), doc_id, splits (e.g. ["test:Qwen3.6-27B", "dev-a"]),
  items ([split, source, id, question sha256[:16]]; LooGLE sources share documents),
  chars, sha256 (raw context), norm_sha256 (normalized context), anchors

`anchors` are the hashes of the document's normalized 13-word shingles that fall in a fixed 1/64
hash bucket (a content-defined sample, so any sizeable copy of the document, whatever its offsets
or truncation, contains the same anchors), capped at 512 per document. `contamination(text,
index)` returns the held-out documents sharing at least `min_anchors` anchors with a candidate
training text; a training document that reproduces 10+ shingle-bucket hits of a held-out one has
copied roughly 64 * 10 = 640+ words of it.

RULER haystacks are shared filler (Paul Graham essays), so every RULER item carries the same
anchors; for RULER the item-specific content is the needles, which dedup should key on
(question_sha256 per item covers the question; the needles are in the item's answer).
"""
import hashlib
import json
import re
from collections import defaultdict

from .data import SOURCES, read_samples
from .llm import ROOT

OUT = ROOT / "data" / "splits" / "heldout.jsonl"
SHINGLE = 13
BUCKET = 64
MAX_ANCHORS = 512
_WORD = re.compile(r"\w+", re.UNICODE)


def normalize(text):
    return " ".join(_WORD.findall(text.lower()))


def _h(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def anchors(text, cap=MAX_ANCHORS):
    words = normalize(text).split()
    out = set()
    for i in range(max(0, len(words) - SHINGLE + 1)):
        h = _h(" ".join(words[i: i + SHINGLE]))
        if h % BUCKET == 0:
            out.add(h)
    return sorted(out)[:cap] if cap else sorted(out)


def draws():
    """(split label, tag of data/samples) of every held-out draw."""
    from .dev import REPRO_DEV_TAG, TAGS, TEST_TAGS

    return [(f"test:{t}", t) for t in TEST_TAGS] + [("repro-dev", REPRO_DEV_TAG)] + [(s, t) for s, t in TAGS.items()]


def build():
    from .dev import doc_of

    docs = {}
    for label, tag in draws():
        for source in SOURCES:
            try:
                exs = read_samples(tag, source)
            except FileNotFoundError:
                continue
            for ex in exs:
                sha = hashlib.sha256(ex.context.encode()).hexdigest()
                d = docs.get(sha)
                if d is None:
                    d = docs[sha] = {"source": source, "doc_id": doc_of(ex), "splits": [], "items": [],
                                     "chars": len(ex.context), "sha256": sha, "_text": ex.context}
                if label not in d["splits"]:
                    d["splits"].append(label)
                d["items"].append([label, source, ex.id, hashlib.sha256(ex.question.encode()).hexdigest()[:16]])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        for d in sorted(docs.values(), key=lambda d: (d["source"], d["doc_id"], d["sha256"])):
            text = d.pop("_text")
            d["norm_sha256"] = hashlib.sha256(normalize(text).encode()).hexdigest()
            d["anchors"] = anchors(text)
            f.write(json.dumps(d) + "\n")
    return len(docs)


def load_index(path=OUT):
    """anchor -> [record index], plus the records (without anchors)."""
    index, records = defaultdict(list), []
    for i, line in enumerate(open(path)):
        r = json.loads(line)
        for a in r.pop("anchors"):
            index[a].append(i)
        records.append(r)
    return index, records


def contamination(text, index, min_anchors=10):
    """[(held-out record index, shared anchors)] with at least min_anchors shared, most first."""
    idx, _ = index
    hits = defaultdict(int)
    for a in anchors(text, cap=None):
        for i in idx.get(a, ()):
            hits[i] += 1
    return sorted(((i, n) for i, n in hits.items() if n >= min_anchors), key=lambda x: -x[1])


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m closedbook.splits")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("manifest")
    c = sub.add_parser("check", help="flag lines of a JSONL file whose `field` overlaps a held-out document")
    c.add_argument("jsonl")
    c.add_argument("--field", default="text")
    c.add_argument("--min-anchors", type=int, default=10)
    a = ap.parse_args(argv)
    if a.cmd == "manifest":
        print(f"{build()} held-out documents -> {OUT}")
    else:
        index = load_index()
        for n, line in enumerate(open(a.jsonl)):
            hits = contamination(json.loads(line)[a.field], index, a.min_anchors)
            if hits:
                recs = index[1]
                print(json.dumps({"line": n, "hits": [[recs[i]["source"], recs[i]["doc_id"], k] for i, k in hits[:5]]}))


if __name__ == "__main__":
    main()
