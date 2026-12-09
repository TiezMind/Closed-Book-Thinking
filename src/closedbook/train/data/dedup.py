"""Document-level 13-word-shingle overlap with everything the evaluation can contain, and near-
duplicates within the training set.

A shingle is 13 consecutive words of the lowercased, whitespace-split text; each word is hashed
with blake2b and the 13 word hashes are combined polynomially into 64 bits. The evaluation index is
the sorted set of shingle hashes of every string field of: the raw pools of the 15 evaluation
sources (the three generated-QA sources through their contexts), every row of LongBench-v2, all
LooGLE and ZeroSCROLLS files, all of LongBench v1, every RULER row on disk, and every sample file of
the evaluation draws (TEST, the reproduction's dev draw, DEV-A/B). LongBench v1 and the RULER tasks
outside the evaluation are extra caution beyond the evaluated sources.
"""
import hashlib
import io
import json
import multiprocessing as mp
import zipfile
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np

from .common import RAW, WORK, write_json
from .text import fix_chars

N = 13
EVAL_THRESHOLD = 0.005
NEAR_DUP_THRESHOLD = 0.2
INDEX = WORK / "eval_shingles.npy"
INDEX_STATS = WORK / "eval_index.json"
EVAL_DRAWS = ("Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.6-27B", "gemma-4-12B-it", "gemma-4-31B-it", "gemma-4-E4B-it",
              "dev", "dev1-a", "dev1-b")
_P = np.uint64(0x9E3779B97F4A7C15)


@lru_cache(maxsize=1 << 22)
def _word(w):
    return int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "little")


def shingles(text):
    """Sorted unique 64-bit hashes of the text's 13-word shingles (after the readers' character
    repair, so that training and evaluation texts compare alike)."""
    words = fix_chars(text).lower().split()
    if len(words) < N:
        return np.empty(0, np.uint64)
    ids = np.fromiter(map(_word, words), np.uint64, len(words))
    h = np.zeros(len(words) - N + 1, np.uint64)
    for j in range(N):
        h = h * _P + ids[j: j + len(h)]
    return np.unique(h)


def _strings(obj):
    """Every string of a record: string fields, and lists of strings joined by newlines."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        if obj and all(isinstance(x, str) for x in obj):
            yield "\n".join(obj)
        else:
            for v in obj:
                yield from _strings(v)


def _jsonl_lines(f):
    for line in f:
        line = line.strip()
        if line:
            yield json.loads(line)


def eval_records():
    """(group, record) for everything the evaluation can contain."""
    import pandas as pd

    from closedbook.data import GENERATED_QA, RAW as EVAL_RAW, SAMPLES, SOURCES, synthetic_contexts

    for name, src in SOURCES.items():
        if name in GENERATED_QA:
            for d in synthetic_contexts(name):
                yield name, d
        else:
            for ex in src.load():
                yield name, ex.to_dict()
    for r in json.load(open(EVAL_RAW / "zai-org/LongBench-v2/data.json")):
        yield "LongBench-v2 (all rows)", r
    for path in sorted((EVAL_RAW / "bigai-nlco/LooGLE/data").glob("*.jsonl")) + sorted(
            (RAW / "bigai-nlco/LooGLE/data").glob("*.jsonl")):
        with open(path) as f:
            for r in _jsonl_lines(f):
                yield "LooGLE (all files)", r
    for path in sorted((EVAL_RAW / "tau/zero_scrolls").glob("*.zip")) + sorted((RAW / "tau/zero_scrolls").glob("*.zip")):
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if n.endswith(".jsonl")):
                for r in _jsonl_lines(io.TextIOWrapper(z.open(name), encoding="utf-8")):
                    yield "ZeroSCROLLS (all tasks)", r
    with zipfile.ZipFile(EVAL_RAW / "zai-org/LongBench/data.zip") as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".jsonl")):
            for r in _jsonl_lines(io.TextIOWrapper(z.open(name), encoding="utf-8")):
                yield "LongBench v1 (all tasks)", r
    for path in sorted((EVAL_RAW / "simonjegou/ruler").glob("*/test-*.parquet")):
        for r in pd.read_parquet(path, columns=["context", "question"]).to_dict("records"):
            yield "RULER (all tasks, all lengths)", r
    for tag in EVAL_DRAWS:
        for path in sorted((SAMPLES / tag).glob("*.jsonl")):
            with open(path) as f:
                for r in _jsonl_lines(f):
                    yield f"draw {tag}", r


def build_index(workers=48):
    """Write the sorted unique shingle hashes of the evaluation texts and per-group statistics."""
    seen, texts, stats = set(), [], {}
    for group, record in eval_records():
        g = stats.setdefault(group, Counter())
        g["records"] += 1
        for t in _strings(record):
            if len(t) < 40:
                continue
            key = hashlib.sha1(t.encode()).digest()
            if key in seen:
                continue
            seen.add(key)
            texts.append(t)
            g["unique_texts"] += 1
            g["chars"] += len(t)
    with mp.get_context("fork").Pool(workers) as pool:
        arrays = pool.map(shingles, texts, chunksize=8)
    index = np.unique(np.concatenate(arrays))
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(INDEX, index)
    out = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "shingle_words": N,
           "unique_shingles": int(len(index)), "groups": {k: dict(v) for k, v in stats.items()}}
    write_json(INDEX_STATS, out)
    return out


class EvalIndex:
    def __init__(self, path=INDEX):
        self.h = np.load(path, mmap_mode="r")

    def overlap(self, sh):
        """Fraction of the (unique) shingles sh that occur in the evaluation index."""
        if len(sh) == 0:
            return 0.0
        i = np.minimum(np.searchsorted(self.h, sh), len(self.h) - 1)
        return float(np.count_nonzero(self.h[i] == sh)) / len(sh)


_INDEX = None


def _overlap_worker(text):
    sh = shingles(text)
    return _INDEX.overlap(sh), sh


def overlaps(texts, workers=48, keep_shingles=True):
    """[(evaluation overlap fraction, shingles or None)] for texts, in parallel."""
    global _INDEX
    _INDEX = EvalIndex()
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(_overlap_worker, texts, chunksize=2)
    return res if keep_shingles else [(f, None) for f, _ in res]


def containment_in_earlier(arrays):
    """For each document (its unique shingle hashes, documents in priority order), the fraction of
    its shingles that also occur in some earlier document. Earlier documents count whether or not
    they are dropped themselves, which errs towards dropping."""
    sizes = np.array([len(a) for a in arrays], dtype=np.int64)
    out = np.zeros(len(arrays))
    if not sizes.sum():
        return out
    h = np.concatenate(arrays)
    d = np.repeat(np.arange(len(arrays), dtype=np.int32), sizes)
    order = np.lexsort((d, h))
    h, d = h[order], d[order]
    first = np.ones(len(h), bool)
    first[1:] = h[1:] != h[:-1]
    run_start = np.maximum.accumulate(np.where(first, np.arange(len(h)), 0))
    shared = d[run_start] < d
    counts = np.bincount(d[shared], minlength=len(arrays))
    np.divide(counts, sizes, out=out, where=sizes > 0)
    return out
