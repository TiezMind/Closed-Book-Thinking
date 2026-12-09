"""Versions, paths, length bins and small I/O helpers of the training-data build."""
import hashlib
import json
import os
from pathlib import Path

from closedbook.llm import ROOT

VERSION = "train1"
QA_VERSION = "doubao-seed-2.1-pro-train1"
BACKEND = "doubao-seed-2.1-pro"
SEED = 0
RAW = ROOT / "data" / "raw_train"
WORK = RAW / "work"  # context cache, dedup index, haystack pool: derived, rebuildable, git-ignored
SAMPLES_DIR = ROOT / "data" / "samples" / VERSION
SPLIT_MANIFEST = ROOT / "data" / "splits" / f"{VERSION}.json"

K = 1024
MIN_TOKENS, MAX_TOKENS = 8 * K, 32 * K
BINS = ((8 * K, 12 * K), (12 * K, 16 * K), (16 * K, 24 * K), (24 * K, 32 * K))
SLACK = 512  # target lengths start this far above a bin's lower bound, so a paragraph-aligned cut lands in it
HELDOUT_FRACTION = 0.05


def bin_of(tokens):
    """Length bin of a context's per-tokenizer counts, binned by the larger count; None unless the
    context has 8K-32K tokens under every tokenizer."""
    lo, hi = min(tokens.values()), max(tokens.values())
    if lo < MIN_TOKENS or hi > MAX_TOKENS:
        return None
    return next(i for i, (_, b) in enumerate(BINS) if hi < b or i == len(BINS) - 1)


def seeded_key(*parts):
    """Deterministic sort key: orders a pool independently of how it was read."""
    return hashlib.sha256(":".join(map(str, (SEED, *parts))).encode()).hexdigest()


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def slug(source):
    return source.replace("/", "__")


def read_jsonl(path):
    """Records of a JSONL file; a trailing partial line (a writer mid-append) is ignored."""
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with open(path) as f:
        for line in f:
            if not line.endswith("\n"):
                break
            out.append(json.loads(line))
    return out


def write_jsonl(path, records):
    """Atomic rewrite, so concurrent readers see either the old or the new file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return path


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return path


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


class Lengths:
    """Token counts under both loop tokenizers (closedbook.dev.Lengths) plus offsets under Gemma-4, whose
    counts are the larger ones on English text, for locating cut points."""

    def __init__(self):
        from closedbook.dev import Lengths as _Lengths

        self._lengths = _Lengths()

    def tokens(self, text):
        return self._lengths.tokens(text)

    def offsets(self, text):
        tok = self._lengths.filters["gemma4"].tokenizer
        return tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
