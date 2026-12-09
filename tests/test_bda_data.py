import random
import re

import numpy as np
import pytest

from closedbook.train.data import dedup, ruler
from closedbook.train.data.common import BINS, bin_of, seeded_key
from closedbook.train.data.text import cut, fix_chars, lines_to_paragraphs, multidoc_context, paragraph_ends, strip_gutenberg
from closedbook.train.data.words import NOUNS


class WordLengths:
    """Whitespace 'tokenizer' with the interface of common.Lengths."""

    def tokens(self, text):
        n = len(text.split())
        return {"qwen": n, "gemma4": n}

    def offsets(self, text):
        return [m.span() for m in re.finditer(r"\S+", text)]


class NoOverlap:
    def overlap(self, sh):
        return 0.0


def prose(rng, words):
    """Paragraphs of capitalized sentences with about `words` words."""
    paras, n = [], 0
    while n < words:
        sents = []
        for _ in range(rng.randint(3, 8)):
            w = [rng.choice(NOUNS) for _ in range(rng.randint(6, 18))]
            sents.append(" ".join(w).capitalize() + ".")
            n += len(w)
        paras.append(" ".join(sents))
    return "\n\n".join(paras)


@pytest.fixture(scope="module")
def haystack_docs():
    rng = random.Random(1)
    out = []
    for i in range(4):
        body = prose(rng, 20_000)
        out.append({"corpus": "toy", "key": f"doc{i}", "file": "toy.jsonl", "row": i, "body": body,
                    "body_sha256": ruler.sha256(body)})
    return out


def test_bin_of():
    assert bin_of({"qwen": 8 * 1024, "gemma4": 9000}) == 0
    assert bin_of({"qwen": 8191, "gemma4": 9000}) is None
    assert bin_of({"qwen": 12 * 1024, "gemma4": 12 * 1024}) == 1
    assert bin_of({"qwen": 30000, "gemma4": 32 * 1024}) == 3
    assert bin_of({"qwen": 30000, "gemma4": 32 * 1024 + 1}) is None


def test_cut_ends_at_paragraph_within_budget():
    lengths = WordLengths()
    text = "\n\n".join(" ".join(f"w{i}_{j}" for j in range(10)) for i in range(100))
    e = cut(text, 0, 255, lengths)
    assert e in paragraph_ends(text)
    assert len(text[:e].split()) == 250
    assert cut(text, 0, 255, lengths, min_tokens=300) is None
    start = text.index("w10_0")
    e = cut(text, start, 1000, lengths)
    assert text[start:e].split()[0] == "w10_0" and len(text[start:e].split()) == 900


def test_cut_prefers_chapter_end():
    lengths = WordLengths()
    paras = [" ".join(f"w{i}_{j}" for j in range(10)) for i in range(100)]
    paras[60] = "CHAPTER VII"
    text = "\n\n".join(paras)
    chapter = text.index("CHAPTER VII")
    e = cut(text, 0, 800, lengths, min_tokens=500, prefer=[chapter])
    assert e == chapter - 2
    assert cut(text, 0, 800, lengths, min_tokens=700, prefer=[chapter]) > chapter


def test_strip_gutenberg_and_unwrap():
    raw = ("The Project Gutenberg EBook of Toy, by Nobody\n\n*** START OF THIS PROJECT GUTENBERG EBOOK TOY ***\n\n"
           "Produced by Some Volunteers\n\nCHAPTER I\n\nIt was a dark night.\n\nThe end came soon.\n\n"
           "End of the Project Gutenberg EBook of Toy\n\nLicense text follows here.")
    out = strip_gutenberg(raw)
    assert out.startswith("CHAPTER I") and out.endswith("The end came soon.")
    assert "Gutenberg" not in out and "Produced by" not in out
    assert lines_to_paragraphs("The court held that\nthe statute applies.\n\n12\n\nNext para-\ngraph here.") == \
        "The court held that the statute applies.\n\nNext para-graph here."


def test_fix_chars():
    assert fix_chars("parties\x97concurred \x93quoted\x94 \x95 z\x9e") == "parties—concurred “quoted” • zž"
    assert fix_chars("cost \xe2\x80\x94 much, it\xe2\x80\x99s") == "cost — much, it’s"
    assert fix_chars("\uf0b7 item \uf8fc") == "• item "
    assert fix_chars("undefined\x81byte") == "undefinedbyte"
    plain = "café, naïve and Ã© stay as they are"
    assert fix_chars(plain) is plain or fix_chars(plain) == plain
    assert np.array_equal(dedup.shingles("w " * 5 + "a\x97b " + "x " * 20), dedup.shingles("w " * 5 + "a—b " + "x " * 20))


def test_multidoc_context_headers():
    ctx = multidoc_context([("A", "alpha"), ("B", "beta"), ("C", "gamma")])
    assert ctx == "Document 1 of 3: A\n\nalpha\n\nDocument 2 of 3: B\n\nbeta\n\nDocument 3 of 3: C\n\ngamma"


def test_document_contexts_do_not_depend_on_workers(monkeypatch):
    import multiprocessing as mp

    from closedbook.train.data import documents
    from closedbook.train.data.corpora import Doc

    rng = random.Random(2)
    clean = {"eval_overlap": 0.0, "train_containment": 0.0}
    long_docs = [Doc("govreport", f"long{i}", "toy.jsonl", i, f"Report {i}", prose(rng, rng.randint(9_000, 40_000)),
                     {"dedup": clean}) for i in range(40)]
    short_docs = [Doc("govreport", f"short{i}", "toy.jsonl", 100 + i, f"Note {i}", prose(rng, rng.randint(1_500, 7_000)),
                      {"dedup": clean}) for i in range(90)]
    monkeypatch.setattr(documents, "_G", {"lengths": WordLengths(), "index": NoOverlap(),
                                          "docs": {("govreport", d.key): d for d in long_docs + short_docs}})
    monkeypatch.setattr(documents, "CHUNK", 8)

    def run(workers):
        with mp.get_context("fork").Pool(workers) as pool:
            single, _, _, need = documents.build_single("govreport", long_docs, pool, quota=12)
            keys = [("govreport", d.key) for d in short_docs]
            ntok = dict(zip([d.key for d in short_docs], pool.map(documents._ntok, keys)))
        multi, _ = documents.build_multi("govreport", short_docs, ntok, quota=4)
        return single, multi, need

    single, multi, need = run(1)
    single3, multi3, _ = run(3)
    assert [(r["sha256"], r["bin"]) for r, _ in single + multi] == [(r["sha256"], r["bin"]) for r, _ in single3 + multi3]
    assert not any(need.values()) and len(multi) == 4
    assert sorted(r["bin"] for r, _ in single) == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    for rec, ctx in single + multi:
        assert bin_of(rec["context_tokens"]) == rec["bin"] and rec["sha256"] == ruler.sha256(ctx)


def test_shingles_and_eval_overlap(tmp_path):
    rng = random.Random(0)
    a, b = prose(rng, 2000), prose(rng, 2000)
    sa, sb = dedup.shingles(a), dedup.shingles(b)
    assert np.array_equal(sa, dedup.shingles(a.upper().replace(" ", "  ")))
    assert len(dedup.shingles("too few words here")) == 0
    np.save(tmp_path / "index.npy", sa)
    index = dedup.EvalIndex(tmp_path / "index.npy")
    assert index.overlap(sa) == 1.0
    assert index.overlap(sb) < 0.001
    half = a[: len(a) // 2]
    mixed = dedup.shingles(half + "\n\n" + b)
    assert 0.2 < index.overlap(mixed) < 0.8


def test_containment_in_earlier():
    rng = random.Random(0)
    a, b = prose(rng, 1000), prose(rng, 1000)
    arrays = [dedup.shingles(t) for t in (a, b, a, a[: len(a) // 2] + " " + b)]
    c = dedup.containment_in_earlier(arrays)
    assert c[0] == 0.0 and c[1] < 0.001 and c[2] == 1.0 and c[3] > 0.95


def test_score():
    assert ruler.score("The code is 4821345.", ["4821345"])
    assert not ruler.score("48213456", ["4821345"])
    assert ruler.score("LANTERN and Falcon", ["lantern", "falcon"])
    assert not ruler.score("lantern", ["lantern", "falcon"])
    assert not ruler.score("lantern, falcon", ["lantern"], forbidden=["falcon"])
    assert ruler.score("QXZTR, BKDLE", ["bkdle", "qxztr"], forbidden=["ABCDE"])
    assert not ruler.score("", ["x"]) and not ruler.score(None, ["x"])


@pytest.mark.parametrize("task", list(ruler.TASKS))
def test_ruler_items_deterministic_and_rebuildable(task, haystack_docs):
    lengths = WordLengths()
    k = 1
    make = lambda: ruler._item(task, 3, k, random.Random(seeded_key("ruler", task, 3)), haystack_docs, lengths,
                               NoOverlap())
    (rec, ctx), (rec2, ctx2) = make(), make()
    assert rec == rec2 and ctx == ctx2
    assert BINS[k][0] <= len(ctx.split()) < BINS[k][1] and bin_of(rec["context_tokens"]) == k
    docs = {(d["corpus"], d["key"]): type("Doc", (), {"body": d["body"]}) for d in haystack_docs}
    assert ruler.materialize(rec, docs) == ctx
    assert all(v in ctx for v in rec["expected"] + rec["forbidden"])
    assert ruler.score(rec["answer"], rec["expected"], rec["forbidden"])
    assert rec["rubric"].startswith("- The correct answer")
    offsets = [n["offset"] for n in rec["origin"]["needles"]]
    assert offsets == sorted(offsets)
    if task == "variable_tracking":
        chain = rec["ruler"]["chains"][0]["variables"]
        pos = [ctx.index(f"{v} = ") if f"Let {v} =" in ctx else ctx.index(f"variable {v} to") for v in chain]
        assert pos == sorted(pos)


def test_ruler_needles_spread_over_depths(haystack_docs):
    lengths = WordLengths()
    depths = [ruler._item("niah_single", i, 0, random.Random(seeded_key("ruler", "niah_single", i)), haystack_docs,
                          lengths, NoOverlap())[0]["origin"]["needles"][0]["depth"] for i in range(40)]
    assert min(depths) < 0.2 and max(depths) > 0.8
