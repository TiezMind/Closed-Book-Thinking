import os
import random
import re

import pytest

from closedbook.segmenter import EMPTY_CONTEXT, segment

_TOKEN = re.compile(r"\w+|\s+|[^\w\s]")


class FakeTokenizer:
    """One token per word, per whitespace run and per punctuation character."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        return {"offset_mapping": [m.span() for m in _TOKEN.finditer(text)]}


TOK = FakeTokenizer()


def ntok(s):
    return len(_TOKEN.findall(s))


def words(n, rng, sentence_len=12):
    out = []
    for i in range(n):
        out.append(rng.choice(["alpha", "beta", "gamma", "delta"]))
        out.append(". " if (i + 1) % sentence_len == 0 else " ")
    return "".join(out).rstrip() + "."


def test_empty_and_short_contexts():
    assert segment("", TOK) == [EMPTY_CONTEXT]
    assert segment(" \n\t ", TOK) == [EMPTY_CONTEXT]
    assert segment("short text.", TOK, target=8, cap=10) == ["short text."]


def test_paragraphs_are_packed_and_never_cut_when_under_cap():
    rng = random.Random(0)
    paras = [words(40, rng) for _ in range(12)]  # ~81 tokens each
    text = "\n\n".join(paras)
    segs = segment(text, TOK, target=200, cap=250)
    assert "".join(segs) == text
    assert all(s.rstrip().endswith(".") for s in segs)
    assert all(ntok(s) <= 250 for s in segs)
    for s in segs[:-1]:
        assert s.endswith("\n\n")  # every edge lands on a paragraph break


def test_over_cap_paragraph_splits_at_sentences_then_words():
    rng = random.Random(1)
    big = words(400, rng)  # one paragraph, no newlines, ~800 tokens
    text = "intro para.\n\n" + big + "\n\nOutro."
    segs = segment(text, TOK, target=100, cap=120)
    assert "".join(segs) == text
    assert all(ntok(s) <= 120 for s in segs)
    inner = [s for s in segs if "alpha" in s or "beta" in s]
    assert all(s.endswith(". ") or s.endswith("\n\n") or s.endswith(".") for s in inner)

    no_sentences = " ".join(["word"] * 500)
    segs = segment(no_sentences, TOK, target=100, cap=120)
    assert "".join(segs) == no_sentences
    assert all(ntok(s) <= 120 for s in segs) and all(not s.startswith(" ") for s in segs[1:])


def test_whitespace_free_run_is_atomic():
    blob = "x" * 50 + "-" * 300  # 301 tokens under the fake tokenizer
    text = "head words here.\n" + blob + "\ntail words."
    segs = segment(text, TOK, target=20, cap=30)
    assert "".join(segs) == text
    assert any(blob in s for s in segs)
    over = [s for s in segs if ntok(s) > 30]
    assert len(over) == 1 and over[0].strip() == blob


def test_lossless_on_random_texts():
    rng = random.Random(2)
    alphabet = ["a", "bb", " ", "\n", "\n\n", ". ", ", ", "; ", "é", "中", "\t", "!"]
    for _ in range(50):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 3000)))
        segs = segment(text, TOK, target=60, cap=80)
        if text.strip():
            assert "".join(segs) == text
        else:
            assert segs == [EMPTY_CONTEXT]


QWEN = os.path.join(os.path.dirname(__file__), "..", "models", "Qwen3.5-4B")


@pytest.mark.skipif(not os.path.isdir(QWEN), reason="needs local Qwen3.5-4B tokenizer")
def test_real_tokenizer_caps():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(QWEN)
    rng = random.Random(3)
    text = "\n\n".join(words(rng.randint(50, 900), rng) for _ in range(40))
    segs = segment(text, tok)
    assert "".join(segs) == text
    lens = [len(tok(s, add_special_tokens=False)["input_ids"]) for s in segs]
    assert max(lens) <= 2560 + 2 and len(segs) > 1
