"""Tokenizer-aware semantic segmenter (paper Sec. 2.2 and App. F).

Segments are real substrings of the context that partition it losslessly. Only units above
the hard cap are split, at the coarsest boundary they contain; adjacent units are packed
greedily up to the target size.
"""
import bisect
import re

EMPTY_CONTEXT = "<empty_context>"
TARGET_TOKENS = 2048
CAP_TOKENS = 2560

# Coarse to fine. A cut lands at the end of a match, so delimiters stay with the left unit.
BOUNDARIES = (
    re.compile(r"\n[^\S\n]*\n\s*"),  # blank-line paragraph breaks
    re.compile(r"\n\s*"),  # single newlines
    re.compile(r"[.!?]\s+"),  # sentence ends
    re.compile(r"[;:,]\s+"),  # clause ends
    re.compile(r"\s+"),  # whitespace between words
)


class _TokenCounter:
    def __init__(self, text, tokenizer):
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        self.starts = [s for s, _ in enc["offset_mapping"]]

    def __call__(self, a, b):
        return bisect.bisect_left(self.starts, b) - bisect.bisect_left(self.starts, a)


def _units(text, a, b, pattern):
    cuts = [m.end() for m in pattern.finditer(text, a, b) if a < m.end() < b]
    bounds = [a] + cuts + [b]
    units = []
    for lo, hi in zip(bounds, bounds[1:]):
        if units and not text[units[-1][0] : units[-1][1]].strip():
            units[-1] = (units[-1][0], hi)  # leading whitespace joins the next unit
        else:
            units.append((lo, hi))
    return units


def segment(text, tokenizer, target=TARGET_TOKENS, cap=CAP_TOKENS):
    """Split `text` into segments; returns the list of segment strings (numbered 1..N)."""
    if not text.strip():
        return [EMPTY_CONTEXT]
    count = _TokenCounter(text, tokenizer)

    def split(a, b, level):
        if count(a, b) <= cap:
            return [(a, b)]
        while level < len(BOUNDARIES):
            units = _units(text, a, b, BOUNDARIES[level])
            if len(units) > 1:
                break
            level += 1
        else:
            return [(a, b)]  # whitespace-free run: atomic, over-cap segment
        out, cur = [], None
        for lo, hi in units:
            if count(lo, hi) > cap:
                if cur:
                    out.append(cur)
                    cur = None
                out.extend(split(lo, hi, level + 1))
            elif cur and count(cur[0], hi) <= target:
                cur = (cur[0], hi)
            else:
                if cur:
                    out.append(cur)
                cur = (lo, hi)
        if cur:
            out.append(cur)
        return out

    return [text[a:b] for a, b in split(0, len(text), 0)]
