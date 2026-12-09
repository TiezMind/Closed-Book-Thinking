"""Text normalisation, boilerplate stripping, and paragraph-aligned cutting to token budgets.

Documents are normalised so that paragraphs are separated by exactly one blank line; every cut
starts at a paragraph start and ends at a paragraph end, so an excerpt never splits a paragraph.
"""
import bisect
import re

PARA = "\n\n"

_SPACE_BEFORE_NL = re.compile(r"[ \t\u00a0]+\n")
_BLANKS = re.compile(r"\n{3,}")


_ODD = re.compile(r"[\x80-\x9f\ue000-\uf8ff]")
_C1 = re.compile(r"[\x80-\x9f]")
_PUA = re.compile(r"[\ue000-\uf8ff]")
_UTF8_AS_LATIN1 = re.compile(r"[\xc2-\xdf][\x80-\xbf]|[\xe0-\xef][\x80-\xbf]{2}|[\xf0-\xf4][\x80-\xbf]{3}")
_SYMBOL_BULLETS = str.maketrans({"\uf0b7": "•", "\uf0a7": "•"})


def _redecode(m):
    s = m.group()
    if not _C1.search(s):
        return s
    try:
        return s.encode("latin-1").decode("utf-8")
    except UnicodeError:
        return s


def _cp1252(m):
    try:
        return m.group().encode("latin-1").decode("cp1252")
    except UnicodeError:
        return ""


def fix_chars(text):
    """Undo UTF-8 read as Latin-1 ("â\\x80\\x94" -> "—"), read the remaining C1 controls as the
    Windows-1252 characters they were ("\\x97" -> "—"), and drop private-use glyphs, except
    Symbol-font bullets, which become "•"."""
    if not _ODD.search(text):
        return text
    text = _C1.sub(_cp1252, _UTF8_AS_LATIN1.sub(_redecode, text))
    return _PUA.sub("", text.translate(_SYMBOL_BULLETS))


def normalize(text):
    text = fix_chars(text).replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACE_BEFORE_NL.sub("\n", text)
    return _BLANKS.sub(PARA, text).strip()


_TERMINAL = tuple('.!?:;"”’)]')
_PAGE_OR_RULE = re.compile(r"^(?:[-–—]?\s*\d{1,4}\s*[-–—]?|[_\-=*·•\s]{3,}|Page \d+( of \d+)?)$")


def lines_to_paragraphs(text):
    """For sources that put one paragraph per line, some of them hard-wrapped: a line that does not
    end a sentence is joined with a following line that starts in lower case or with a digit (or
    after a comma or hyphen); every other line starts a paragraph. Page numbers and rules go."""
    out, cur = [], ""
    for line in fix_chars(text).split("\n"):
        line = " ".join(line.split())
        if not line or _PAGE_OR_RULE.match(line):
            if not line and cur:
                out.append(cur)
                cur = ""
            continue
        if cur and not cur.endswith(_TERMINAL) and (line[0].islower() or line[0].isdigit() or cur.endswith((",", "-", "§"))):
            cur = cur + line if cur.endswith("-") else f"{cur} {line}"
        else:
            if cur:
                out.append(cur)
            cur = line
    if cur:
        out.append(cur)
    return PARA.join(out)


def paragraphs(text):
    return [p for p in text.split(PARA) if p.strip()]


_PG_END = re.compile(r"^.*(\*{3}\s*END OF (THE|THIS) PROJECT GUTENBERG|End of (the )?Project Gutenberg).*$", re.I | re.M)
_PG_CREDIT = re.compile(
    r"^\[?\s*(e-?text prepared by|produced by|prepared by|transcribed (from|by)|this (e-?book|e-?text|file) was produced"
    r"|this (e-?book|e-?text) is for the use of|transcriber'?s? note|scanned and proofed|html version by"
    r"|project gutenberg|note:? there is an? (html|pdf))", re.I)
_PG_TAIL = re.compile(
    r"^\[?\s*(transcriber'?s?\b|typographical errors|errata\b|the following (amendments|corrections|changes|typographical)"
    r"|obvious (typographical |printer'?s? )?errors|minor typographical)", re.I)


def strip_gutenberg(text):
    """Remove what PG-19's licence stripping leaves behind: the tail of the START marker line,
    producer credits and transcriber notes near the start, anything from an END marker on, and
    transcriber notes or errata lists in the last 15% of the book."""
    marker = text.rfind("***", 0, 2000)
    if marker >= 0:
        nl = text.find("\n", marker)
        text = text[nl + 1:] if nl >= 0 else ""
    m = _PG_END.search(text, max(0, len(text) - 20000))
    if m:
        text = text[: m.start()]
    paras = paragraphs(normalize(text))
    i = 0
    while i < min(len(paras), 12):
        if _PG_CREDIT.match(paras[i].strip()) or paras[i].strip() in ("***", "* * *", "*"):
            del paras[i]
        else:
            i += 1
    tail = next((j for j in range(int(len(paras) * 0.85), len(paras)) if _PG_TAIL.match(paras[j].strip())), None)
    if tail is not None:
        paras = paras[:tail]
    while paras and paras[-1].strip().strip("*").strip() == "":
        paras.pop()
    return PARA.join(paras)


_HEADING = re.compile(
    r"^(?:(?:CHAPTER|Chapter|BOOK|Book|PART|Part|STAVE|Stave|CANTO|Canto|LETTER|Letter|SCENE|Scene|ACT|Act"
    r"|SECTION|Section|ADVENTURE|Adventure)[ .]+(?:[IVXLCDM]+|\d+|[A-Z][A-Za-z]+)\b[^\n]{0,100}"
    r"|[IVXLCDM]{1,8}\.?)$",
    re.M,
)


def chapter_starts(text, min_gap=2000):
    """Offsets of chapter headings that start a paragraph and are followed by at least min_gap
    characters before the next heading; the gap rule skips tables of contents."""
    cands = [m.start() for m in _HEADING.finditer(text) if m.start() == 0 or text[m.start() - 2: m.start()] == PARA]
    return [s for s, nxt in zip(cands, cands[1:] + [len(text)]) if nxt - s >= min_gap]


def paragraph_starts(text):
    return [0] + [m.end() for m in re.finditer(PARA, text)]


def paragraph_ends(text, start=0, stop=None):
    """Offsets in (start, stop] at which a paragraph ends."""
    stop = len(text) if stop is None else min(stop, len(text))
    ends = [m.start() for m in re.finditer(PARA, text[start:stop])]
    ends = [start + e for e in ends if e > 0]
    if stop == len(text):
        ends.append(len(text))
    return ends


def cut(text, start, max_tokens, lengths, min_tokens=0, prefer=(), chars_per_token=8):
    """End offset e of the longest excerpt text[start:e] that ends at a paragraph end and has at
    most max_tokens tokens under every tokenizer of `lengths`, or None if that excerpt has fewer
    than min_tokens. `prefer` lists paragraph-start offsets (e.g. chapter starts) at which to end
    instead, if one leaves at least min_tokens."""
    window = text[start: start + max_tokens * chars_per_token]
    offsets = lengths.offsets(window)
    stop = start + (offsets[max_tokens][0] if len(offsets) > max_tokens else len(window))
    ends = paragraph_ends(text, start, stop)
    best = None
    for e in reversed(ends):
        n = lengths.tokens(text[start:e])
        if max(n.values()) <= max_tokens:
            best = (e, n)
            break
    if best is None or min(best[1].values()) < min_tokens:
        return None
    e = best[0]
    for p in sorted((p for p in prefer if start < p - len(PARA) < e), reverse=True):
        if min(lengths.tokens(text[start: p - len(PARA)]).values()) >= min_tokens:
            return p - len(PARA)
        break
    return e


def nearest(offsets, target):
    """The element of the sorted list `offsets` closest to target."""
    i = bisect.bisect_left(offsets, target)
    cands = offsets[max(0, i - 1): i + 1]
    return min(cands, key=lambda o: abs(o - target))


def single_context(header, excerpt):
    return f"{header}{PARA}{excerpt}"


def multidoc_context(parts):
    """parts: [(header, body)] -> one context with a numbered header line per document."""
    k = len(parts)
    return PARA.join(f"Document {i} of {k}: {h}{PARA}{b}" for i, (h, b) in enumerate(parts, 1))
