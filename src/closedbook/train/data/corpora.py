"""The six training corpora: pinned sources, downloads, and readers that yield cleaned documents.

A reader yields `Doc`s in file order; `Doc.origin()` pins where the document came from (repo,
revision, file, row, id) and the sha256 of its cleaned body, so a context is rebuilt by reading
the same row with the same reader and applying the recorded cut. Readers are deterministic
functions of the raw files; changing one changes body hashes, which `build rebuild` detects.
"""
import base64
import csv
import gzip
import hashlib
import html
import importlib.util
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from closedbook.llm import ROOT

from .common import RAW, read_jsonl, seeded_key, sha256, write_jsonl
from .text import PARA, fix_chars, lines_to_paragraphs, normalize, strip_gutenberg


@dataclass
class Doc:
    corpus: str
    key: str
    file: str
    row: int | None
    header: str
    body: str
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.header = fix_chars(self.header)

    def origin(self):
        c = CORPORA[self.corpus]
        return {"repo": c.repo, "revision": c.revision, "file": self.file, "row": self.row, "id": self.key,
                "body_sha256": sha256(self.body)}


@dataclass(frozen=True)
class Corpus:
    name: str
    repo: str
    revision: str
    files: tuple
    license: str
    multidoc: bool
    reader: Callable

    def path(self, name):
        return RAW / self.repo / name

    def docs(self):
        return self.reader(self)


def _dropcap(p):
    return re.sub(r"^([B-HJ-Z]) (?=[a-z])", r"\1", p)


def _gr_blocks(sec, keep_letter):
    """Heading and paragraphs of a GovReport section subtree; empty if the subtree has no text."""
    paras = [_dropcap(" ".join(fix_chars(p).split())) for p in sec["paragraphs"] if p.strip()]
    sub = [b for s in sec["subsections"] for b in _gr_blocks(s, keep_letter)]
    if not paras and not sub:
        return []
    title = " ".join(fix_chars(sec["section_title"]).split())
    return ([title] if title and (title != "Letter" or keep_letter) else []) + paras + sub


def _govreport(c):
    for fname, agency, name in (("data/crs_train.jsonl", "CRS", "Congressional Research Service"),
                                ("data/gao_train.jsonl", "GAO", "U.S. Government Accountability Office")):
        with open(c.path(fname)) as f:
            for row, line in enumerate(f):
                r = json.loads(line)
                tops = [r["reports"]] if agency == "CRS" else r["report"]
                body = PARA.join(b for top in tops for b in _gr_blocks(top, keep_letter=agency == "CRS"))
                date = (r.get("released_date") or r.get("published_date") or "")[:10]
                header = f"{' '.join(r['title'].split())} ({name}{', ' + date if date else ''})"
                yield Doc(c.name, f"{agency}_{r['id']}", fname, row, header, body, {"agency": agency, "date": date})


PG19_GCS = "https://storage.googleapis.com/deepmind-gutenberg/"
PG19_BOOKS = 640


def _pg19(c):
    meta = {r[0]: r for r in csv.reader(open(c.path("metadata.csv"), encoding="utf-8"))}
    for rec in read_jsonl(c.path("books.jsonl")):
        book = Path(rec["file"]).stem
        _, title, date, _ = meta[book]
        text = c.path(rec["file"]).read_text(encoding="utf-8")
        yield Doc(c.name, book, rec["file"], None, f"{title} ({date})", strip_gutenberg(normalize(text)),
                  {"title": title, "publication_date": date})


_REFS = re.compile(r"^#{1,6}\s*(?:[\dIVX]+\.?\s*)?(?:References|REFERENCES|Bibliography|BIBLIOGRAPHY|Literature Cited"
                   r"|Works Cited|References and Notes|Notes and References)\s*$", re.M)


def _arxiv(c):
    fname = "00000_arxiv-papers.jsonl.gz"
    with gzip.open(c.path(fname), "rt", encoding="utf-8") as f:
        for row, line in enumerate(f):
            r = json.loads(line)
            text = normalize(r["text"])
            refs = [m.start() for m in _REFS.finditer(text) if m.start() > len(text) * 0.3]
            if refs:
                text = text[: refs[-1]].rstrip()
            yield Doc(c.name, r["id"], fname, row, f"arXiv:{r['id']}", text,
                      {"license": r["metadata"].get("license"), "created": r.get("created")})


_STAR_PAGE = re.compile(r"(?<!\S)\*\d+(?!\S)[ \t]?")
_TAG = re.compile(r"<[^>]{1,200}>")


def _opinion(text):
    text = html.unescape(_TAG.sub("\n", text) if "</" in text else text)
    return lines_to_paragraphs(_STAR_PAGE.sub("", text))


def _courts(c):
    import pyarrow.parquet as pq

    fname = "part-00000-bd7b5d85-e1bd-440b-8817-95ec234884f3-c000.gz.parquet"
    pf = pq.ParquetFile(c.path(fname))
    cols = ["id", "case_name", "court_full_name", "date_filed", "precedential_status", "opinions"]
    row = 0
    for g in range(pf.num_row_groups):
        for r in pf.read_row_group(g, columns=cols).to_pylist():
            row += 1
            ops = [o for o in r["opinions"] or [] if (o["opinion_text"] or "").strip()]
            if (r["precedential_status"] != "Published" or not ops or any(o["ocr"] for o in ops)
                    or r["date_filed"] is None or r["date_filed"].year < 1950):
                continue
            date = r["date_filed"].isoformat()
            body = PARA.join(_opinion(o["opinion_text"]) for o in ops)
            yield Doc(c.name, str(r["id"]), fname, row - 1, f"{r['case_name']} ({r['court_full_name']}, {date})", body,
                      {"court": r["court_full_name"], "date": date})


SEC_ITEMS = ("1", "1A", "1B", "2", "3", "4", "5", "6", "7", "7A", "9", "9A", "9B", "10", "11", "12", "13", "14")
_SEC_TAIL = re.compile(r"(?:\n\s*(?:PART\s+[IV]+|ITEM\s+\d+[A-C]?[.:]?)\s*)+$", re.I)


def _sec10k(c):
    """Items 8 (financial statements) and 15 (exhibits) are left out: flattened tables and lists."""
    seen = set()
    for fname, row, r in ((f, i, json.loads(line)) for f in c.files for i, line in enumerate(open(c.path(f)))):
        if r["filename"] in seen or len(r["section_1"] or "") < 5000 or len(r["section_7"] or "") < 5000:
            continue
        seen.add(r["filename"])
        parts, starts, offset = [], {}, 0
        for item in SEC_ITEMS:
            t = lines_to_paragraphs(_SEC_TAIL.sub("", r[f"section_{item}"] or ""))
            if t:
                starts[item] = offset
                parts.append(t)
                offset += len(t) + len(PARA)
        header = f"Form 10-K annual report filed with the SEC in {r['year']} (CIK {r['cik']})"
        yield Doc(c.name, r["filename"], fname, row, header, PARA.join(parts),
                  {"cik": r["cik"], "year": r["year"], "item_starts": starts})


_WIKI_END = {"See also", "References", "Notes", "External links", "Further reading", "Bibliography", "Sources",
             "Citations", "Works cited", "Notes and references", "Footnotes", "Explanatory notes", "Cited sources",
             "General and cited references", "References and notes", "Selected bibliography"}


def _wiki_body(text):
    """Drop the trailing reference sections (and the category lines after them), then headings left
    dangling at the end by removed tables and galleries."""
    off = 0
    for line in text.split("\n"):
        if line.strip() in _WIKI_END and off > len(text) * 0.3:
            text = text[:off].rstrip()
            break
        off += len(line) + 1
    paras = text.split(PARA)
    while len(paras) > 1 and len(paras[-1]) < 60 and not paras[-1].rstrip().endswith(tuple('.!?)"”')):
        paras.pop()
    return PARA.join(paras)


def _wikipedia(c):
    import pyarrow.parquet as pq

    fname = "20231101.en/train-00000-of-00041.parquet"
    t = pq.read_table(c.path(fname), columns=["id", "title", "text"]).to_pydict()
    for row, (i, title, text) in enumerate(zip(t["id"], t["title"], t["text"])):
        if title.startswith("List of"):
            continue
        yield Doc(c.name, i, fname, row, title, _wiki_body(normalize(text)))


CORPORA = {c.name: c for c in [
    Corpus("govreport", "launch/gov_report", "32feeaede49fed993aef070bc4da09263fd0429a",
           ("data/crs_train.jsonl", "data/gao_train.jsonl", "README.md"), "cc-by-4.0", True, _govreport),
    Corpus("pg19", "deepmind/pg19", "4d28bd77e66947ad3835cf78ed7aaeb4dd87ad8b",
           ("data/train_files.txt", "data/validation_files.txt", "data/test_files.txt", "README.md"),
           "apache-2.0 (books: public domain, published before 1919)", False, _pg19),
    Corpus("arxiv", "common-pile/arxiv_papers", "963fe980c55b353980653f1a27c1dc0c8a2d7058",
           ("00000_arxiv-papers.jsonl.gz", "README.md"),
           "per paper: CC BY / CC BY-SA / CC0 / public domain (card: openly licensed papers only; license in each record)",
           True, _arxiv),
    Corpus("courts", "harvard-lil/cold-cases", "5d8d0d8457ef63b6463af9737da21d3badd924ad",
           ("part-00000-bd7b5d85-e1bd-440b-8817-95ec234884f3-c000.gz.parquet", "README.md"), "cc0-1.0", True, _courts),
    Corpus("sec10k", "eloukas/edgar-corpus", "7e90f0f342569b35213445f809cfaf3b91f9964f",
           ("2020/test.jsonl", "2020/validate.jsonl", "2020/train.jsonl"), "apache-2.0", False, _sec10k),
    Corpus("wikipedia", "wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
           ("20231101.en/train-00000-of-00041.parquet",), "cc-by-sa-3.0, gfdl", True, _wikipedia),
]}

# Files fetched only for the evaluation dedup set (the reproduction's data/raw has the rest).
DEDUP_DOWNLOADS = (
    ("bigai-nlco/LooGLE", "4b50b4cb9333b48b3f7ddfd307c1d13369be5d1e", ("data/shortdep_qa.jsonl",)),
    ("tau/zero_scrolls", "88ee9472ab4216eac1435da5997a6fef210a3ff8",
     ("book_sum_sort.zip", "gov_report.zip", "musique.zip", "narrative_qa.zip", "qasper.zip", "qmsum.zip",
      "squality.zip", "summ_screen_fd.zip")),
)


def _proxy_env():
    """Downloads honour http_proxy / https_proxy from the environment."""


def hf_download(repo, revision, files, workers=32):
    spec = importlib.util.spec_from_file_location("hf_parallel_download", ROOT / "scripts" / "hf_parallel_download.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.download(repo, str(RAW / repo), workers, revision, "dataset", list(files), chunk_mb=8)


def _gcs_fetch(url, dest):
    """Download a public GCS object, verify it against the md5 GCS reports, and pin its generation."""
    with urllib.request.urlopen(url, timeout=120) as r:
        data, headers = r.read(), r.headers
    md5 = next((h.split("=", 1)[1] for h in headers.get_all("x-goog-hash") or [] if h.startswith("md5=")), None)
    if md5 and base64.b64encode(hashlib.md5(data).digest()).decode() != md5:
        raise IOError(f"md5 mismatch for {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return {"url": url, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "md5": md5,
            "gcs_generation": headers.get("x-goog-generation")}


def download_pg19(c, n=PG19_BOOKS, workers=32):
    """PG-19's loading script reads the books from DeepMind's public GCS bucket; we fetch a seeded
    sample of the train split, recording each object's generation and hashes in books.jsonl."""
    meta = c.path("metadata.csv")
    if not meta.exists():
        info = _gcs_fetch(PG19_GCS + "metadata.csv", meta)
        write_jsonl(c.path("metadata.json"), [info])
    files = c.path("data/train_files.txt").read_text().split()
    picked = sorted(files, key=lambda f: seeded_key("pg19", f))[:n]
    have = {r["file"]: r for r in read_jsonl(c.path("books.jsonl"))}

    def fetch(f):
        return {"file": f, **_gcs_fetch(PG19_GCS + f, c.path(f))}

    with ThreadPoolExecutor(workers) as ex:
        got = {r["file"]: r for r in ex.map(fetch, [f for f in picked if f not in have])}
    write_jsonl(c.path("books.jsonl"), [have.get(f) or got[f] for f in picked])


def download(names=None, workers=32):
    _proxy_env()
    for name in names or CORPORA:
        c = CORPORA[name]
        hf_download(c.repo, c.revision, c.files, workers)
        if name == "pg19":
            download_pg19(c, workers=workers)
    if names is None:
        for repo, revision, files in DEDUP_DOWNLOADS:
            hf_download(repo, revision, files, workers)


def file_hashes(c):
    """repo file -> sha256 (the Hub's LFS hash where the downloader verified one)."""
    out = {}
    for f in c.files:
        ok = c.path(f + ".sha256ok")
        if ok.exists():
            out[f] = ok.read_text().strip()
        elif c.path(f).exists():
            out[f] = hashlib.sha256(c.path(f).read_bytes()).hexdigest()
    return out


def load_docs(corpus, keys):
    """{key: Doc} for the given keys of one corpus, read with the corpus reader."""
    keys, out = set(keys), {}
    for d in CORPORA[corpus].docs():
        if d.key in keys:
            out[d.key] = d
            if len(out) == len(keys):
                break
    return out
