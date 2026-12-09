"""Contexts of the train1 QA sources, written as documents/ records of the QA version.

Per corpus, a pool of long documents (for single-document contexts) and, for the multi-document
corpora, a pool of shorter documents (components), each in a seeded order, is checked against the
evaluation index (dropped above 0.5% shingle overlap) and for near-duplicates across all pools
(dropped above 20% of shingles already seen in an earlier pool document). Contexts are then built
per source with equal counts in the four length bins (a corpus's single-document shortfall in a
bin, for lack of long enough documents, moves to its multi-document source, if it has one, so the
overall spread stays even). Single documents are cut at paragraph
boundaries (PG-19 from a chapter start, ending at a chapter end where one fits; 10-K filings from
Item 1 or Item 7; the rest from the top) and used whole when their natural length falls in the bin.
Multi-document contexts join 3-8 topically similar components, each under a numbered header line.
Every context is checked against the evaluation index again. documents/ records pin each context
(origin rows, cut or component list, sha256); contexts are cached under WORK/contexts, and the
unused long documents that passed dedup become the RULER haystack pool.
"""
import hashlib
import heapq
import inspect
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import re
from collections import Counter

from closedbook import artifacts

from .common import (BINS, HELDOUT_FRACTION, MAX_TOKENS, MIN_TOKENS, QA_VERSION, SLACK, WORK, bin_of, read_jsonl,
                     seeded_key, sha256, slug, write_json, write_jsonl)
from .corpora import CORPORA, file_hashes, load_docs
from .dedup import (EVAL_THRESHOLD, INDEX_STATS, NEAR_DUP_THRESHOLD, EvalIndex, containment_in_earlier, overlaps,
                    shingles)
from .text import PARA, chapter_starts, cut, multidoc_context, paragraph_starts, single_context

SINGLE_QUOTA = 192
MULTI_QUOTA = 96
LONG_CHARS = 34_000
COMPONENT_CHARS = (2_500, 30_000)
LONG_POOL = 1_200
LONG_POOL_BY_CORPUS = {"sec10k": 2_400}  # most 10-K filings share boilerplate with evaluation filings
COMPONENT_POOL = 4_000
MULTI_DOCS = (3, 8)
MULTI_SPAN_SHARE = {"single": 0.5, "multi": 0.75}
HAYSTACK = WORK / "haystack.jsonl"
DEDUP_STATS = WORK / "dedup_stats.json"
KEPT = WORK / "kept_pools.pkl"
CHUNK = 64
_G = {}  # inherited by forked workers: lengths, evaluation index, kept documents by (corpus, key)


def single_source(corpus):
    return f"train/{corpus}"


def multi_source(corpus):
    return f"train/multidoc-{corpus}"


QA_SOURCES = [single_source(c) for c in CORPORA] + [multi_source(c) for c, s in CORPORA.items() if s.multidoc]


def documents_path(source):
    return artifacts.qa_dir(QA_VERSION) / "documents" / f"{slug(source)}.jsonl"


def contexts_path(source):
    return WORK / "contexts" / f"{slug(source)}.jsonl"


def _safe(key):
    return re.sub(r"[^A-Za-z0-9._-]", "_", key)


def _read_pool(name):
    c = CORPORA[name]
    heaps, counts = {"long": [], "short": []}, Counter()
    cap = {"long": LONG_POOL_BY_CORPUS.get(name, LONG_POOL), "short": COMPONENT_POOL}
    for d in c.docs():
        n = len(d.body)
        kind = "long" if n >= LONG_CHARS else "short" if c.multidoc and COMPONENT_CHARS[0] <= n <= COMPONENT_CHARS[1] else None
        if kind is None:
            continue
        counts[kind] += 1
        item = (-int(seeded_key("pool", name, d.key), 16), d.key, d)
        if len(heaps[kind]) < cap[kind]:
            heapq.heappush(heaps[kind], item)
        elif item[0] > heaps[kind][0][0]:
            heapq.heapreplace(heaps[kind], item)
    return name, {**{k: [d for _, _, d in sorted(h, key=lambda x: -x[0])] for k, h in heaps.items()},
                  "available": dict(counts)}


def pools():
    """Per corpus (read in parallel), the first LONG_POOL long and COMPONENT_POOL short documents in seeded order."""
    with mp.get_context("fork").Pool(len(CORPORA)) as p:
        out = dict(p.imap_unordered(_read_pool, CORPORA))
    for name in CORPORA:
        print(f"pool {name}: available {out[name]['available']}, pooled long={len(out[name]['long'])} "
              f"short={len(out[name]['short'])}", flush=True)
    return {name: out[name] for name in CORPORA}


def dedup(pool, workers=48):
    """Drop pool documents that overlap the evaluation or duplicate an earlier pool document;
    annotates survivors with d.meta["dedup"] and returns (kept pools, per-corpus statistics)."""
    order = [(name, kind, d) for name in CORPORA for kind in ("long", "short") for d in pool[name][kind]]
    res = overlaps([d.body for _, _, d in order], workers)
    clean = [i for i, (f, _) in enumerate(res) if f <= EVAL_THRESHOLD]
    cont = dict(zip(clean, containment_in_earlier([res[i][1] for i in clean])))
    kept = {name: {"long": [], "short": []} for name in CORPORA}
    stats = {name: {"available": pool[name]["available"], "pooled": Counter(), "eval_dropped": Counter(),
                    "near_dup_dropped": Counter(), "eval_overlap_max_dropped": 0.0, "eval_overlap_max_kept": 0.0,
                    "near_dup_containment_max_kept": 0.0, "top_eval_overlaps": []} for name in CORPORA}
    for i, (name, kind, d) in enumerate(order):
        f, s = res[i][0], stats[name]
        s["pooled"][kind] += 1
        s["top_eval_overlaps"].append((round(f, 5), kind, d.key))
        if f > EVAL_THRESHOLD:
            s["eval_dropped"][kind] += 1
            s["eval_overlap_max_dropped"] = max(s["eval_overlap_max_dropped"], f)
        elif cont[i] > NEAR_DUP_THRESHOLD:
            s["near_dup_dropped"][kind] += 1
        else:
            s["eval_overlap_max_kept"] = max(s["eval_overlap_max_kept"], f)
            s["near_dup_containment_max_kept"] = max(s["near_dup_containment_max_kept"], float(cont[i]))
            d.meta["dedup"] = {"eval_overlap": round(f, 6), "train_containment": round(float(cont[i]), 6)}
            kept[name][kind].append(d)
    for s in stats.values():
        s["top_eval_overlaps"] = sorted(s["top_eval_overlaps"], reverse=True)[:5]
        for k in ("pooled", "eval_dropped", "near_dup_dropped"):
            s[k] = dict(s[k])
    return kept, stats


def _bin_quota(total):
    return {k: total // len(BINS) + (k < total % len(BINS)) for k in range(len(BINS))}


def _excerpt(d, start, max_tokens, min_tokens, lengths, prefer=()):
    """(end, context, tokens) of the longest paragraph-aligned excerpt from start whose context
    (header line + excerpt) has at most max_tokens under both tokenizers; None if under min_tokens."""
    h = max(lengths.tokens(d.header + PARA).values())
    budget = max_tokens - h
    for _ in range(3):
        e = cut(d.body, start, budget, lengths, min_tokens - h, prefer)
        if e is None:
            return None
        ctx = single_context(d.header, d.body[start:e])
        tok = lengths.tokens(ctx)
        if max(tok.values()) <= max_tokens:
            return e, ctx, tok
        budget -= max(tok.values()) - max_tokens + 8
    return None


def _start(name, d, rng):
    """(start offset, alignment, chapter starts to prefer as the end) of a document's excerpt."""
    body = d.body
    if name == "pg19":
        cs = chapter_starts(body)
        ok = [s for s in cs if 0.02 * len(body) <= s <= 0.7 * len(body)]
        if ok:
            return rng.choice(ok), "chapter", cs
        ps = [s for s in paragraph_starts(body) if 0.05 * len(body) <= s <= 0.7 * len(body)]
        return (rng.choice(ps) if ps else 0), "paragraph", ()
    if name == "sec10k":
        starts = d.meta["item_starts"]
        items = ["1"] + (["7"] if "7" in starts and len(body) - starts["7"] > 40_000 else [])
        item = rng.choice(items)
        return starts[item], f"item {item}", ()
    return 0, "start", ()


def _record(source, corpus, doc_id, ctx, tok, b, origin, dedup, header=None):
    rec = {"doc_id": doc_id, "source": source, "corpus": corpus, "origin": origin}
    if header is not None:
        rec["header"] = header
    rec.update(bin=b, context_tokens=tok, chars=len(ctx), sha256=sha256(ctx), dedup=dedup)
    return rec


def _plan(key):
    """Worker: (start, alignment, preferred ends, longest excerpt up to 32K tokens) of a long
    document; the excerpt is None when the document is certainly longer, () when under 8K tokens."""
    name, d = key[0], _G["docs"][key]
    start, align, prefer = _start(name, d, random.Random(seeded_key("single", *key)))
    if len(d.body) - start > MAX_TOKENS * 6:
        return start, align, prefer, None
    got = _excerpt(d, start, MAX_TOKENS, MIN_TOKENS, _G["lengths"], prefer)
    return start, align, prefer, got if got and bin_of(got[2]) is not None else ()


def _cut(job):
    """Worker: (end, context, tokens, evaluation overlap) of a long document's context in bin k
    (the whole document when its natural length is in k), or the reason there is none."""
    key, start, prefer, k, whole = job
    d = _G["docs"][key]
    if whole:
        e, ctx, tok = whole
    else:
        lo, hi = BINS[k]
        target = random.Random(seeded_key("target", *key, k)).randrange(lo + SLACK, hi)
        got = _excerpt(d, start, target, MIN_TOKENS, _G["lengths"], prefer)
        if got is None or bin_of(got[2]) != k:
            return "bin_miss"
        e, ctx, tok = got
    f = _G["index"].overlap(shingles(ctx))
    return "context_eval_dropped" if f > EVAL_THRESHOLD else (e, ctx, tok, f)


def build_single(name, docs, pool, quota=SINGLE_QUOTA):
    """Single-document contexts, equal per bin: documents are taken in pool order, CHUNK at a time,
    each into the highest bin it can fill that still has room, so the result does not depend on
    the number of workers."""
    need = _bin_quota(quota)
    out, stats, used = [], Counter(), set()
    for i in range(0, len(docs), CHUNK):
        if not any(need.values()):
            break
        chunk = docs[i: i + CHUNK]
        room, jobs = dict(need), []
        for d, (start, align, prefer, nat) in zip(chunk, pool.map(_plan, [(name, d.key) for d in chunk])):
            if nat == ():
                stats["too_short"] += 1
                continue
            n = MAX_TOKENS if nat is None else max(nat[2].values())
            feasible = [k for k, v in room.items() if v and BINS[k][0] <= n]
            if not feasible:
                stats["bin_full"] += 1
                continue
            k = max(feasible)
            room[k] -= 1
            whole = nat if nat and nat[0] == len(d.body) and bin_of(nat[2]) == k else None
            jobs.append((d, start, align, prefer, k, whole))
        results = pool.map(_cut, [((name, d.key), s, p, k, w) for d, s, _, p, k, w in jobs])
        for (d, start, align, _, k, _), res in zip(jobs, results):
            if isinstance(res, str):
                stats[res] += 1
                continue
            e, ctx, tok, f = res
            origin = {**d.origin(), "cut": [start, e], "align": align}
            out.append((_record(single_source(name), name, f"{name}-{_safe(d.key)}", ctx, tok, k, origin,
                                {**d.meta["dedup"], "eval_overlap_context": round(f, 6)}, d.header), ctx))
            used.add(d.key)
            need[k] -= 1
    stats["unfilled"] = {k: v for k, v in need.items() if v}
    return out, used, dict(stats), need


_WORD = re.compile(r"[a-z]{3,}")
_STOP = set("""the and for with that this from which were have has been are was not but its their they also such
other more may any all can will would into than these those under upon there where when what who whom shall said
his her him she our out one two new after before about between during over only each most some very same being
""".split())


def _vectors(docs):
    """Unit tf-idf vectors of header + first 3,000 body characters, as sparse dicts."""
    tf = {d.key: Counter(w for w in _WORD.findall((d.header + " " + d.body[:3000]).lower()) if w not in _STOP)
          for d in docs}
    df = Counter(w for c in tf.values() for w in c)
    out = {}
    for key, c in tf.items():
        v = {w: (1 + math.log(x)) * math.log(len(docs) / df[w]) for w, x in c.items() if df[w] > 1}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        out[key] = {w: x / norm for w, x in v.items()}
    return out


def _cos(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(w, 0.0) for w, x in a.items())


def _ntok(key):
    """Worker: upper bound on a component's tokens in a multi-document context."""
    d = _G["docs"][key]
    return max(_G["lengths"].tokens(f"Document 8 of 8: {d.header}{PARA}{d.body}").values()) + 2


def _multi(job):
    name, keys, ntok, extra = job
    return name, build_multi(name, [_G["docs"][(name, k)] for k in keys], ntok, extra=extra)


def build_multi(name, docs, ntok, quota=MULTI_QUOTA, extra=None):
    lengths, index = _G["lengths"], _G["index"]
    need = _bin_quota(quota)
    for k, v in (extra or {}).items():
        need[k] += v
    rng = random.Random(seeded_key("multi", name))
    c = CORPORA[name]
    by_key = {d.key: d for d in docs}
    vec = _vectors(docs)
    unused = {d.key for d in docs}

    def group_for(seed, k):
        """(component order, context, tokens) of a group around seed in bin k: the most similar
        unused documents that fit a random target, each covering at least its share of what is
        still missing to the bin's lower bound; None if no such group lands in the bin."""
        lo, hi = BINS[k]
        target = rng.randrange(lo, hi)
        group, total = [seed], ntok[seed]
        for key in sorted(unused - {seed}, key=lambda x: (-_cos(vec[seed], vec[x]), x)):
            if len(group) == MULTI_DOCS[1]:
                break
            if ntok[key] >= (lo - total) / (MULTI_DOCS[1] - len(group)) and total + ntok[key] <= target:
                group.append(key)
                total += ntok[key]
        while len(group) >= MULTI_DOCS[0] and total >= lo:
            order = sorted(group, key=lambda x: seeded_key("order", name, seed, x))
            ctx = multidoc_context([(by_key[x].header, by_key[x].body) for x in order])
            tok = lengths.tokens(ctx)
            if bin_of(tok) == k:
                return order, ctx, tok
            if max(tok.values()) < hi:
                return None
            total -= ntok[group.pop()]
        return None

    out, stats = [], Counter()
    for seed in [d.key for d in docs]:
        if not any(need.values()):
            break
        if seed not in unused or ntok[seed] > BINS[-1][1] // MULTI_DOCS[0]:
            continue
        got = next((g + (k,) for k in sorted((k for k, v in need.items() if v), key=lambda k: (-need[k], -k))
                    if (g := group_for(seed, k))), None)
        if got is None:
            stats["seed_failed"] += 1
            continue
        order, ctx, tok, k = got
        f = index.overlap(shingles(ctx))
        if f > EVAL_THRESHOLD:
            stats["context_eval_dropped"] += 1
            continue
        comps = [by_key[x] for x in order]
        origin = {"repo": c.repo, "revision": c.revision, "format": "multidoc",
                  "components": [{**{k2: v for k2, v in x.origin().items() if k2 not in ("repo", "revision")},
                                  "header": x.header} for x in comps]}
        dd = {"eval_overlap": max(x.meta["dedup"]["eval_overlap"] for x in comps),
              "train_containment": max(x.meta["dedup"]["train_containment"] for x in comps),
              "eval_overlap_context": round(f, 6)}
        digest = hashlib.sha1("|".join(sorted(order)).encode()).hexdigest()[:12]
        out.append((_record(multi_source(name), name, f"multidoc-{name}-{digest}", ctx, tok, k, origin, dd), ctx))
        unused -= set(order)
        need[k] -= 1
    stats["unfilled"] = {k: v for k, v in need.items() if v}
    return out, dict(stats)


def assign(records, source):
    """Seeded per-document category (balanced within each length bin) and held-out split."""
    share = MULTI_SPAN_SHARE["multi" if "/multidoc-" in source else "single"]
    rng = random.Random(seeded_key("category", source))
    for b in range(len(BINS)):
        recs = [r for r in records if r["bin"] == b]
        n_multi = round(len(recs) * share)
        cats = ["multi-span"] * n_multi + ["single-span"] * (len(recs) - n_multi)
        rng.shuffle(cats)
        for r, cat in zip(recs, cats):
            r["category"] = cat
    order = sorted(records, key=lambda r: seeded_key("split", source, r["doc_id"]))
    held = {r["doc_id"] for r in order[: round(len(records) * HELDOUT_FRACTION)]}
    for r in records:
        r["split"] = "heldout" if r["doc_id"] in held else "train"


def _fingerprint():
    """Everything the deduplicated pools depend on: readers, text repair, dedup code and thresholds,
    pool sizes, the evaluation index and the raw files."""
    from . import corpora, dedup as dedup_module, text

    parts = [open(m.__file__).read() for m in (corpora, dedup_module, text)]
    parts += [inspect.getsource(_read_pool), inspect.getsource(dedup), INDEX_STATS.read_text(),
              repr((LONG_CHARS, COMPONENT_CHARS, LONG_POOL, sorted(LONG_POOL_BY_CORPUS.items()), COMPONENT_POOL))]
    parts += [json.dumps(file_hashes(c), sort_keys=True) for c in CORPORA.values()]
    return sha256("\0".join(parts))


def kept_pools(workers=48):
    """Deduplicated pools and their statistics, cached under WORK."""
    fp = _fingerprint()
    if KEPT.exists():
        with open(KEPT, "rb") as f:
            cached = pickle.load(f)
        if cached["fingerprint"] == fp:
            print(f"pools: reusing {KEPT}", flush=True)
            return cached["kept"], cached["stats"]
    kept, stats = dedup(pools(), workers)
    tmp = KEPT.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"fingerprint": fp, "kept": kept, "stats": stats}, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, KEPT)
    return kept, stats


def _pins(records):
    return [(r["doc_id"], r["sha256"], r["category"], r["split"]) for r in records]


def _write(source, items, stats, force):
    """documents/ records and cached contexts of a source. A source that already has QA may only be
    rewritten with the same contexts, categories and splits, unless forced."""
    items.sort(key=lambda x: seeded_key("order", source, x[0]["doc_id"]))
    records = [r for r, _ in items]
    assign(records, source)
    path = documents_path(source)
    if not force and artifacts.synthetic_path(source, QA_VERSION).exists() and path.exists() \
            and _pins(read_jsonl(path)) != _pins(records):
        raise RuntimeError(f"{source} already has QA for different documents; pass force to replace them")
    write_jsonl(path, records)
    write_jsonl(contexts_path(source), [{"doc_id": r["doc_id"], "sha256": r["sha256"], "context": ctx}
                                        for r, ctx in items])
    stats.setdefault("contexts", {})[source] = len(records)
    print(f"{source}: {len(records)} contexts, bins {dict(sorted(Counter(r['bin'] for r in records).items()))}",
          flush=True)


def build(lengths, workers=48, force=False):
    """Write documents/ records, the context cache, the haystack pool and dedup statistics. Single-
    document sources are written as they finish (so QA can start), multi-document ones last, since
    they take over the single-document shortfall."""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    kept, stats = kept_pools(workers)
    _G.update(lengths=lengths, index=EvalIndex(),
              docs={(name, d.key): d for name in CORPORA for kind in ("long", "short") for d in kept[name][kind]})
    used, short = {}, {}
    with mp.get_context("fork").Pool(workers) as pool:
        for name in CORPORA:
            built, used[name], stats[name]["single"], short[name] = build_single(name, kept[name]["long"], pool)
            _write(single_source(name), built, stats[name], force)
        multi = [name for name, c in CORPORA.items() if c.multidoc]
        ntok = {name: dict(zip([d.key for d in kept[name]["short"]],
                               pool.map(_ntok, [(name, d.key) for d in kept[name]["short"]], chunksize=16)))
                for name in multi}
    with mp.get_context("fork").Pool(len(multi)) as pool:
        jobs = [(name, [d.key for d in kept[name]["short"]], ntok[name], short[name]) for name in multi]
        for name, (built, s) in pool.imap(_multi, jobs):
            stats[name]["multi"] = s
            _write(multi_source(name), built, stats[name], force)
    haystack = []
    for name in CORPORA:
        print(f"{name}: {stats[name]}", flush=True)
        haystack += [{"corpus": name, "key": d.key, "file": d.file, "row": d.row, "body_sha256": sha256(d.body),
                      "dedup": d.meta["dedup"], "body": d.body} for d in kept[name]["long"] if d.key not in used[name]]
    write_jsonl(HAYSTACK, haystack)
    write_json(DEDUP_STATS, {"eval_threshold": EVAL_THRESHOLD, "near_dup_threshold": NEAR_DUP_THRESHOLD,
                             "corpora": stats})
    return stats


def load_documents(source):
    return read_jsonl(documents_path(source))


def load_contexts(source):
    """doc_id -> context from the cache, checked against the documents/ record hashes."""
    want = {r["doc_id"]: r["sha256"] for r in load_documents(source)}
    out = {}
    for r in read_jsonl(contexts_path(source)):
        if want.get(r["doc_id"]) != sha256(r["context"]):
            raise RuntimeError(f"{source} {r['doc_id']}: cached context does not match documents/")
        out[r["doc_id"]] = r["context"]
    return out


def materialize(rec, docs):
    """The context of a QA-source documents/ record, from raw documents {(corpus, key): Doc}."""
    o = rec["origin"]

    def doc(key, body_sha):
        d = docs[(rec["corpus"], key)]
        if sha256(d.body) != body_sha:
            raise RuntimeError(f"{rec['doc_id']}: body of {rec['corpus']}/{key} changed (reader or raw file)")
        return d

    if "components" in o:
        return multidoc_context([(d.header, d.body) for d in (doc(c["id"], c["body_sha256"]) for c in o["components"])])
    d = doc(o["id"], o["body_sha256"])
    s, e = o["cut"]
    return single_context(d.header, d.body[s:e])


def needed_keys(records):
    """{corpus: keys} of the raw documents that records (QA or RULER) are built from."""
    out = {}
    for r in records:
        o = r["origin"]
        for c in o.get("components") or o.get("haystack") or [o]:
            out.setdefault(c.get("corpus", r.get("corpus")), set()).add(c["id"])
    return out


def _load(job):
    corpus, keys = job
    return corpus, load_docs(corpus, keys)


def load_needed(records):
    """{(corpus, key): Doc} of the raw documents records are built from, corpora read in parallel."""
    need = needed_keys(records)
    docs = {}
    with mp.get_context("fork").Pool(max(1, len(need))) as p:
        for corpus, got in p.imap_unordered(_load, need.items()):
            docs.update({(corpus, k): d for k, d in got.items()})
    return docs
