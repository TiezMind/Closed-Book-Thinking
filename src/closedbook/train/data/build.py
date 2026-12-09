"""Build the train1 training data, stage by stage; every stage is resumable.

    download      raw corpora and the dedup-only evaluation files (network; pinned revisions)
    dedup-index   13-word-shingle index of everything the evaluation can contain
    documents     pools, dedup, length-binned contexts -> data/qa/<version>/documents/
    qa            Doubao QA for the documents (--pilot N: first N documents per source)
    rubrics       Doubao rubrics for the QA (--follow: keep going while QA is generated)
    ruler         RULER-style synthetic tasks
    samples       data/samples/train1/*.jsonl (--batch1: first batch, READY_BATCH1)
    freeze        MANIFEST.json, data/splits/train1.json, READY_FINAL
    rebuild       re-materialize every context from the raw files and check it against its record
    status        progress of QA and rubrics
    report        counts, token lengths, failure rates and Doubao calls of the current samples
"""
import argparse
import json


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m closedbook.train.data.build", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("download")
    s.add_argument("--corpora", nargs="*", help="corpus names (default: all, plus the dedup-only files)")
    s.add_argument("--workers", type=int, default=32)
    s = sub.add_parser("dedup-index")
    s.add_argument("--workers", type=int, default=48)
    s = sub.add_parser("documents")
    s.add_argument("--workers", type=int, default=48)
    s.add_argument("--force", action="store_true", help="rebuild even though QA exists for the documents")
    s = sub.add_parser("qa")
    s.add_argument("--pilot", type=int, default=0, metavar="N")
    s.add_argument("--concurrency", type=int, default=32)
    s = sub.add_parser("rubrics")
    s.add_argument("--follow", action="store_true")
    s.add_argument("--concurrency", type=int, default=16)
    s.add_argument("--pilot", type=int, default=0, metavar="N")
    s = sub.add_parser("ruler")
    s.add_argument("--workers", type=int, default=48)
    s = sub.add_parser("samples")
    s.add_argument("--batch1", action="store_true")
    sub.add_parser("freeze")
    sub.add_parser("rebuild")
    sub.add_parser("status")
    sub.add_parser("report")
    a = p.parse_args(argv)

    if a.stage == "download":
        from .corpora import download

        download(a.corpora, a.workers)
    elif a.stage == "dedup-index":
        from .dedup import build_index

        print(json.dumps(build_index(a.workers), indent=1))
    elif a.stage == "documents":
        from .common import Lengths
        from .documents import build

        build(Lengths(), a.workers, a.force)
    elif a.stage == "qa":
        from .qa import generate_qa

        generate_qa(a.pilot, a.concurrency)
    elif a.stage == "rubrics":
        from .qa import generate_rubrics

        generate_rubrics(a.follow, a.concurrency, a.pilot)
    elif a.stage == "ruler":
        from .common import Lengths
        from .ruler import build

        build(Lengths(), a.workers)
    elif a.stage == "samples":
        from .release import write_samples

        print(json.dumps(write_samples(batch1=a.batch1), indent=1))
    elif a.stage == "freeze":
        from .release import freeze

        print(freeze())
    elif a.stage == "rebuild":
        from .release import rebuild

        print(json.dumps(rebuild(), indent=1))
    elif a.stage == "status":
        from .qa import status

        print(json.dumps(status(), indent=1))
    elif a.stage == "report":
        from .release import report

        print(json.dumps(report(), indent=1))


if __name__ == "__main__":
    main()
