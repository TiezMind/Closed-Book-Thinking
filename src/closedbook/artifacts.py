"""Versioned LLM-generated artifacts: synthetic QA and rubrics under data/qa/<qa_version>/.

A version holds the output of one generator and one prompt set per role. Records are only
appended for items that lack one, so a version can grow (e.g. rubrics for a new model's draw)
but never changes what it already holds. `da freeze` writes MANIFEST.json with, per role, the
generator backend, the models the API reported and the prompt hash, and per file the record
counts and sha256; afterwards writes into the version must match the manifest's generator and
prompt. The version directory is committed, so evaluation reproduces without the API.

Every function takes an explicit `version`; None means the configured default (DA_QA_VERSION or
configs/backends.yaml), which is the TEST version. DEV splits name their own version.
"""
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone

from .llm import ROOT, load_config

QA_ROOT = ROOT / "data" / "qa"
ROLES = {"synthetic_qa": "synthetic", "rubric": "rubrics"}


def version(v=None):
    return v or os.environ.get("DA_QA_VERSION") or load_config()["qa_version"]


def qa_dir(v=None):
    return QA_ROOT / version(v)


def _path(kind, source, v=None):
    return qa_dir(v) / kind / f"{source.replace('/', '__')}.jsonl"


def synthetic_path(source, version=None):
    return _path("synthetic", source, version)


def rubric_path(source, version=None):
    return _path("rubrics", source, version)


def prompt_sha(*templates):
    return hashlib.sha256("\x00".join(templates).encode()).hexdigest()


def check_writable(role, backend_name, prompt_hash, version=None):
    manifest = qa_dir(version) / "MANIFEST.json"
    if not manifest.exists():
        return
    spec = json.loads(manifest.read_text())["roles"].get(role)
    if spec and (spec["backend"] != backend_name or spec["prompt_sha256"] != prompt_hash):
        raise RuntimeError(f"{qa_dir(version)} holds {role} output of {spec['backend']} with prompt "
                           f"{spec['prompt_sha256'][:12]}; set a new qa_version for another generator or prompt")


def freeze(prompt_hashes, version=None, extra_kinds=()):
    """Write MANIFEST.json for a version; prompt_hashes maps role -> prompt hash. Files of
    extra_kinds (subdirectories without a generator role, e.g. documents/) are hashed as well."""
    cfg = load_config()
    root = qa_dir(version)
    out = {"version": root.name, "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "roles": {}, "files": {}}
    for role, kind in ROLES.items():
        files = sorted((root / kind).glob("*.jsonl"))
        if not files:
            continue
        backends, models = Counter(), Counter()
        for f in files:
            records = [json.loads(line) for line in open(f)]
            valid = [r for r in records if r.get("question" if kind == "synthetic" else "rubric")]
            backends.update(r["generator"] for r in valid)
            models.update(r.get("model") or "unknown" for r in valid)
            out["files"][f"{kind}/{f.name}"] = {"records": len(records), "valid": len(valid),
                                                "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
        if len(backends) != 1:
            raise RuntimeError(f"{role}: expected one generator backend, found {dict(backends)}")
        backend = next(iter(backends))
        spec = cfg["backends"].get(backend, {})
        out["roles"][role] = {"backend": backend, "endpoint": spec.get("model"), "reported_models": dict(models),
                              "prompt_sha256": prompt_hashes[role]}
    for kind in extra_kinds:
        for f in sorted((root / kind).glob("*.jsonl")):
            out["files"][f"{kind}/{f.name}"] = {"records": sum(1 for _ in open(f)),
                                                "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    path = root / "MANIFEST.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return path


def verify(version=None):
    """Raise if any file listed in the version's MANIFEST.json changed since it was frozen."""
    root = qa_dir(version)
    manifest = json.loads((root / "MANIFEST.json").read_text())
    bad = [name for name, spec in manifest["files"].items()
           if hashlib.sha256((root / name).read_bytes()).hexdigest() != spec["sha256"]]
    if bad:
        raise RuntimeError(f"{root}: files changed since freeze: {bad}")
    return manifest
