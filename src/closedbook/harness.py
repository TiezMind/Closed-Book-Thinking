"""Fixed evaluation harness for policy files (closedbook.policy_api) on the DEV and TEST splits.

`generate` runs the requested (protocol, arm, seed) runs of one model over a tier's items on one
vLLM engine; a protocol (closedbook.rules) sets the stop rule, guard, read budget or probe. An arm is a
policy file, optionally with options and without its mask ("<file>[#k=v,...][:nomask]");
"vanilla" is the reference policy file policies/vanilla.py. Outputs are keyed by what determines
them, outputs/harness/<model>/<split>/<protocol>/<arm id>/s<seed>/, where an arm id names its
file's sha256 and options, so a tier run only generates the items its run directories lack and
results are never recomputed or silently mixed.

Two engine-level guarantees the reproduction lacked:
- No request is preempted. vLLM preempts by recomputation, which re-prefills the generated tokens
  without the mask; requests are admitted only while the KV blocks reserved for all of them at full
  length (prompt + MAX_NEW_TOKENS) fit the pool vLLM allocated (the plugin's kv_cache event).
- Should a masked request be recomputed anyway (the plugin logs recompute_unmasked), its output is
  discarded and the request resubmitted.
The accounting of every masked response (closedbook.accounting.replay_policy) is cross-checked against the
totals the plugin accumulated while masking; a mismatch marks the run directories CHECK_FAILED,
which `stats` refuses to read.

Sampling is the paper's (App. D.3), not a policy's to change. Seed index s gives each request the
seed hash((s,) source, id): arms at the same s share random numbers until their distributions
differ (paired comparisons), and s = 0 is the reproduction's seed.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .data import CONTEXT_LIMIT, SOURCES, read_samples
from .llm import ROOT
from .policy_api import check_policy_source, file_sha, format_options, load_policy, parse_options
from .rules import CLOSE, DEFAULT_EXIT, REFERENCE_ARM, THINK, VANILLA, get_protocol, replay_guard, think_split

OUT = Path(os.environ.get("DA_HARNESS_OUT") or ROOT / "outputs" / "harness")  # an override isolates smoke runs
POLICY_STORE = OUT / "policies"
TIERS = ROOT / "configs" / "tiers.yaml"
EDITABLE = "policy.py"
MAX_NEW_TOKENS = 8192
_NAME = re.compile(r"[A-Za-z0-9._-]+")
_ENGINE_SUFFIX = re.compile(r"-[0-9a-f]{8}$")


def check_import_root(kv_event):
    """The engine workers must import the plugin from the same closedbook package as the harness
    (another install on the path would mask with different code)."""
    theirs = Path(kv_event.get("da_file", "?")).resolve().parent
    if theirs != Path(__file__).resolve().parent:
        raise SystemExit(f"engine workers imported the plugin from {theirs}, not {Path(__file__).parent}: install this repository (pip install -e .)")


def load_tiers():
    import yaml

    return yaml.safe_load(TIERS.read_text())


def seed_for(source, example_id, s):
    key = f"{source}/{example_id}" if s == 0 else f"{s}/{source}/{example_id}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")


@dataclass(frozen=True)
class Arm:
    kind: str  # "policy" or "nomask"
    policy_file: str  # the content-addressed copy under POLICY_STORE that the engine loads
    policy_sha: str
    policy_name: str
    options: tuple = ()  # sorted (key, value) pairs passed to the policy's with_options
    editable: bool = False  # the loop's policy.py: its render must be question-invariant (strict)

    @property
    def id(self):
        opts = f"#{format_options(dict(self.options))}" if self.options else ""
        return f"{self.policy_name}@{self.policy_sha[:10]}{opts}" + ("+nomask" if self.kind == "nomask" else "")

    @property
    def masked(self):
        return self.kind == "policy"

    @property
    def key(self):
        """What determines the prompt: the policy file and its options (not the mask)."""
        return self.policy_sha, self.options

    def load(self):
        return load_policy(self.policy_file, self.policy_sha, dict(self.options))


def parse_arm(spec):
    """"vanilla" (policies/vanilla.py) or "<policy file>[#key=value,...][:nomask]"."""
    if spec == "vanilla" or spec.startswith("vanilla#") or spec.startswith("vanilla:"):
        spec = VANILLA + spec[len("vanilla"):]
    rest, _, flag = spec.partition(":")
    if flag not in ("", "nomask"):
        raise ValueError(f"unknown arm flag {flag!r} in {spec!r}")
    path, _, opts = rest.partition("#")
    options = tuple(sorted(parse_options(opts).items()))
    sha = file_sha(ROOT / path if not Path(path).is_absolute() else path)
    snap = POLICY_STORE / f"{sha}.py"
    if not snap.exists():
        snap.parent.mkdir(parents=True, exist_ok=True)
        tmp = snap.with_suffix(f".{os.getpid()}.tmp")
        shutil.copyfile(ROOT / path if not Path(path).is_absolute() else path, tmp)
        os.replace(tmp, snap)
    editable = Path(path).name == EDITABLE
    if editable:
        check_policy_source(snap)
    policy = load_policy(snap, sha, dict(options))
    if not _NAME.fullmatch(policy.name):
        raise ValueError(f"policy name {policy.name!r} must match {_NAME.pattern}")
    if editable and getattr(policy, "external_retrieval", False):
        raise ValueError(f"{EDITABLE} may not use an external retriever")
    return Arm("nomask" if flag else "policy", str(snap), sha, policy.name, options, editable)


@dataclass(frozen=True)
class Model:
    path: str
    tag: str  # names the output directory
    family: str  # chat template family, which also keys DEV items' per-tokenizer lengths
    context_limit: int
    base: str  # names the TEST draws: the tag itself, or the base model of a checkpoint (see BASE_FILE)


MODEL_DIRS = [os.environ.get("DA_MODEL_CACHE", "/tmp/da_models"), str(ROOT / "models")]


def model_path(name):
    """A model directory by name: $DA_MODEL_CACHE (default /tmp/da_models; a fast local disk) first,
    then the repo's models/."""
    for d in MODEL_DIRS:
        if (Path(d) / name / "config.json").exists():
            return str(Path(d) / name)
    raise FileNotFoundError(f"model {name} not in {MODEL_DIRS}")


BASE_FILE = "da_base.json"


def model_info(model):
    """Model of a directory by name (see model_path) or a path. A trained checkpoint names its base
    model in BASE_FILE ({"base": "<model name>"}); it then takes the base's TEST draws, tokenizer
    family and context limit, and its own tokenizer must equal the base's."""
    from transformers import AutoConfig, AutoTokenizer

    from .transcript import template_family

    path = str(model) if "/" in str(model) else model_path(model)
    tok = AutoTokenizer.from_pretrained(path)
    base, base_path = Path(path).name, path
    if (Path(path) / BASE_FILE).exists():
        base = json.loads((Path(path) / BASE_FILE).read_text())["base"]
        base_path = model_path(base)
        if (Path(base_path) / BASE_FILE).exists():
            raise ValueError(f"base model {base} of {path} is itself a checkpoint")
        base_tok = AutoTokenizer.from_pretrained(base_path)
        if tok.get_vocab() != base_tok.get_vocab() or tok.chat_template != base_tok.chat_template:
            raise ValueError(f"tokenizer of {path} differs from its base {base}")
    n = AutoConfig.from_pretrained(base_path).get_text_config().max_position_embeddings
    return Model(path, Path(path).name, template_family(tok), CONTEXT_LIMIT[n], base), tok


def tier_items(tier, model, only=None):
    """(split, {source: [Example]}) of a tier for a model; DEV items over the model's context limit
    are left out (only 128K models lose any). `only`, a set of (source, id), restricts the tier to
    those items (e.g. a correction rerun of specific responses)."""
    from .dev import TAGS

    spec = load_tiers()[tier]
    split, n = spec["split"], spec.get("per_source")
    out = {}
    for source in SOURCES:
        if split == "test":
            exs = read_samples(model.base, source)
        else:
            exs = [ex for ex in read_samples(TAGS[split], source)
                   if ex.meta["context_tokens"][model.family] <= model.context_limit]
        exs = exs[: (n.get(source) if isinstance(n, dict) else n)] if n else exs
        out[source] = [ex for ex in exs if only is None or (source, ex.id) in only]
    return split, out


def read_only(path):
    """A set of (source, id) from a JSON list of [source, id] pairs (None without a path)."""
    return None if path is None else {tuple(k) for k in json.loads(Path(path).read_text())}


def run_dir(model_tag, split, protocol, arm_id, seed):
    return OUT / model_tag / split / protocol / arm_id / f"s{seed}"


def read_jsonl(path):
    path = Path(path)
    return [json.loads(line) for line in open(path)] if path.exists() else []


def git_state():
    def git(*args):
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return r.stdout if r.returncode == 0 else None

    head, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--untracked-files=no")
    if head is None or status is None:
        return {"commit": None, "dirty": None}
    return {"commit": head.strip(), "dirty": [line[3:] for line in status.splitlines() if line[3:] != EDITABLE]}


_TOK = None


def _init_render(model_path):
    global _TOK
    from transformers import AutoTokenizer

    _TOK = AutoTokenizer.from_pretrained(model_path)


def _render(job):
    import numpy as np

    from .policy_api import render_checked

    policy_file, policy_sha, options, context, question, strict = job
    ids, layout = render_checked(load_policy(policy_file, policy_sha, dict(options)), _TOK, context, question, strict)
    return np.asarray(ids, dtype=np.int32), layout


def _cdiv(a, b):
    return -(-a // b)


class Admission:
    """Admits requests while the KV blocks reserved for every admitted request at its full length
    fit the pool. Per request: full-attention groups hold cdiv(length, block) blocks, sliding-window
    groups a window's worth plus one partial block, other groups (Mamba state) their per-request cap.
    Chunked prefill transiently holds up to max_in_flight_tokens more per sliding-window group
    across all requests, which the budget sets aside once."""

    def __init__(self, kv, max_new_tokens, max_seqs, max_model_len):
        self.kv, self.max_new, self.max_seqs, self.max_len = kv, max_new_tokens, max_seqs, max_model_len
        sliding = [g for g in kv["groups"] if g["kind"] == "sliding"]
        self.budget = kv["num_blocks"] - 1 - sum(_cdiv(kv["max_in_flight_tokens"], g["block_size"]) + 1 for g in sliding)
        self.used = self.count = 0

    def reserve(self, prompt_len, max_new=None):
        n = 0
        for g in self.kv["groups"]:
            if g["kind"] == "full":
                n += _cdiv(min(prompt_len + (max_new or self.max_new), self.max_len), g["block_size"])
            elif g["kind"] == "sliding":
                n += _cdiv(g["sliding_window"] - 1, g["block_size"]) + 1
            else:
                n += g["cap_blocks"]
        return n

    def fits(self, blocks):
        return self.count < self.max_seqs and (self.count == 0 or self.used + blocks <= self.budget)

    def admit(self, blocks):
        self.used, self.count = self.used + blocks, self.count + 1

    def release(self, blocks):
        self.used, self.count = self.used - blocks, self.count - 1


class Events:
    """Incremental reader of the plugin's event files (one per engine worker process)."""

    def __init__(self, log_dir):
        self.dir, self.pos, self.records = Path(log_dir), {}, []

    def poll(self):
        new = []
        for p in sorted(self.dir.glob("events.*.jsonl")):
            with open(p, "rb") as f:
                f.seek(self.pos.get(p, 0))
                data = f.read()
            end = data.rfind(b"\n") + 1
            self.pos[p] = self.pos.get(p, 0) + end
            new += [json.loads(line) for line in data[:end].splitlines() if line.strip()]
        self.records += new
        return new

    def first(self, event):
        return next((e for e in self.records if e["event"] == event), None)

    def last(self, event):
        return next((e for e in reversed(self.records) if e["event"] == event), None)


def external_id(req_id):
    """The request id the runner chose, from the id the engine workers see (vLLM appends -<8 hex>)."""
    return _ENGINE_SUFFIX.sub("", req_id)


def reference_attended(model_tag, split, protocol, keys):
    """{(source, id): attended} of the reference arm (REFERENCE_ARM, the protocol's base, seed 0)."""
    ref = run_dir(model_tag, split, protocol.base.id, parse_arm(REFERENCE_ARM).id, 0)
    recs = read_jsonl(ref / "generations.jsonl")
    if any(r.get("accounting") != 2 for r in recs):
        raise SystemExit(f"{ref} has records without the prompt-charged accounting (accounting != 2); regenerate them")
    got = {(r["source"], r["id"]): r["attended"] for r in recs}
    lack = [k for k in keys if k not in got]
    if lack:
        raise SystemExit(f"protocol {protocol.id} needs the reference run {ref} for {len(lack)} items, e.g. {lack[0]}")
    return got


def sampling_kwargs(protocol, family):
    from .engine import SAMPLING, SAMPLING_THINKING

    kw = dict((SAMPLING_THINKING if protocol.thinking else SAMPLING)[family], max_tokens=protocol.max_tokens)
    if protocol.greedy:
        kw["temperature"] = 0.0
    return kw


END_OF_TURN = {"qwen": "<|im_end|>", "gemma4": "<turn|>"}


def harness_meta(protocol, policy, layout, tok, family, budget_tokens=None, prefix_ids=None):
    """What the harness's logits processor needs for a request (None if the protocol forces
    nothing). prefix_ids: this request's forced prefix (protocols with item_prefix)."""
    if not protocol.forces:
        return None
    if protocol.item_prefix and prefix_ids is None:
        raise ValueError(f"protocol {protocol.id} needs a forced prefix per item")

    def enc(text):
        return tok(text, add_special_tokens=False)["input_ids"] if text else []

    exit_text = getattr(policy, "exit_text", DEFAULT_EXIT)
    meta = {"protocol": protocol.id, "prompt_len": layout["prompt_len"],
            "exit_ids": enc(exit_text), "close_ids": enc(CLOSE),
            "prefix_ids": list(prefix_ids) if protocol.item_prefix else enc(protocol.prefix),
            "budget_tokens": budget_tokens,
            "eos_id": tok.convert_tokens_to_ids(END_OF_TURN[family]), "stop_ids": stop_ids(tok, family)}
    if protocol.thinking:
        meta["think"] = think_markers(family)
        meta["think_exit_ids"] = enc(meta["think"]["close"] + "\n\n" + exit_text.lstrip("\n"))
    return meta


def think_markers(family):
    open_, close, inside = THINK[family]
    return {"open": open_, "close": close, "inside": inside}


def check_thinking(protocol, policy, arm):
    """Thinking protocols run only policies that render with thinking enabled, and vice versa."""
    if bool(getattr(policy, "thinking", False)) != protocol.thinking:
        raise SystemExit(f"arm {arm.id} (thinking={getattr(policy, 'thinking', False)}) under protocol {protocol.id} "
                         f"(thinking={protocol.thinking})")


def stop_ids(tok, family):
    """Token ids that end a response in vLLM: the generation config's EOS ids, the tokenizer's
    EOS and the template's end of turn."""
    from transformers import GenerationConfig

    key = (tok.name_or_path, family)
    if key not in _STOP_IDS:
        ids = {tok.convert_tokens_to_ids(END_OF_TURN[family])}
        if tok.eos_token_id is not None:
            ids.add(tok.eos_token_id)
        try:
            eos = GenerationConfig.from_pretrained(tok.name_or_path).eos_token_id
            ids |= set(eos if isinstance(eos, list) else [eos] if eos is not None else [])
        except OSError:
            pass
        _STOP_IDS[key] = sorted(ids)
    return _STOP_IDS[key]


_STOP_IDS = {}


def continuation_stops(layout, tok, family):
    """Stop rule of a policy whose controller forces stop tokens of the template inside the
    response (e.g. a tool response turn), listed in layout info "nonstop_ids": those tokens must
    not end the request, so EOS is ignored and only the other stop ids end it (the controller
    forces one of them where the model itself would have stopped). {} for every other policy."""
    nonstop = set((layout.get("info") or {}).get("nonstop_ids") or ())
    if not nonstop:
        return {}
    keep = [i for i in stop_ids(tok, family) if i not in nonstop]
    if not keep:
        raise ValueError("every stop id is a continuation token")
    return {"ignore_eos": True, "stop_token_ids": keep}


def parse_runs(protocols, arm_specs):
    """[(Protocol, Arm)]: every protocol with every arm spec; a spec "<protocol>@<arm spec>" runs
    under that protocol only."""
    runs = []
    for spec in arm_specs:
        if "@" in spec:
            p, a = spec.split("@", 1)
            runs.append((get_protocol(p), parse_arm(a)))
        else:
            runs += [(get_protocol(p), parse_arm(spec)) for p in protocols]
    return list(dict.fromkeys(runs))


def generate(model, tier, arm_specs, seeds, protocols=("repro",), tp=2, gpu_memory_utilization=0.9,
             render_workers=32, max_num_seqs=None, only=None, items=None, prefixes=None):
    """Generate the tier's responses of every (protocol, arm, seed) run in one engine session
    (resumable: items a run already has are skipped). Runs sharing a policy share its prompts.
    For derived item sets (e.g. counterfactual contexts) pass items=(split name, {source:
    [Example]}) instead of a tier, and for item_prefix protocols prefixes={(arm id, source, id):
    token ids}."""
    from transformers import AutoConfig
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    from .accounting import replay_policy
    from .engine import make_llm
    from .tokens import token_bytes_table

    model, tok = model_info(model)
    split, items = items if items is not None else tier_items(tier, model, only)
    runs = parse_runs([protocols] if isinstance(protocols, str) else protocols, arm_specs)
    arms = list(dict.fromkeys(a for _, a in runs))
    todo = []  # (protocol, arm, seed, example)
    for protocol, arm in runs:
        for s in seeds:
            done = {(r["source"], r["id"]) for r in read_jsonl(run_dir(model.tag, split, protocol.id, arm.id, s) / "generations.jsonl")}
            todo += [(protocol, arm, s, ex) for exs in items.values() for ex in exs if (ex.source, ex.id) not in done]
    if not todo:
        print("nothing to do", flush=True)
        return None
    policies = {a.key: a.load() for a in arms}
    for protocol, arm in runs:
        check_thinking(protocol, policies[arm.key], arm)
    budget = {}  # protocol id -> {(source, id): read budget}
    for protocol in {p for p, _ in runs if p.budget is not None}:
        ref = reference_attended(model.tag, split, protocol, {(ex.source, ex.id) for p, _, _, ex in todo if p == protocol})
        budget[protocol.id] = {k: int(protocol.budget * v) for k, v in ref.items()}

    # One prompt per (policy, options, item): all protocols, the nomask arm and all seeds share it.
    def key(item):
        return item[1].key, item[3].source, item[3].id

    by_item = {(ex.source, ex.id): ex for _, _, _, ex in todo}
    files = {a.key: a.policy_file for a in arms}
    strict = {a.key for a in arms if a.editable}
    keys = sorted({key(t) for t in todo}, key=str)
    jobs = [(files[k], k[0], k[1], by_item[(s, i)].context, by_item[(s, i)].question, k in strict) for k, s, i in keys]
    t_render = time.time()
    with ProcessPoolExecutor(render_workers, initializer=_init_render, initargs=(model.path,)) as pool:
        rendered = dict(zip(keys, pool.map(_render, jobs, chunksize=1)))
    print(f"rendered {len(rendered)} prompts for {len(todo)} requests in {time.time() - t_render:.0f}s", flush=True)

    session = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
    log_dir = OUT / model.tag / "_sessions" / session
    os.environ["DA_VLLM_LOG_DIR"] = str(log_dir)
    extra = {"max_num_seqs": max_num_seqs} if max_num_seqs else {}
    if any(p.forces for p, _ in runs) or any(hasattr(p, "new_controller") for p in policies.values()):
        extra["logits_processors"] = ["closedbook.controller:ControllerLogitsProcessor"]
    t0 = time.time()
    llm = make_llm(model.path, tensor_parallel_size=tp, gpu_memory_utilization=gpu_memory_utilization,
                   scheduling_policy="priority", **extra)
    engine = llm.llm_engine
    t_ready = time.time()
    events = Events(log_dir)
    events.poll()
    kv = events.last("kv_cache")  # KV-cache initialization first runs on a small profiling pool
    check_import_root(kv)
    cfg = engine.vllm_config
    if kv["num_blocks"] != cfg.cache_config.num_gpu_blocks:
        raise SystemExit(f"plugin saw {kv['num_blocks']} KV blocks, the scheduler {cfg.cache_config.num_gpu_blocks}")
    admission = Admission(kv, max(p.max_tokens for p, _ in runs), cfg.scheduler_config.max_num_seqs,
                          cfg.model_config.max_model_len)
    print(f"engine ready in {t_ready - t0:.0f}s; KV pool {kv['num_blocks']} blocks, admission budget "
          f"{admission.budget} blocks", flush=True)
    vocab = AutoConfig.from_pretrained(model.path).get_text_config().vocab_size
    token_bytes = token_bytes_table(tok, vocab)

    # Requests sharing a prompt run one after another: a follower is submitted, ahead of the queue,
    # when the first one finishes, so it prefills from the cached prompt instead of racing it.
    groups = {}
    for t in todo:
        groups.setdefault(key(t), []).append(t)
    leaders = sorted((g[0] for g in groups.values()), key=lambda t: -len(rendered[key(t)][0]))
    queue = deque((t, 0, 0) for t in leaders)  # (item, priority, attempt); longest prompts first
    followers = {k: g[1:] for k, g in groups.items() if len(g) > 1}
    outs = {}
    for protocol, arm in runs:
        for s in seeds:
            d = run_dir(model.tag, split, protocol.id, arm.id, s)
            d.mkdir(parents=True, exist_ok=True)
            outs[(protocol.id, arm.id, s)] = open(d / "generations.jsonl", "a")
    inflight, tainted, masked, per_run = {}, set(), [], {}
    resubmits = finished = n_out = 0
    kernel_block = None

    def metas(item):
        protocol, arm, s, ex = item
        layout = rendered[key(item)][1]
        da = {"policy_file": arm.policy_file, "policy_sha": arm.policy_sha, "options": dict(arm.options),
              "layout": layout, "mask": arm.masked}
        h = harness_meta(protocol, policies[arm.key], layout, tok, model.family,
                         budget.get(protocol.id, {}).get((ex.source, ex.id)),
                         (prefixes or {}).get((arm.id, ex.source, ex.id)))
        if h and protocol.thinking:
            h["max_tokens"] = max_new(item)
        return da, h

    def max_new(item):
        """Thinking protocols cap a response at what the context window leaves after its prompt,
        so the length guard fires before the engine cuts the response off."""
        protocol = item[0]
        if not protocol.thinking:
            return protocol.max_tokens
        return min(protocol.max_tokens, cfg.model_config.max_model_len - len(rendered[key(item)][0]))

    def reserve(item):
        return admission.reserve(len(rendered[key(item)][0]), max_new(item))

    def submit(item, priority, attempt):
        protocol, arm, s, ex = item
        ids = rendered[key(item)][0]
        da, h = metas(item)
        extra_args = {"da": da, **({"harness": h} if h else {})}
        params = SamplingParams(seed=seed_for(ex.source, ex.id, s), extra_args=extra_args,
                                **{**sampling_kwargs(protocol, model.family), "max_tokens": max_new(item)},
                                **continuation_stops(da["layout"], tok, model.family))
        params.output_kind = RequestOutputKind.FINAL_ONLY
        rid = f"{protocol.id}|{arm.id}|s{s}|{ex.source}|{ex.id}#{attempt}"
        blocks = reserve(item)
        engine.add_request(rid, {"prompt_token_ids": ids.tolist()}, params, priority=priority)
        admission.admit(blocks)
        inflight[rid] = (item, attempt, blocks)

    while queue or inflight:
        while queue and admission.fits(reserve(queue[0][0])):
            submit(*queue.popleft())
        for o in engine.step():
            if not o.finished:
                continue
            item, attempt, blocks = inflight.pop(o.request_id)
            admission.release(blocks)
            protocol, arm, s, ex = item
            run = (protocol.id, arm.id, s)
            events.poll()
            if arm.masked:
                tainted |= {external_id(e["req_id"]) for e in events.records if e["event"] == "recompute_unmasked"}
                if o.request_id in tainted:
                    resubmits += 1
                    queue.appendleft((item, 0, attempt + 1))
                    continue
            if kernel_block is None:
                init = events.first("init")
                kernel_block = int(next(iter(init["kernel_block_sizes"].values()))) if init else None
            c = o.outputs[0]
            ids = list(c.token_ids)
            P = len(o.prompt_token_ids)
            layout = rendered[key(item)][1]
            rec = {"model": model.tag, "split": split, "protocol": protocol.id, "arm": arm.id, "kind": arm.kind,
                   "policy_sha": arm.policy_sha, "options": dict(arm.options), "seed": s, "source": ex.source,
                   "id": ex.id, "request_id": o.request_id, "resubmits": attempt, "prompt_tokens": P,
                   "post_context_tokens": layout["post_context_tokens"], "num_output": len(ids),
                   "finish_reason": c.finish_reason, "stop_reason": c.stop_reason, "response": c.text,
                   "kernel_block": kernel_block, "session": session}
            policy = policies[arm.key]
            rec.update(replay_policy(policy, ids, token_bytes, layout, kernel_block, mask=arm.masked))
            if protocol.thinking:
                th = think_split(think_markers(model.family), token_bytes, ids)
                rec["think"] = th
                rec["post_think"] = None if th["post_start"] is None else tok.decode(ids[th["post_start"]:], skip_special_tokens=True)
            da, h = metas(item)
            if h:
                rec["budget_tokens"] = h["budget_tokens"]
                rec.update(replay_guard(protocol, {**da, **h}, token_bytes, ids, policy))
            rec["output_ids"] = ids
            outs[run].write(json.dumps(rec, ensure_ascii=False) + "\n")
            outs[run].flush()
            if arm.masked:
                masked.append((o.request_id, run, P, rec["attended_decode"], rec["attended_block_tokens"]))
            per_run[run] = per_run.get(run, 0) + 1
            for f in followers.pop(key(item), []):
                queue.appendleft((f, -1, 0))
            finished, n_out = finished + 1, n_out + len(ids)
            if finished % 64 == 0 or not (queue or inflight):
                dt = time.time() - t_ready
                print(f"{time.strftime('%H:%M:%S')} {finished}/{len(todo)} done in {dt / 60:.1f} min; {len(inflight)} in "
                      f"flight ({admission.used}/{admission.budget} blocks reserved); {n_out / dt:.0f} output tok/s; "
                      f"{resubmits} resubmitted", flush=True)
    t_done = time.time()

    # One more engine step lets the workers notice the last requests left and log their totals.
    flush = SamplingParams(max_tokens=1)
    flush.output_kind = RequestOutputKind.FINAL_ONLY
    engine.add_request("flush", {"prompt_token_ids": rendered[keys[0]][0][:8].tolist()}, flush)
    while not any(o.finished for o in engine.step()):
        pass
    time.sleep(1)
    events.poll()
    check = _check_plugin(events, masked)
    meta = {"session": session, "tier": tier, "split": split, "model": model.tag,
            "runs": [[p.id, a.id] for p, a in runs], "seeds": list(seeds), "tp": tp, "git": git_state(), "requests": len(todo),
            "resubmits": resubmits, "engine_init_s": round(t_ready - t0, 1), "generate_s": round(t_done - t_ready, 1),
            "wall_s": round(time.time() - t_render, 1), "output_tokens": n_out,
            "prompt_tokens": int(sum(len(rendered[key(t)][0]) for t in todo)), "kv_cache": kv,
            "admission_budget": admission.budget, "plugin_check": check}
    (log_dir / "session.json").write_text(json.dumps(meta, indent=1) + "\n")
    for (protocol_id, arm_id, s), n in per_run.items():
        d = run_dir(model.tag, split, protocol_id, arm_id, s)
        with open(d / "sessions.jsonl", "a") as f:
            f.write(json.dumps({"session": session, "tier": tier, "requests": n, "session_requests": finished,
                                "gpu_minutes": round(tp * meta["wall_s"] / 60 * n / max(finished, 1), 2),
                                "git": meta["git"]}) + "\n")
        if check["mismatches"] and any(m[1] == [protocol_id, arm_id, s] for m in check["examples"]):
            (d / "CHECK_FAILED").write_text(json.dumps(check, indent=1) + "\n")
    print(json.dumps({k: meta[k] for k in ("requests", "resubmits", "engine_init_s", "generate_s", "wall_s",
                                             "prompt_tokens", "output_tokens", "plugin_check")}), flush=True)
    if check["mismatches"]:
        raise SystemExit(f"plugin accounting mismatch in {check['mismatches']} responses; see {log_dir}/session.json")
    return meta


def _check_plugin(events, masked):
    """Decode-only replay totals of masked responses against the plugin's: replay = prompt_len
    (step 0, the unmasked prefill's last query) + what the plugin summed over the decode steps."""
    done = {external_id(e["req_id"]): e for e in events.records if e["event"] == "request_done"}
    bad = []
    for rid, run, P, attended, blocks in masked:
        e = done.get(rid)
        if e is None or P + e["attended"] != attended or P + e["attended_blocks"] != blocks:
            bad.append((rid, list(run), P, attended, blocks, e and {k: e[k] for k in ("attended", "attended_blocks", "steps")}))
    return {"checked": len(masked), "mismatches": len(bad), "examples": bad[:20]}


def judged_text(gen):
    """What the judge reads of a response: under a thinking protocol only the text after the last
    thinking block ("" if the response ends inside thinking: a format failure), else all of it."""
    if "post_think" in gen:
        return gen["post_think"] or ""
    return gen["response"]


def judge(model, tier, arm_specs, seeds, protocol="repro", inputs=("full", "answer"), backend_name="judge", only=None):
    """Judge the tier's responses of each (arm, seed) with each judge input (resumable)."""
    from tqdm import tqdm

    from .dev import QA_VERSION
    from .evaluate import load_rubrics, rubric_for
    from .judge import judge as judge_one
    from .llm import append_jsonl, get_backend

    model, _ = model_info(model)
    split, items = tier_items(tier, model, only)
    version = None if split == "test" else QA_VERSION
    question, rubric = {}, {}
    for source, exs in items.items():
        stored = load_rubrics(source, version)
        for ex in exs:
            question[(source, ex.id)] = ex.question
            rubric[(source, ex.id)] = rubric_for(ex, stored)
    missing = [k for k, r in rubric.items() if not r]
    if missing:
        raise SystemExit(f"{len(missing)} items have no rubric, e.g. {missing[:3]}")
    backend = get_backend(backend_name)
    for run_protocol, arm in parse_runs([protocol], arm_specs):
        for s in seeds:
            d = run_dir(model.tag, split, run_protocol.id, arm.id, s)
            gens = {(r["source"], r["id"]): r for r in read_jsonl(d / "generations.jsonl")}
            for inp in inputs:
                path = d / f"judgments_{inp}.jsonl"
                done = {(r["source"], r["id"]) for r in read_jsonl(path)}
                todo = [gens[k] for k in rubric if k in gens and k not in done]
                if not todo:
                    continue

                def work(b, g, inp=inp):
                    k = (g["source"], g["id"])
                    v = judge_one(b, question[k], judged_text(g), rubric[k], judge_input=inp)
                    return {"source": g["source"], "id": g["id"], "judge": b.name, **v}

                with open(path, "a") as f:
                    backend.map(work, todo, tqdm(total=len(todo), desc=f"{arm.id} s{s} {inp}", mininterval=30),
                                on_result=append_jsonl(f))


def check(model, tier, arm_specs, only=None):
    """CPU-only: render every arm on the tier's items with the harness's checks (strict for policy.py)
    and print the mean prompt length, post-context tokens and prompt charge (closedbook.accounting)."""
    from .accounting import prompt_charges
    from .policy_api import render_checked

    model, tok = model_info(model)
    split, items = tier_items(tier, model, only)
    for spec in arm_specs:
        arm = parse_arm(spec)
        policy = arm.load()
        rows = []
        for exs in items.values():
            for ex in exs:
                ids, layout = render_checked(policy, tok, ex.context, ex.question, strict=arm.editable)
                rows.append((len(ids), layout["post_context_tokens"], prompt_charges(layout)["prompt_charge"]))
        n = len(rows)
        print(f"{arm.id}: {n} items of {tier} ({split}) render{' (strict)' if arm.editable else ''}; mean prompt "
              f"{sum(r[0] for r in rows) / n:.0f} tokens, post-context {sum(r[1] for r in rows) / n:.0f} tokens, "
              f"prompt charge {sum(r[2] for r in rows) / n / 1e6:.3f}M token-steps")


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m closedbook.harness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check", help="CPU-only render check and prompt-charge preview of arms")
    p.add_argument("--model", required=True)
    p.add_argument("--tier", default="smoke", choices=sorted(load_tiers()))
    p.add_argument("--arms", nargs="+", default=[EDITABLE])
    p.add_argument("--only", help="JSON list of [source, id]: restrict the tier to these items")
    for name in ("generate", "judge"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True, help="a directory under models/ or a path")
        p.add_argument("--tier", required=True, choices=sorted(load_tiers()))
        p.add_argument("--arms", nargs="+", required=True,
                       help="vanilla, a policy file, <file>#k=v,..., <file>:nomask; or <protocol>@<arm>")
        p.add_argument("--seeds", nargs="+", type=int, default=[0])
        p.add_argument("--only", help="JSON list of [source, id]: restrict the tier to these items")
        if name == "generate":
            p.add_argument("--protocol", nargs="+", default=["repro"],
                           help="evaluation protocols (closedbook.rules): repro, g1, g1-b<f>, probe; every arm runs under each")
        else:
            p.add_argument("--protocol", default="repro", help="evaluation protocol (closedbook.rules); an arm may also be <protocol>@<arm>")
        if name == "generate":
            p.add_argument("--tp", type=int, default=2)
            p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
            p.add_argument("--max-num-seqs", type=int)
        else:
            p.add_argument("--inputs", nargs="+", default=["full", "answer"])
    a = ap.parse_args(argv)
    if a.cmd == "check":
        return check(a.model, a.tier, a.arms, read_only(a.only))
    if a.cmd == "generate":
        generate(a.model, a.tier, a.arms, a.seeds, protocols=a.protocol, tp=a.tp, gpu_memory_utilization=a.gpu_memory_utilization,
                 max_num_seqs=a.max_num_seqs, only=read_only(a.only))
    else:
        judge(a.model, a.tier, a.arms, a.seeds, protocol=a.protocol, inputs=a.inputs, only=read_only(a.only))


if __name__ == "__main__":
    main()
