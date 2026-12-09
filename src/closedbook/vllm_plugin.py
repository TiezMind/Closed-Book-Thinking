"""vLLM integration of policy masks (paper Sec. 2.3 and App. B), via a general plugin.

Enabled per process tree with DA_VLLM_HOOKS=1 and the V1 GPU model runner
(VLLM_USE_V2_MODEL_RUNNER=0, whose request state lives on the CPU). A request opts in through
SamplingParams.extra_args["da"] = {"policy_file", "policy_sha", "options", "layout", "mask"}: a
policy file of closedbook.policy_api, identified by its sha256, its options, and the layout the harness
rendered for the request.

Before each step's attention metadata is built, the worker advances one state machine per masked
request over the output tokens it already holds and asks the policy for the visible prompt spans.
The metadata builders of full-attention KV-cache groups then get a copy of the common metadata
whose block-table rows are compacted to the kept blocks (spans rounded outward to kernel blocks,
plus every block of the response) and whose seq_lens count only those blocks. Sliding-window and
GDN groups, the persistent block table, the slot mapping and the KV cache are never modified, so
prefix-cached blocks shared between requests stay intact. Prefill steps are never masked.

Per masked request the worker sums what each decode step's query read (token- and block-level)
and logs the totals as a request_done event once the request has left the batch, for the harness
to cross-check against its offline replay. A request recomputed by preemption (its generated
tokens re-prefilled, hence unmasked) is logged as recompute_unmasked. At KV-cache initialization
the worker logs the pool geometry (kv_cache event), which the harness's admission control uses.

Hybrid GDN models get large KV-manager blocks (528 tokens for Qwen3.5-4B) to match the
recurrent-state page size; full-attention groups are therefore given a small kernel block
(at most DA_KERNEL_BLOCK tokens, default 32) through vLLM's virtual block splitting, which
keeps the rounding of kept spans at the granularity the paper assumes (App. B).
"""
import inspect
import json
import logging
import os

import numpy as np
import torch

from .policy_api import check_spans, load_policy
from .protocol import kept_block_tokens, kept_blocks, span_tokens

ENABLE_ENV = "DA_VLLM_HOOKS"
LOG_DIR_ENV = "DA_VLLM_LOG_DIR"
TRACE_ENV = "DA_VLLM_TRACE"
KERNEL_BLOCK_ENV = "DA_KERNEL_BLOCK"
logger = logging.getLogger("closedbook.vllm")
_EVENTS = {}


def log_event(record):
    """Append a record to this process's event file (when DA_VLLM_LOG_DIR is set)."""
    logger.info("DA %s", record)
    log_dir = os.environ.get(LOG_DIR_ENV)
    if not log_dir:
        return
    f = _EVENTS.get(log_dir)
    if f is None:
        os.makedirs(log_dir, exist_ok=True)
        f = _EVENTS[log_dir] = open(os.path.join(log_dir, f"events.{os.getpid()}.jsonl"), "a")
    f.write(json.dumps(record) + "\n")
    f.flush()


def register():
    if os.environ.get(ENABLE_ENV) != "1":
        return
    if os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "0":
        raise RuntimeError(f"{ENABLE_ENV}=1 requires VLLM_USE_V2_MODEL_RUNNER=0")
    from vllm.v1.worker import gpu_model_runner
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    if getattr(GPUModelRunner, "_da_patched", False):
        return
    orig_prepare = gpu_model_runner.prepare_kernel_block_sizes
    max_block = int(os.environ.get(KERNEL_BLOCK_ENV, "32"))

    def prepare_kernel_block_sizes(kv_cache_config, attn_groups):
        sizes = orig_prepare(kv_cache_config, attn_groups)
        groups = kv_cache_config.kv_cache_groups
        if len(sizes) != len(groups):
            return sizes
        for gid, group in enumerate(groups):
            if is_full_attention(group.kv_cache_spec) and sizes[gid] > max_block:
                backends = [g.backend for g in attn_groups[gid]]
                sizes[gid] = _small_kernel_block(group.kv_cache_spec.block_size, backends, max_block) or sizes[gid]
        return sizes

    gpu_model_runner.prepare_kernel_block_sizes = prepare_kernel_block_sizes
    orig = GPUModelRunner._build_attention_metadata
    sig = inspect.signature(orig)

    def _build_attention_metadata(self, *args, **kwargs):
        a = sig.bind(self, *args, **kwargs)
        a.apply_defaults()
        a = a.arguments
        if a["for_cudagraph_capture"] or a["num_scheduled_tokens"] is None:
            return orig(self, *args, **kwargs)
        hook = self.__dict__.get("_da_hook")
        if hook is None:
            hook = self._da_hook = _RunnerHook(self)
        hook.plan_step(a["num_reqs"], a["num_scheduled_tokens"])
        try:
            return orig(self, *args, **kwargs)
        finally:
            hook.end_step()

    GPUModelRunner._build_attention_metadata = _build_attention_metadata
    orig_init_kv = GPUModelRunner.initialize_kv_cache

    def initialize_kv_cache(self, *args, **kwargs):
        out = orig_init_kv(self, *args, **kwargs)
        log_event(kv_cache_event(self))
        return out

    GPUModelRunner.initialize_kv_cache = initialize_kv_cache
    GPUModelRunner._da_patched = True


def kv_cache_event(runner):
    """Pool geometry: blocks, and per group its kind, block size and per-request block bound."""
    from vllm.v1.kv_cache_interface import SlidingWindowSpec, UniformTypeKVCacheSpecs

    cfg, vc = runner.kv_cache_config, runner.vllm_config
    groups = []
    for gid, group in enumerate(cfg.kv_cache_groups):
        spec = group.kv_cache_spec
        inner = next(iter(spec.kv_cache_specs.values())) if isinstance(spec, UniformTypeKVCacheSpecs) else spec
        g = {"gid": gid, "spec": type(inner).__name__, "block_size": spec.block_size, "layers": len(group.layer_names)}
        if is_full_attention(spec):
            g["kind"] = "full"
        else:
            g["kind"] = "sliding" if isinstance(inner, SlidingWindowSpec) else "other"
            g["cap_blocks"] = -(-spec.max_memory_usage_bytes(vc) // spec.page_size_bytes)
            if g["kind"] == "sliding":
                g["sliding_window"] = inner.sliding_window
        groups.append(g)
    return {"event": "kv_cache", "num_blocks": cfg.num_blocks, "groups": groups,
            "max_in_flight_tokens": vc.max_in_flight_tokens, "da_file": __file__}


def _check_config(cfg):
    from vllm.config import CUDAGraphMode

    problems = []
    if cfg.scheduler_config.async_scheduling:
        problems.append("async_scheduling must be disabled (CPU token ids must be current)")
    if cfg.compilation_config.cudagraph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE):
        problems.append("cudagraph_mode must be PIECEWISE or NONE (attention must run eagerly)")
    if not cfg.model_config.disable_cascade_attn:
        problems.append("cascade attention must be disabled")
    if cfg.speculative_config is not None:
        problems.append("speculative decoding is not supported")
    if cfg.parallel_config.use_ubatching:
        problems.append("micro-batching (DBO) is not supported")
    if problems:
        raise RuntimeError("DA vLLM hooks: " + "; ".join(problems))


def _small_kernel_block(manager_block, backends, max_block):
    from vllm.v1.attention.backend import MultipleOf

    def supported(backend, size):
        return any(
            s == size if isinstance(s, int) else isinstance(s, MultipleOf) and size % s.base == 0
            for s in backend.get_supported_kernel_block_sizes()
        )

    for size in range(max_block, 0, -1):
        if manager_block % size == 0 and all(supported(b, size) for b in backends):
            return size
    return None


def is_full_attention(spec):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, UniformTypeKVCacheSpecs

    if isinstance(spec, UniformTypeKVCacheSpecs):
        return all(is_full_attention(s) for s in spec.kv_cache_specs.values())
    return (
        isinstance(spec, FullAttentionSpec)
        and spec.sliding_window is None
        and spec.attention_chunk_size is None
    )


class _Tracker:
    def __init__(self, meta, token_bytes):
        self.policy = load_policy(meta["policy_file"], meta["policy_sha"], meta.get("options"))
        self.layout = meta["layout"]
        self.prompt_len = self.layout["prompt_len"]
        self.token_bytes = token_bytes
        self.sm = self.policy.new_state_machine(self.layout)
        self.consumed = 0
        self.tainted = False
        self.steps = self.attended = self.attended_blocks = 0

    def advance(self, output_ids):
        if len(output_ids) < self.consumed:
            self.sm = self.policy.new_state_machine(self.layout)
            self.consumed = 0
        for tok in output_ids[self.consumed :]:
            self.sm.feed(self.token_bytes[tok])
        self.consumed = len(output_ids)
        return self.sm.state

    def account(self, spans, seq_len, block_size):
        self.steps += 1
        self.attended += span_tokens(spans) + seq_len - self.prompt_len
        self.attended_blocks += kept_block_tokens(spans, seq_len, self.prompt_len, block_size)

    def totals(self):
        return {"steps": self.steps, "attended": self.attended, "attended_blocks": self.attended_blocks,
                "tainted": self.tainted}


class _RunnerHook:
    def __init__(self, runner):
        from transformers import AutoTokenizer

        from .tokens import token_bytes_table

        _check_config(runner.vllm_config)
        mc = runner.model_config
        tok = AutoTokenizer.from_pretrained(
            mc.tokenizer, revision=mc.tokenizer_revision, trust_remote_code=mc.trust_remote_code
        )
        self.token_bytes = token_bytes_table(tok, mc.get_vocab_size())
        self.runner = runner
        self.trackers = {}
        self.rows = None
        self._kept = {}
        log_dir = os.environ.get(LOG_DIR_ENV)
        self.trace = None
        if log_dir and os.environ.get(TRACE_ENV) == "1":
            os.makedirs(log_dir, exist_ok=True)
            self.trace = open(os.path.join(log_dir, f"trace.{os.getpid()}.jsonl"), "a")

        self.masked_groups = []
        for groups in runner.attn_groups:
            for group in groups:
                if is_full_attention(group.kv_cache_spec):
                    self.masked_groups.append((group.kv_cache_group_id, group.layer_names))
                    for builder in group.metadata_builders:
                        _wrap_builder(builder, self, group.kv_cache_group_id)
        sizes = {gid: runner.input_batch.block_table[gid].block_size for gid, _ in self.masked_groups}
        if len(set(sizes.values())) > 1:
            raise RuntimeError(f"DA: masked groups have different kernel block sizes {sizes}")
        self.block_size = next(iter(sizes.values()), None)
        log_event({"event": "init", "masked_groups": self.masked_groups, "kernel_block_sizes": sizes,
                   "num_kv_groups": len(runner.attn_groups)})

    def _tracker(self, req_id):
        if req_id not in self.trackers:
            params = self.runner.requests[req_id].sampling_params
            meta = (params.extra_args or {}).get("da") if params is not None else None
            self.trackers[req_id] = _Tracker(meta, self.token_bytes) if meta and meta.get("mask") else None
        return self.trackers[req_id]

    def _prune(self):
        for req_id in [r for r in self.trackers if r not in self.runner.requests]:
            tr = self.trackers.pop(req_id)
            if tr is not None:
                log_event({"event": "request_done", "req_id": req_id, **tr.totals()})

    def plan_step(self, num_reqs, num_scheduled_tokens):
        self._prune()
        ib = self.runner.input_batch
        rows = []
        for i, req_id in enumerate(ib.req_ids[:num_reqs]):
            tr = self._tracker(req_id)
            if tr is None:
                continue
            n_comp = int(ib.num_computed_tokens_cpu[i])
            q = int(num_scheduled_tokens[req_id])
            seq_len, P = n_comp + q, tr.prompt_len
            if n_comp < P or q != 1:
                if seq_len > P and not tr.tainted:
                    tr.tainted = True
                    log_event({"event": "recompute_unmasked", "req_id": req_id, "seq_len": seq_len})
                continue
            state = tr.advance(ib.token_ids_cpu[i, P:seq_len])
            spans = check_spans(tr.policy.visible_prompt_spans(state, tr.layout), P)
            tr.account(spans, seq_len, self.block_size)
            if spans != [(0, P)]:
                rows.append((i, req_id, state, spans, P, seq_len))
            elif self.trace:
                self.trace.write(json.dumps({"req_id": req_id, "seq_len": seq_len, "mode": state.mode}) + "\n")
        self.rows = rows or None

    def end_step(self):
        self.rows = None
        self._kept = {}
        if self.trace:
            self.trace.flush()

    def _kept_for(self, block_size):
        if block_size not in self._kept:
            kept = [kept_blocks(spans, seq_len, P, block_size) for (_, _, _, spans, P, seq_len) in self.rows]
            vlens = [(len(k) - 1) * block_size + (r[5] - 1) % block_size + 1 for k, r in zip(kept, self.rows)]
            self._kept[block_size] = (kept, np.asarray(vlens, dtype=np.int32))
        return self._kept[block_size]

    def compact_block_table(self, block_table, gid, block_size):
        kept, _ = self._kept_for(block_size)
        rows = np.fromiter((r[0] for r in self.rows), dtype=np.int64, count=len(self.rows))
        width = max(map(len, kept))
        cols = np.zeros((len(kept), width), dtype=np.int64)
        for j, k in enumerate(kept):
            cols[j, : len(k)] = k
        src = self.runner.input_batch.block_table[gid].get_numpy_array()
        compact = torch.from_numpy(src[rows[:, None], cols]).to(block_table.device, block_table.dtype)
        out = block_table.clone()
        out[torch.from_numpy(rows).to(block_table.device), :width] = compact
        return out

    def masked_metadata(self, cm, gid, block_size):
        kept, vlens = self._kept_for(block_size)
        rows = torch.tensor([r[0] for r in self.rows], dtype=torch.long)
        vl = torch.from_numpy(vlens)
        dev = cm.seq_lens.device
        seq_lens = cm.seq_lens.clone()
        seq_lens[rows.to(dev)] = vl.to(dev, seq_lens.dtype)

        def cpu(t, delta=0):
            if t is None:
                return None
            t = t.clone()
            t[rows] = (vl - delta).to(t.dtype)
            return t

        if self.trace:
            for (_, req_id, state, _, P, seq_len), k, v in zip(self.rows, kept, vlens):
                rec = {"req_id": req_id, "seq_len": seq_len, "mode": state.mode,
                       "chunks": list(getattr(state, "chunks", ())), "gid": gid, "block_size": block_size,
                       "kept_blocks": k, "vlen": int(v)}
                self.trace.write(json.dumps(rec) + "\n")
        return cm.replace(
            block_table_tensor=self.compact_block_table(cm.block_table_tensor, gid, block_size),
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=cpu(cm.seq_lens_cpu_upper_bound),
            _seq_lens_cpu=cpu(cm._seq_lens_cpu),
            _num_computed_tokens_cpu=cpu(cm._num_computed_tokens_cpu, delta=1),
            _num_computed_tokens_cache=None,
            _token_to_req_indices_cache=None,
        )


def _wrap_builder(builder, hook, gid):
    orig_build, orig_update = builder.build, builder.update_block_table
    block_size = builder.kv_cache_spec.block_size
    table_block_size = hook.runner.input_batch.block_table[gid].block_size
    if table_block_size != block_size:
        raise RuntimeError(f"DA: group {gid} builder block {block_size} != block table block {table_block_size}")

    def build(common_prefix_len, common_attn_metadata, *args, **kwargs):
        if hook.rows is None:
            return orig_build(common_prefix_len, common_attn_metadata, *args, **kwargs)
        return orig_build(0, hook.masked_metadata(common_attn_metadata, gid, block_size), *args, **kwargs)

    def update_block_table(metadata, blk_table, slot_mapping):
        if hook.rows is not None:
            blk_table = hook.compact_block_table(blk_table, gid, block_size)
        return orig_update(metadata, blk_table, slot_mapping)

    builder.build = build
    builder.update_block_table = update_block_table
