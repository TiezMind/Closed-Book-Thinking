"""Training-side DA attention: each query of a packed batch of (prompt, response) sequences sees
exactly the KV blocks the vLLM plugin let the same query read at decode time.

The visible sets are the harness's (closedbook.visible: response_spans, visible_blocks). With prompt
length P, response r_0 .. r_{T-1} and kernel block size bs:
  - rows before P are causal (the prefill is unmasked);
  - row P + j (holding r_j) produces r_{j+1} and sees causally the kept prompt blocks of
    response_spans[j + 1] plus every block from P // bs on (the blocks holding generated tokens);
    the last row produces no label and keeps its predecessor's blocks.
Only full-attention layers take this mask; sliding-window layers keep their window and linear
attention (GDN) layers are untouched.
"""
import functools
from dataclasses import dataclass

import numpy as np

from closedbook.protocol import span_tokens
from closedbook.visible import response_spans, visible_blocks


@dataclass(frozen=True)
class DASpec:
    prompt_len: int
    num_response: int
    block_size: int
    starts: tuple  # response rows where the kept prompt blocks change; starts[0] == 0
    blocks: tuple  # per segment: inclusive (lo, hi) ranges of kept prompt blocks below prompt_len // block_size

    def to_json(self):
        return {"prompt_len": self.prompt_len, "num_response": self.num_response, "block_size": self.block_size,
                "starts": list(self.starts), "blocks": [[list(r) for r in seg] for seg in self.blocks]}

    @classmethod
    def from_json(cls, d):
        return cls(d["prompt_len"], d["num_response"], d["block_size"], tuple(d["starts"]),
                   tuple(tuple(tuple(r) for r in seg) for seg in d["blocks"]))

    def segment_of_rows(self):
        """Segment index of every response row."""
        seg = np.zeros(self.num_response, dtype=np.int32)
        for k, s in enumerate(self.starts):
            seg[s:] = k
        return seg

    def kept_prompt_blocks(self):
        """Number of kept prompt blocks (below prompt_len // block_size) per segment."""
        return np.array([sum(hi - lo + 1 for lo, hi in seg) for seg in self.blocks], dtype=np.int64)


def prompt_block_ranges(spans, prompt_len, block_size):
    limit = prompt_len // block_size
    ranges = []
    for b in visible_blocks(spans, prompt_len, prompt_len, block_size):
        if b >= limit:
            break
        if ranges and b == ranges[-1][1] + 1:
            ranges[-1][1] = b
        else:
            ranges.append([b, b])
    return tuple(tuple(r) for r in ranges)


def spec_from_spans(prompt_len, row_spans, block_size):
    """DASpec whose response row j sees the prompt spans row_spans[j]."""
    starts, blocks, prev = [], [], None
    for j, spans in enumerate(row_spans):
        if spans != prev:
            prev = spans
            ranges = prompt_block_ranges(spans, prompt_len, block_size)
            if not blocks or ranges != blocks[-1]:
                starts.append(j)
                blocks.append(ranges)
    return DASpec(prompt_len, len(row_spans), block_size, tuple(starts), tuple(blocks))


def replay_spec(policy, layout, output_ids, token_bytes, block_size, mask=True, spans=None):
    """DASpec of a response generated under `policy` (mask=False: the nomask arm, causal); `spans`
    are the response's closedbook.visible.response_spans if already computed."""
    P, T = layout["prompt_len"], len(output_ids)
    if mask and spans is None:
        spans = response_spans(policy, layout, output_ids, token_bytes)
    rows = list(spans[1:]) if mask else []
    rows += [rows[-1] if rows else [(0, P)]] * (T - len(rows))
    return spec_from_spans(P, rows, block_size)


def step_reads(spec):
    """KV tokens the block-aligned kernel reads at each decode step t (producing response token t),
    per full-attention layer: step 0 is the prefill's last query (the whole prompt); step t >= 1
    runs under response row t - 1. Equals closedbook.protocol.kept_block_tokens step by step."""
    P, T, bs = spec.prompt_len, spec.num_response, spec.block_size
    if T == 0:
        return np.zeros(0, dtype=np.int64)
    n = P + np.arange(1, T, dtype=np.int64)  # tokens in the sequence at steps 1..T-1
    kept = spec.kept_prompt_blocks()[spec.segment_of_rows()[: T - 1]]
    count = kept + (n - 1) // bs - P // bs + 1
    return np.concatenate([[P], (count - 1) * bs + (n - 1) % bs + 1])


def step_attended(spans):
    """Tokens attended at each decode step t (producing r_t) under closedbook.accounting's token-level
    count: the visible prompt spans plus the t response tokens so far; spans are
    closedbook.visible.response_spans (spans[0] is the whole prompt)."""
    return np.array([span_tokens(s) + t for t, s in enumerate(spans)], dtype=np.int64)


@dataclass
class PackedDA:
    """Lookup tables of a packed batch, indexed by packed position."""

    doc: "torch.Tensor"  # sequence index, -1 for padding
    local: "torch.Tensor"  # position within the sequence
    seg: "torch.Tensor"  # global segment index of response rows, -1 for causal rows
    resp_block: "torch.Tensor"  # prompt_len // block_size of the row's sequence
    table: "torch.Tensor"  # [segments, blocks] kept prompt blocks
    block_size: int


def pack(specs, lengths, total_len, device, block_size):
    """Tables for sequences of `lengths` packed back to back into `total_len` positions; specs[i] is
    None for a plain causal sequence. A spec covers at most lengths[i] - prompt_len response rows."""
    import torch

    doc = np.full(total_len, -1, dtype=np.int32)
    local = np.zeros(total_len, dtype=np.int32)
    seg = np.full(total_len, -1, dtype=np.int32)
    resp_block = np.zeros(total_len, dtype=np.int32)
    rows, width, off = [], 1, 0
    for i, (spec, L) in enumerate(zip(specs, lengths)):
        doc[off : off + L] = i
        local[off : off + L] = np.arange(L, dtype=np.int32)
        if spec is not None:
            if spec.block_size != block_size:
                raise ValueError(f"spec block size {spec.block_size} != {block_size}")
            P = spec.prompt_len
            n = min(L - P, spec.num_response)
            if n < 0:
                raise ValueError(f"sequence {i}: length {L} shorter than its prompt {P}")
            resp_block[off : off + L] = P // block_size
            seg[off + P : off + P + n] = len(rows) + spec.segment_of_rows()[:n]
            rows += spec.blocks
            width = max(width, P // block_size)
        off += L
    if off > total_len:
        raise ValueError(f"sequences take {off} positions, more than {total_len}")
    table = np.zeros((max(len(rows), 1), width), dtype=bool)
    for k, ranges in enumerate(rows):
        for lo, hi in ranges:
            table[k, lo : hi + 1] = True
    t = lambda a: torch.from_numpy(a).to(device)  # noqa: E731
    return PackedDA(t(doc), t(local), t(seg), t(resp_block), t(table), block_size)


def da_mask_mod(p):
    bs, width = p.block_size, p.table.shape[1]

    def mask_mod(b, h, q, kv):
        kb = p.local[kv] // bs
        s = p.seg[q]
        visible = (s < 0) | (kb >= p.resp_block[q]) | p.table[s.clamp(min=0), kb.clamp(max=width - 1)]
        return (p.doc[q] == p.doc[kv]) & (q >= kv) & visible

    return mask_mod


def sliding_mask_mod(p, window):
    def mask_mod(b, h, q, kv):
        return (p.doc[q] == p.doc[kv]) & (q >= kv) & (q - kv < window)

    return mask_mod


# Compiled mask creation and flex attention specialize per mask, head layout (Gemma under SP4: 4 or
# 1 KV heads per rank), grad mode and shape; past dynamo's default of 8 variants a function runs
# eager for good, and eager flex attention materializes the whole score matrix (2026-10-21 nothink
# vanilla SP4 smoke: OOM in old_log_prob at step 2). The limit is set per compiled region: dynamo's
# config is per thread (a ContextVar), and verl's workers compile in Ray's actor threads.
RECOMPILE_LIMIT = 64


@functools.cache
def compiled(fn):
    import torch

    return torch.compile(fn, recompile_limit=RECOMPILE_LIMIT)


def compile_friendly_flex_attention(query, key, value, training=False, **kwargs):
    """transformers' compile_friendly_flex_attention (torch >= 2.7: torch.compile(flex_attention)
    without options) with RECOMPILE_LIMIT; register_attention installs it."""
    from torch.nn.attention.flex_attention import flex_attention
    from transformers.utils import is_torchdynamo_compiling

    run = flex_attention if is_torchdynamo_compiling() else compiled(flex_attention)
    return run(query, key, value, **kwargs)


def block_masks(p, sliding_window=None, block=128, compile=False):
    """{layer type: BlockMask}: "full_attention" takes the DA mask, "sliding_attention" (if the model
    has it) the document-local window. Uncompiled mask creation materializes n x n booleans; packed
    training batches need compile=True."""
    from torch.nn.attention.flex_attention import create_block_mask

    n = p.doc.shape[0]
    create = compiled(create_block_mask) if compile else create_block_mask
    make = lambda mod: create(mod, None, None, n, n, device=p.doc.device, BLOCK_SIZE=block)  # noqa: E731
    masks = {"full_attention": make(da_mask_mod(p))}
    if sliding_window:
        masks["sliding_attention"] = make(sliding_mask_mod(p, sliding_window))
    return masks


ATTN_IMPLEMENTATION = "da_flex"


def da_flex_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, sliding_window=None,
                      softcap=None, **kwargs):
    """transformers attention function: FlexAttention under the block masks passed to the model call
    as da_block_masks (see block_masks). Being unknown to transformers' mask registry, this
    implementation makes the models skip building masks of their own (attention_mask is None).
    Bidirectional encoders (a vision tower, which verl runs on a dummy image when a batch has none)
    take plain SDPA. Under verl's Ulysses SP the masks cover the global sequence: query, key and
    value ([batch, heads, local seq, dim]) are exchanged for all positions of 1/sp of the heads, and
    the output back."""
    from transformers.integrations.flex_attention import flex_attention_forward

    if not getattr(module, "is_causal", True):
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                      **kwargs)
    from verl.utils.ulysses import (gather_heads_scatter_seq, gather_seq_scatter_heads,
                                    get_ulysses_sequence_parallel_world_size)

    masks = kwargs["da_block_masks"]
    sp = get_ulysses_sequence_parallel_world_size()
    if sp > 1:
        if key.shape[1] % sp:
            raise NotImplementedError(f"{key.shape[1]} KV heads over Ulysses SP {sp}")
        query, key, value = (gather_seq_scatter_heads(x, seq_dim=2, head_dim=1) for x in (query, key, value))
    sliding = sliding_window is not None or getattr(module, "is_sliding", False)
    out, weights = flex_attention_forward(module, query, key, value,
                                          masks["sliding_attention" if sliding else "full_attention"],
                                          scaling=scaling, softcap=softcap, s_aux=kwargs.get("s_aux"),
                                          kernel_options=masks.get("kernel_options"))
    if sp > 1:
        out = gather_heads_scatter_seq(out, head_dim=2, seq_dim=1)
    return out, weights


def register_attention():
    from transformers import AttentionInterface
    from transformers.integrations import flex_attention as hf_flex

    AttentionInterface.register(ATTN_IMPLEMENTATION, da_flex_attention)
    hf_flex.compile_friendly_flex_attention = compile_friendly_flex_attention


def reference_response_rows(policy, layout, output_ids, token_bytes, block_size, mask=True):
    """Boolean mask rows of the queries that produce r_1 .. r_{T-1} (positions P .. P + T - 2) over
    the P + T positions, one closedbook.visible.visible_blocks call per query, independently of DASpec and
    the lookup tables."""
    P, T = layout["prompt_len"], len(output_ids)
    spans = response_spans(policy, layout, output_ids, token_bytes) if mask else [[(0, P)]] * T
    out = np.zeros((max(T - 1, 0), P + T), dtype=bool)
    for t in range(1, T):
        n = P + t
        for b in visible_blocks(spans[t], n, P, block_size):
            out[t - 1, b * block_size : min((b + 1) * block_size, n)] = True
    return out
