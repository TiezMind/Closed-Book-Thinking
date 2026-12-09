from pathlib import Path

import numpy as np
import pytest

from closedbook.accounting import replay_policy
from closedbook.policy_api import load_policy
from closedbook.train.mask import DASpec, da_mask_mod, pack, reference_response_rows, replay_spec, sliding_mask_mod, step_reads

torch = pytest.importorskip("torch")

POLICY_FILE = Path(__file__).resolve().parents[1] / "policies" / "da_v2.py"
BYTES = [bytes([i]) for i in range(256)]
RESPONSE = ('<global>\nplan</global>\n<focus magic_chunks="2">look</focus>\n<local>note</local>\n'
            '<focus magic_chunks="1,3">x</focus><focus magic_chunks="9">bad</focus>\n<answer>42</answer>')
VARIANTS = [{}, {"global_view": "landmark", "landmark_tokens": 24}, {"global_view": "tail"}]


def layout(prompt_len=333, chunks=((40, 130), (130, 207), (207, 300)), sealed=False):
    spans = {f"chunk:{k}": list(s) for k, s in enumerate(chunks, 1)}
    spans["tail"] = [chunks[-1][1], prompt_len]
    if sealed:
        spans["head"] = [0, chunks[0][0]]
    return {"prompt_len": prompt_len, "spans": spans, "info": {"num_chunks": len(chunks)},
            "content": [list(c) for c in chunks], "question_start": 0 if sealed else chunks[-1][1]}


LAYOUTS = [layout(), layout(310, ((70, 150), (150, 240), (240, 302)), sealed=True)]


def ids(text=RESPONSE):
    return list(text.encode("latin-1"))


def cases():
    return [(o, lay, bs) for o in VARIANTS for lay in LAYOUTS for bs in (16, 32)]


@pytest.mark.parametrize("options,lay,block_size", cases())
def test_step_reads_match_harness_accounting(options, lay, block_size):
    policy, out = load_policy(POLICY_FILE, options=options), ids()
    spec = replay_spec(policy, lay, out, BYTES, block_size)
    reads = step_reads(spec)
    assert len(reads) == len(out) and reads[0] == lay["prompt_len"]
    ref = replay_policy(policy, out, BYTES, lay, block_size)
    assert int(reads.sum()) == ref["attended_block_tokens"]


NOTES_FILE = Path(__file__).resolve().parents[1] / "policies" / "notes_tags_basic.py"
NOTES = "<notes>\nAda, 1843\n</notes>\nSo the year is 1843.\n<notes>\nmore\n</notes>\n<answer>1843</answer>"


@pytest.mark.parametrize("block_size", (16, 32))
def test_notes_first_mask_hides_the_context_after_the_notes(block_size):
    """The frozen loop policy through the same replay: every step's reads equal the harness's, and
    the rows between the notes blocks see no context token."""
    lay = {"prompt_len": 333, "spans": {"~context": [40, 300]}, "content": [[40, 300]], "question_start": 300}
    policy, out = load_policy(NOTES_FILE), ids(NOTES)
    spec = replay_spec(policy, lay, out, BYTES, block_size)
    reads = step_reads(spec)
    ref = replay_policy(policy, out, BYTES, lay, block_size)
    assert int(reads.sum()) == ref["attended_block_tokens"]
    assert ref["policy_stats"] == {"note_blocks": 2, "hidden_at": NOTES.index("</notes>") + len("</notes>")}
    h = ref["policy_stats"]["hidden_at"]  # the first step run hidden
    assert reads[h - 1] >= 333 and reads[h] <= 333 - 260 + h + 2 * block_size


def test_spec_json_roundtrip_and_modes_switch():
    spec = replay_spec(load_policy(POLICY_FILE), layout(), ids(), BYTES, 16)
    assert DASpec.from_json(spec.to_json()) == spec
    assert len(spec.starts) >= 5 and spec.starts[0] == 0


@pytest.mark.parametrize("options,lay,block_size", cases())
def test_mask_rows_equal_reference(options, lay, block_size):
    policy, out = load_policy(POLICY_FILE, options=options), ids()
    P, T = lay["prompt_len"], len(out)
    spec = replay_spec(policy, lay, out, BYTES, block_size)
    p = pack([spec], [P + T], P + T, "cpu", block_size)
    got = da_mask_mod(p)(0, 0, torch.arange(P + T)[:, None], torch.arange(P + T)[None, :]).numpy()
    assert (got[:P] == np.tril(np.ones((P, P + T), dtype=bool))).all()
    ref = reference_response_rows(policy, lay, out, BYTES, block_size)
    assert (got[P : P + T - 1] == ref).all()
    assert (ref.sum(1) < np.arange(P + 1, P + T)).any()  # some rows are actually masked


def test_landmark_global_reads_less_than_full():
    out, lay = ids(), layout()
    full = step_reads(replay_spec(load_policy(POLICY_FILE), lay, out, BYTES, 16)).sum()
    landmark = step_reads(replay_spec(load_policy(POLICY_FILE, options=VARIANTS[1]), lay, out, BYTES, 16)).sum()
    assert landmark < full


def test_nomask_spec_is_causal():
    lay, out = layout(), ids()
    P, T = lay["prompt_len"], len(out)
    spec = replay_spec(load_policy(POLICY_FILE), lay, out, BYTES, 16, mask=False)
    got = da_mask_mod(pack([spec], [P + T], P + T, "cpu", 16))(0, 0, torch.arange(P + T)[:, None],
                                                               torch.arange(P + T)[None, :]).numpy()
    assert (got == np.tril(np.ones((P + T, P + T), dtype=bool))).all()


def test_packing_isolates_sequences():
    policy = load_policy(POLICY_FILE)
    lay_a, out_a = layout(), ids()
    lay_b, out_b = layout(250, ((20, 100), (100, 180), (180, 230))), ids(RESPONSE[::-1][:60] + RESPONSE)
    specs = [replay_spec(policy, lay_a, out_a, BYTES, 16), None, replay_spec(policy, lay_b, out_b, BYTES, 16)]
    lens = [lay_a["prompt_len"] + len(out_a), 77, lay_b["prompt_len"] + len(out_b)]
    total = sum(lens) + 13  # trailing padding
    p = pack(specs, lens, total, "cpu", 16)
    got = da_mask_mod(p)(0, 0, torch.arange(total)[:, None], torch.arange(total)[None, :]).numpy()
    offs = np.cumsum([0] + lens)
    for i, (spec, L) in enumerate(zip(specs, lens)):
        o = offs[i]
        block = got[o : o + L, o : o + L]
        alone = da_mask_mod(pack([spec], [L], L, "cpu", 16))(0, 0, torch.arange(L)[:, None],
                                                            torch.arange(L)[None, :]).numpy()
        assert (block == alone).all()
        assert not got[o : o + L, :o].any() and not got[o : o + L, o + L :].any()


def test_sliding_window_is_document_local():
    p = pack([None, None], [10, 12], 25, "cpu", 16)
    got = sliding_mask_mod(p, 4)(0, 0, torch.arange(25)[:, None], torch.arange(25)[None, :]).numpy()
    assert got[15].nonzero()[0].tolist() == [12, 13, 14, 15]
    assert got[10].nonzero()[0].tolist() == [10]


def test_bidirectional_modules_take_sdpa():
    from closedbook.train.mask import da_flex_attention

    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(1, 2, 16, 8, generator=g) for _ in range(3))
    encoder = torch.nn.Module()
    encoder.is_causal = False
    out, _ = da_flex_attention(encoder, q, k, v, None, scaling=0.5, is_causal=False)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=0.5).transpose(1, 2)
    torch.testing.assert_close(out, ref)
    decoder = torch.nn.Module()
    decoder.is_causal = True
    with pytest.raises(KeyError):
        da_flex_attention(decoder, q, k, v, None)


def test_compiled_mask_creation_takes_the_recompile_budget(monkeypatch):
    from torch.nn.attention.flex_attention import create_block_mask

    from closedbook.train import mask

    wrapped = []
    monkeypatch.setattr(mask, "compiled", lambda fn: wrapped.append(fn) or fn)
    p = pack([None, None], [100, 120], 256, "cpu", 16)
    masks = mask.block_masks(p, sliding_window=32, block=128, compile=True)
    assert wrapped == [create_block_mask] and set(masks) == {"full_attention", "sliding_attention"}
    wrapped.clear()
    mask.block_masks(p, sliding_window=32, block=128)
    assert wrapped == []


def test_registration_routes_transformers_flex_attention_through_the_budget():
    from transformers.integrations import flex_attention as hf_flex

    from closedbook.train import mask

    mask.register_attention()
    assert hf_flex.compile_friendly_flex_attention is mask.compile_friendly_flex_attention
    assert mask.RECOMPILE_LIMIT > 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled flex attention needs CUDA")
def test_compiled_flex_attention_outlives_dynamos_default_limit_in_a_worker_thread():
    """verl's actor methods run in Ray threads, where dynamo's per-thread config is at its defaults
    (2026-10-21 OOM): more than 8 variants per function must stay compiled there."""
    import threading

    from torch._dynamo.eval_frame import _debug_get_cache_entry_list
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    from closedbook.train import mask

    lengths, outcome = [256 + 128 * i for i in range(10)], {}

    def work():
        try:
            torch._dynamo.config.automatic_dynamic_shapes = False  # one variant per length; this thread only
            g = torch.Generator(device="cuda").manual_seed(0)
            with torch.no_grad():
                for n in lengths:
                    masks = mask.block_masks(pack([None, None], [n // 2, n - n // 2], n, "cuda", 128), 192, 128,
                                             compile=True)
                    q, k, v = (torch.randn(1, h, n, 64, device="cuda", generator=g) for h in (8, 4, 4))
                    kw = dict(block_mask=masks["sliding_attention"], enable_gqa=True, scale=0.125)
                    got = mask.compile_friendly_flex_attention(q, k, v, **kw)
                    if n in (lengths[0], lengths[-1]):
                        torch.testing.assert_close(got, flex_attention(q, k, v, **kw), rtol=1e-4, atol=1e-4)
            outcome["done"] = True
        except BaseException as error:  # noqa: BLE001 - re-raised in the test thread
            outcome["error"] = error

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    assert torch._dynamo.config.automatic_dynamic_shapes  # the thread's setting did not leak
    assert len(_debug_get_cache_entry_list(flex_attention)) >= len(lengths) > 8
    assert len(_debug_get_cache_entry_list(create_block_mask)) >= 2 * len(lengths)
