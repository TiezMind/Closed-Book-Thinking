import random

import pytest

from closedbook.accounting import replay, vanilla_attended
from closedbook.protocol import (
    FOCUS,
    GLOBAL,
    LOCAL,
    DAStateMachine,
    PromptLayout,
    State,
    get_policy,
    kept_blocks,
    merge_spans,
)


def states_per_char(text, num_chunks=10):
    sm = DAStateMachine(num_chunks)
    return [sm.feed(ch.encode()) for ch in text]


def final_state(text, num_chunks=10):
    sm = DAStateMachine(num_chunks)
    sm.feed(text.encode())
    return sm


def test_transitions_fire_on_closing_bracket():
    text = 'plan <focus magic_chunks="3">val</focus> x'
    states = states_per_char(text)
    gt = text.index(">")  # closing ">" of the opening focus tag
    assert states[gt - 1] == State()
    assert states[gt] == State(FOCUS, (3,))
    close = text.index("</focus>") + len("</focus>") - 1
    assert states[close - 1] == State(FOCUS, (3,))
    assert states[close] == State()


def test_multi_chunk_focus_and_local():
    sm = final_state('<global>g</global><focus magic_chunks="5, 2,5">v')
    assert sm.state == State(FOCUS, (2, 5))
    sm.feed(b"</focus><local>")
    assert sm.state == State(LOCAL)
    sm.feed(b"r</local>")
    assert sm.state == State()


@pytest.mark.parametrize(
    "tag",
    ['<focus magic_chunks="abc">', '<focus magic_chunks="">', '<focus magic_chunks="11">',
     '<focus magic_chunks="0">', "<focus>", '<focus magic_chunks="3,">', "<focus magic_chunks=3>",
     '<focus magic_chunks="2-4">'],
)
def test_invalid_focus_stays_global_and_is_counted(tag):
    sm = final_state("x " + tag + "value</focus>", num_chunks=10)
    assert sm.state == State()
    assert len(sm.focus_attempts) == 1 and not sm.focus_attempts[0].valid


def test_lenient_but_valid_focus_syntax():
    for tag in ["<focus magic_chunks='4'>", '<focus  magic_chunks = "4" >', '<focus\nmagic_chunks="4">']:
        assert final_state(tag).state == State(FOCUS, (4,))


def test_unclosed_and_mismatched_tags():
    assert final_state('<focus magic_chunks="1">never closed').state == State(FOCUS, (1,))
    assert final_state('<focus magic_chunks="1">a</local>').state == State(FOCUS, (1,))
    assert final_state('<focus magic_chunks="1">a<local>b').state == State(LOCAL)
    assert final_state("<local>a</focus>").state == State(LOCAL)
    assert final_state("<local>a</local></local>").state == State()
    assert final_state("<answer>x</answer>").state == State()
    assert final_state('<focus magic_chunks="1" <local>').state == State(LOCAL)  # dangling "<"


def test_non_ascii_inside_and_around_tags():
    assert final_state('日本<focus magic_chunks="２">').state == State()  # full-width digit is invalid
    assert final_state('日本<focus magic_chunks="2">語').state == State(FOCUS, (2,))


def test_tags_split_across_tokens_arbitrarily():
    text = (
        '<local>plan</local>\n<global>chunk 7 looks right</global>\n'
        '<focus magic_chunks="7,2">1997</focus><focus magic_chunks="99">x</focus>'
        "<local>so 1997</local><answer>1997</answer>"
    )
    reference = states_per_char(text)
    rng = random.Random(0)
    data = text.encode()
    for _ in range(200):
        cuts = sorted(rng.sample(range(1, len(data)), rng.randint(1, 40)))
        pieces = [data[a:b] for a, b in zip([0] + cuts, cuts + [len(data)])]
        sm, pos = DAStateMachine(10), 0
        for p in pieces:
            state = sm.feed(p)
            pos += len(p)
            assert state == reference[pos - 1]
        assert [a.valid for a in sm.focus_attempts] == [True, False]


LAYOUT = PromptLayout(prompt_len=100, sink_end=16, tail_start=80, chunk_spans=((20, 50), (50, 80)))


def test_visible_spans_per_mode():
    da = get_policy("da")
    assert da.visible_prompt_spans(State(), LAYOUT) == [(0, 100)]
    assert da.visible_prompt_spans(State(LOCAL), LAYOUT) == [(0, 16), (80, 100)]
    assert da.visible_prompt_spans(State(FOCUS, (1,)), LAYOUT) == [(0, 16), (20, 50), (80, 100)]
    assert da.visible_prompt_spans(State(FOCUS, (2,)), LAYOUT) == [(0, 16), (50, 100)]
    assert da.visible_prompt_spans(State(FOCUS, (1, 2)), LAYOUT) == [(0, 16), (20, 100)]
    assert get_policy("none").visible_prompt_spans(State(LOCAL), LAYOUT) == [(0, 100)]


def test_merge_spans():
    assert merge_spans([(5, 9), (0, 3), (3, 4), (8, 12), (20, 20)]) == [(0, 4), (5, 12)]


def test_kept_blocks_round_outward_and_keep_response():
    # sink [0,16) -> block 0; chunk [20,50) -> blocks 1..3; tail [80,100) -> blocks 5..6;
    # response positions 100..104 -> blocks 6
    assert kept_blocks([(0, 16), (20, 50), (80, 100)], 105, 100, 16) == [0, 1, 2, 3, 5, 6]
    assert kept_blocks([(0, 100)], 130, 100, 16) == list(range(9))
    assert kept_blocks([(0, 16), (80, 100)], 113, 100, 16) == [0, 5, 6, 7]


def test_accounting_matches_hand_computation():
    # tokens: 0 -> "<local>", 1 -> "r", 2 -> "</local>", 3 -> '<focus magic_chunks="1">', 4 -> "v"
    table = [b"<local>", b"r", b"</local>", b'<focus magic_chunks="1">', b"v"]
    out = [0, 1, 2, 3, 4, 4]
    r = replay(out, table, LAYOUT, "da", block_size=16)
    # step t runs under the state after outputs 0..t-1 and sees |visible prompt| + t tokens
    #   t=0 global 100+0, t=1 local 36+1, t=2 local 36+2, t=3 global 100+3,
    #   t=4 focus(1) 66+4, t=5 focus(1) 66+5
    assert r["attended"] == 100 + 37 + 38 + 103 + 70 + 71
    assert r["mode_tokens"] == {GLOBAL: 2, "focus": 2, LOCAL: 2}
    assert (r["focus_attempts"], r["focus_valid"]) == (1, 1)
    assert r["attended_vanilla_equiv"] == vanilla_attended(100, 6) == sum(100 + t for t in range(6))
    # block level (b=16): local keeps blocks {0,5,6} -> 2*16 + tokens in block 6 (P+t-1 = 100 -> 5, 101 -> 6)
    #   t=1: n=101 -> 32+5=37; t=2: n=102 -> 32+6=38; focus(1): blocks {0,1,2,3,5,6}
    #   t=4: n=104 -> 5*16+8=88; t=5: n=105 -> 5*16+9=89; global: P+t
    assert r["attended_block_tokens"] == 100 + 37 + 38 + 103 + 88 + 89
    assert replay(out, table, LAYOUT, "none")["attended"] == vanilla_attended(100, 6)
