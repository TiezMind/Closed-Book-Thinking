import json
import random

from closedbook.data import Example, draw
from closedbook.judge import extract_answer, judge, parse_rubric, parse_verdict
from closedbook.synthetic import halves, parse_qa


def test_extract_answer_takes_last_complete_block():
    assert extract_answer("<global>x</global>\n<answer> 42 </answer>") == "42"
    assert extract_answer("<answer>a</answer> then <answer>b</answer>") == "b"
    assert extract_answer("<answer>unterminated") is None
    assert extract_answer("no tags") is None


class _ExactJudge:
    """Correct iff the text shown to the judge is exactly "42"."""

    def chat(self, messages, **overrides):
        shown = messages[-1]["content"].split("<model_response>")[1].split("</model_response>")[0].strip()
        return {"content": json.dumps({"correct": shown == "42"})}


def test_judge_input_selects_the_text_the_judge_sees():
    response = "<local>the value is 42</local>\n<answer>42</answer>"
    assert judge(_ExactJudge(), "q", response, "r")["correct"] is True
    assert judge(_ExactJudge(), "q", response, "r", judge_input="full")["correct"] is False
    assert judge(_ExactJudge(), "q", "42", "r", judge_input="full")["format_failure"] is True


def test_parse_verdict():
    assert parse_verdict('```\n{ "correct": true }\n```') is True
    assert parse_verdict('Reasoning {"note": "x"} ... {"correct": false}') is False
    assert parse_verdict('{"correct": "yes"}') is None
    assert parse_verdict("nothing here") is None


def test_parse_rubric_handles_braces_inside_strings():
    content = 'Sure. {"rubric": "* CORRECT: the response says {x} = 3.\\n* WRONG: anything else."}'
    assert parse_rubric(content).startswith("* CORRECT: the response says {x} = 3.")
    assert parse_rubric('{"rubric": ""}') is None


def test_parse_rubric_accepts_bullet_lists_and_bare_bullets():
    assert parse_rubric('{"rubric": ["- CORRECT if 42.", "- WRONG otherwise."]}') == "- CORRECT if 42.\n- WRONG otherwise."
    assert parse_rubric("- The response is CORRECT if it states 42.\n- WRONG otherwise.\n").endswith("WRONG otherwise.")
    assert parse_rubric("Let me think about the rubric first. CORRECT answers say 42.") is None
    assert parse_rubric("- a bullet without a verdict word") is None


def test_parse_qa():
    qa = parse_qa('{"question": "Who?", "answer": "Ann.", "evidence": ["Ann did it."]}')
    assert qa == {"question": "Who?", "answer": "Ann.", "evidence": ["Ann did it."]}
    assert parse_qa('{"question": "Who?"}') is None


def test_halves_lossless_and_on_boundary():
    text = "para one.\n\npara two is longer.\n\npara three."
    a, b = halves(text)
    assert a + b == text and a.endswith("\n\n")
    rng = random.Random(0)
    for _ in range(50):
        t = "".join(rng.choice("ab \n") for _ in range(rng.randint(2, 200)))
        assert "".join(halves(t)) == t


class _Filter:
    def __init__(self, limit):
        self.limit = limit

    def tokens(self, context):
        return len(context)

    def __call__(self, context):
        return len(context) <= self.limit


def test_draw_is_deterministic_and_filter_consistent():
    pool = [Example("s", f"{i:03d}", "x" * (i % 7), "q") for i in range(100)]
    a = draw(list(pool), _Filter(6), n=10)
    b = draw(list(reversed(pool)), _Filter(6), n=10)
    assert [e.id for e in a] == [e.id for e in b]
    strict = draw(list(pool), _Filter(3), n=10)
    loose_ids = [e.id for e in draw(list(pool), _Filter(100), n=100)]
    # a stricter filter keeps the permutation order of the examples it accepts
    assert [e.id for e in strict] == [i for i in loose_ids if int(i) % 7 <= 3][:10]


def test_draw_excluding_a_draw_continues_its_permutation():
    pool = [Example("s", f"{i:03d}", "x" * (i % 7), "q") for i in range(100)]
    first = draw(list(pool), _Filter(6), n=10)
    rest = draw(list(pool), _Filter(6), n=10, exclude={e.id for e in first})
    assert [e.id for e in first + rest] == [e.id for e in draw(list(pool), _Filter(6), n=20)]
