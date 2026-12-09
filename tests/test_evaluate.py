import json

import pandas as pd
import pytest

import closedbook.artifacts as artifacts
import closedbook.cli as cli
import closedbook.data as data
import closedbook.evaluate as evaluate
from closedbook.aggregate import focus_success, headline, load_run, missing_answer, per_source, tool_calls, trimmed_mean
from closedbook.data import Example, write_samples
from closedbook.llm import ChatBackend

SOURCE = "RULER/niah_single_1"


class FakeBackend:
    """Rubric requests get a fixed rubric; judge requests are CORRECT iff the answer is 42."""

    name = "fake"
    map = ChatBackend.map

    def __init__(self, concurrency=4, fail_on=None):
        self.concurrency = concurrency
        self.fail_on = fail_on
        self.calls = 0

    def chat(self, messages, **overrides):
        self.calls += 1
        text = messages[-1]["content"]
        if "**Reference answer**" in text:
            return {"content": json.dumps({"rubric": "- The response is CORRECT if it states 42."})}
        answer = text.split("<model_response>")[1].split("</model_response>")[0].strip()
        if answer == self.fail_on:
            raise RuntimeError("backend unavailable")
        return {"content": json.dumps({"correct": answer == "42"})}


@pytest.fixture
def layout(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "SAMPLES", tmp_path / "samples")
    monkeypatch.setattr(evaluate, "SAMPLES", tmp_path / "samples")
    monkeypatch.setattr(artifacts, "QA_ROOT", tmp_path / "qa")
    examples = [Example(SOURCE, i, f"context {i}", f"question {i}", answer="42") for i in "abcd"]
    write_samples("m", SOURCE, examples)
    run = tmp_path / "run"
    run.mkdir()
    answers = {"vanilla": ["42", "42", "41", None], "da": ["42", "13", "42", "42"]}
    with open(run / "generations.jsonl", "w") as f:
        for arm, outs in answers.items():
            for ex, out in zip(examples, outs):
                rec = {"model": "m", "source": SOURCE, "id": ex.id, "arm": arm, "prompt_tokens": 100,
                       "num_output": 10, "finish_reason": "stop", "attended": 1000 if arm == "vanilla" else 400,
                       "response": "no tags" if out is None else f"<local>x</local><answer>{out}</answer>"}
                if arm == "da":
                    rec.update(focus_attempts=2, focus_valid=1 if ex.id == "a" else 2)
                f.write(json.dumps(rec) + "\n")
    return run


def test_rubrics_judge_report(layout):
    backend = FakeBackend()
    assert len(evaluate.generate_rubrics(backend, SOURCE, ["m"])) == 4
    assert evaluate.generate_rubrics(backend, SOURCE, ["m"]) == []
    examples = data.read_samples("m", SOURCE)
    examples[0].question = "a regenerated question"
    write_samples("m", SOURCE, examples)
    assert [r["id"] for r in evaluate.generate_rubrics(backend, SOURCE, ["m"])] == ["a"]
    evaluate.judge_run(backend, layout)
    df = load_run(layout)
    ps = per_source(df).set_index("arm")
    assert ps.loc["vanilla", "accuracy"] == 50.0
    assert ps.loc["vanilla", "format_failure"] == 25.0
    assert ps.loc["da", "accuracy"] == 75.0
    assert ps.loc["da", "judge_error"] == 0.0
    assert ps.loc["vanilla", "missing_answer"] == ps.loc["vanilla", "missing_other"] == 25.0
    h = headline(per_source(df))
    assert h.loc["da", "attended_vs_vanilla_%"] == pytest.approx(-60.0)
    assert focus_success(df, "da") == focus_success(df, "da", count_tool_calls=True) == pytest.approx(7 / 8 * 100)


def test_attended_sensitivity_statistics_ignore_a_runaway_response():
    rows = [{"arm": "vanilla", "attended": 2e6, "finish_reason": "stop"}] * 100
    rows += [{"arm": "da", "attended": 1e6, "finish_reason": "stop"}] * 99
    rows += [{"arm": "da", "attended": 1e9, "finish_reason": "length"}]
    df = pd.DataFrame(rows).assign(source=SOURCE, num_output=10, prompt_tokens=100, missing_answer=None)
    h = headline(per_source(df))
    assert h.loc["da", "attended_M"] == pytest.approx(10.99)
    assert h.loc["da", "attended_vs_vanilla_%"] == pytest.approx(449.5)
    for stat in ("median", "trim1", "uncut"):
        assert h.loc["da", f"attended_{stat}_M"] == pytest.approx(1.0)
        assert h.loc["da", f"attended_{stat}_vs_vanilla_%"] == pytest.approx(-50.0)
    assert trimmed_mean(range(99), 0.01) == pytest.approx(49.0)


def test_missing_answer_kinds():
    qwen_call = "<tool_call>\n<function=get_magic_chunk>\n<parameter=magic_chunk>\n3\n</parameter>\n</function>\n</tool_call>"
    assert missing_answer("<global>chunk 3</global>\n\n" + qwen_call, "stop") == "tool_call"
    assert missing_answer("<global>chunk 3</global>call:get_magic_chunk{magic_chunk:3}", "stop") == "tool_call"
    hybrid = '<global>x</global>\n<tool_call>\n<function=focus magic_chunks="8">\nnotes\n</focus>\n'
    assert missing_answer(hybrid, "stop") == "mode_block" and tool_calls(hybrid) == 1
    assert missing_answer("<global>Let's look at Magic Chunk 4.\n</global>", "stop") == "mode_block"
    assert missing_answer("<global>x</global> and then I stopped", "stop") == "other"
    assert missing_answer("<global>x</global><local>", "length") == "length"
    assert missing_answer("<global>x</global>" + qwen_call + "<answer>3</answer>", "stop") is None
    assert tool_calls("<global>x</global>" + qwen_call + qwen_call) == 2


def test_examples_without_rubric_stay_unjudged_in_every_arm(layout):
    evaluate.generate_rubrics(FakeBackend(), SOURCE, ["m"])
    examples = data.read_samples("m", SOURCE)
    examples[1].question = "changed after its rubric was written"
    write_samples("m", SOURCE, examples)
    evaluate.judge_run(FakeBackend(), layout)
    ps = per_source(load_run(layout)).set_index("arm")
    assert ps.loc["da", "unjudged"] == ps.loc["vanilla", "unjudged"] == 1
    assert ps.loc["da", "accuracy"] == 100.0
    assert ps.loc["vanilla", "accuracy"] == pytest.approx(100 / 3)


def test_full_response_judgments_sit_next_to_the_answer_only_ones_and_reuse_identical_responses(layout, tmp_path):
    evaluate.generate_rubrics(FakeBackend(), SOURCE, ["m"])
    evaluate.judge_run(FakeBackend(), layout)
    evaluate.judge_run(FakeBackend(), layout, judge_input="full")
    # FakeBackend accepts only the exact text "42", so every full response (tags around the answer) fails.
    assert load_run(layout)["correct"].sum() == 5
    full = load_run(layout, judge_input="full")
    assert full["correct"].sum() == 0 and full["format_failure"].sum() == 1
    other = tmp_path / "other"
    other.mkdir()
    with open(other / "generations.jsonl", "w") as f:
        for g in map(json.loads, open(layout / "generations.jsonl")):
            if g["arm"] == "da":
                g["response"] = g["response"].replace("<local>x", "<local>y")
            f.write(json.dumps(g) + "\n")
    backend = FakeBackend()
    evaluate.judge_run(backend, other, judge_input="full", reuse_from=layout)
    rows = [json.loads(line) for line in open(other / "judgments_full.jsonl")]
    assert backend.calls == 4 and len(rows) == 8
    assert {r["arm"] for r in rows if r.get("reused_from") == str(layout)} == {"vanilla"}


def test_report_writes_its_tables_per_judge_input(layout, tmp_path):
    evaluate.generate_rubrics(FakeBackend(), SOURCE, ["m"])
    evaluate.judge_run(FakeBackend(), layout, judge_input="full")
    cli.main(["report", "--run", str(layout), "--judge-input", "full", "--out", str(tmp_path / "rep")])
    assert sorted(p.name for p in (tmp_path / "rep").iterdir()) == ["headline_full.csv", "per_source_full.csv",
                                                                    "report_full.json"]
    assert json.load(open(tmp_path / "rep" / "report_full.json"))["headline"][0]["accuracy"] == 0.0


def test_judge_resumes_after_backend_failure(layout):
    evaluate.generate_rubrics(FakeBackend(), SOURCE, ["m"])
    with pytest.raises(RuntimeError):
        evaluate.judge_run(FakeBackend(concurrency=1, fail_on="13"), layout)
    done = {(r["id"], r["arm"]) for r in map(json.loads, open(layout / "judgments.jsonl"))}
    assert 0 < len(done) < 8
    healthy = FakeBackend()
    evaluate.judge_run(healthy, layout)
    final = [json.loads(line) for line in open(layout / "judgments.jsonl")]
    assert len(final) == 8 and len({(r["id"], r["arm"]) for r in final}) == 8
    gens = [json.loads(line) for line in open(layout / "generations.jsonl")]
    assert healthy.calls == sum("<answer>" in g["response"] for g in gens if (g["id"], g["arm"]) not in done)
