"""Rubric generation and rubric-conditioned judging (paper Sec. 4 and App. F).

By default the judge sees only the content of the response's last <answer> block, so the three
arms are scored on the same final-answer text; judge_input="full" gives it the full response,
which is what the paper's judge prompt slot names. Either way a response without an <answer> is a
format failure and counts as incorrect without calling the judge.
"""
import json
import re

from .prompts import judge_messages, rubric_messages

_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def extract_answer(response):
    found = _ANSWER.findall(response)
    return found[-1].strip() if found else None


def json_objects(text):
    """All top-level JSON objects embedded in text, in order of appearance."""
    out, depth, start, in_str, esc = [], 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"' and depth:
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    out.append(obj)
    return out


def parse_rubric(content):
    """The prompt asks for {"rubric": str}; also accepted are a list of bullets under "rubric" and
    a bare bulleted rubric (some generators drop the JSON wrapper)."""
    for obj in reversed(json_objects(content)):
        rubric = obj.get("rubric")
        if isinstance(rubric, list) and rubric and all(isinstance(x, str) for x in rubric):
            rubric = "\n".join(x.strip() for x in rubric)
        if isinstance(rubric, str) and rubric.strip():
            return rubric.strip()
    text = content.strip()
    if text.startswith(("- ", "* ")) and "CORRECT" in text:
        return text
    return None


def parse_verdict(content):
    for obj in reversed(json_objects(content)):
        if isinstance(obj.get("correct"), bool):
            return obj["correct"]
    m = re.findall(r'"correct"\s*:\s*(true|false)', content)
    return m[-1] == "true" if m else None


def make_rubric(backend, context, question, reference_answer, attempts=3):
    """Returns {"rubric": str or None, "model": the model name the backend reported}."""
    for attempt in range(attempts):
        out = backend.chat(rubric_messages(context, question, reference_answer), sample=attempt)
        rubric = parse_rubric(out["content"])
        if rubric:
            break
    return {"rubric": rubric, "model": out.get("model")}


JUDGE_INPUTS = ("answer", "full")


def input_suffix(judge_input):
    """File-name suffix of what is derived from one judge input: answer-only keeps the original
    names (judgments.jsonl, report.json, ...), other inputs sit next to them (judgments_full.jsonl)."""
    assert judge_input in JUDGE_INPUTS, judge_input
    return "" if judge_input == "answer" else f"_{judge_input}"


def judge(backend, question, response, rubric, attempts=3, judge_input="answer"):
    assert judge_input in JUDGE_INPUTS, judge_input
    answer = extract_answer(response)
    if answer is None:
        return {"correct": False, "format_failure": True, "judge_error": False}
    shown = answer if judge_input == "answer" else response
    for attempt in range(attempts):
        out = backend.chat(judge_messages(question, shown, rubric), sample=attempt)
        verdict = parse_verdict(out["content"])
        if verdict is not None:
            return {"correct": verdict, "format_failure": False, "judge_error": False, "judge_output": out["content"]}
    return {"correct": False, "format_failure": False, "judge_error": True, "judge_output": out["content"]}
