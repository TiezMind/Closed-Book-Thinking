"""Closed-book in tool form without thinking: the thinking protocol policies/notes_tool_think.py#start=1,v=2
rendered with the chat template's thinking off, for the non-thinking
protocol g1. The tool `put_away_document(notes)`, its description, the instruction paragraph, the fixed
tool response, the state machine (global until the first completed call, then hidden) and the visible
spans are the thinking policy's: this policy subclasses it, imported from its pinned file, and renders
through a tokenizer whose chat template always has thinking off.

What thinking off changes around the call:
  - the forced start is the call's opening alone: Qwen's generation prompt with thinking off already
    ends in an empty, closed thinking block (the thinking policy's start first closes the open one);
    Gemma's start is unchanged;
  - the forced tool response is the template's text after the call with thinking off: Qwen's ends in
    the next assistant turn's empty, closed thinking block; Gemma's ends at the tool response, with no
    thought channel opened.

Option reason (0 or 1): 0 keeps the thinking policy's instruction verbatim; 1 rewrites only its last
sentence, which with thinking off asks for the answer block and no reasoning, so that it asks for
step-by-step reasoning from the notes before the answer, as the vanilla and tag prompts do.
"""
import sys

from closedbook.llm import ROOT
from closedbook.policy_api import load_policy
from closedbook.transcript import template_family

THINK_SHA = "3da2315a0102e7ef126d68848c52bc4c7b7a10d69da0a7a803e36bf237ce9b58"
think = sys.modules[type(load_policy(ROOT / "policies" / "notes_tool_think.py", sha=THINK_SHA)).__module__]
V = 2  # the thinking prompt version of the paper's tool form
LAST = "After the call and your remaining thinking, reply with the `<answer>` block alone."
REASON = "After the call, reason step by step, then end your response with the `<answer>` block."
START = {"qwen": f"<tool_call>\n<function={think.TOOL_NAME}>\n<parameter=notes>\n", "gemma4": think.START["gemma4"]}
if think.START["qwen"] != "</think>\n\n" + START["qwen"]:
    raise ValueError("notes_tool_think's Qwen start is no longer '</think>' plus the call's opening")


class ThinkingOff:
    """A tokenizer whose apply_chat_template always renders with thinking off."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def apply_chat_template(self, *args, **kwargs):
        return self.tokenizer.apply_chat_template(*args, **{**kwargs, "enable_thinking": False})

    def __call__(self, *args, **kwargs):
        return self.tokenizer(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)


def template(reason):
    text = think.template(V)
    if text.count(LAST) != 1:
        raise ValueError("notes_tool_think v2's last instruction sentence is missing")
    return text.replace(LAST, REASON) if reason else text


class Policy(think.Policy):
    name = "notes-tool-nothink"
    thinking = False

    def __init__(self, reason=0):
        if reason not in (0, 1):
            raise ValueError(f"unknown option reason={reason} (0 or 1)")
        super().__init__(v=V, start=0)  # the start is set in render, for thinking off
        self.reason = reason

    def with_options(self, reason=0):
        return Policy(reason)

    def messages(self, context, question):
        return [{"role": "system", "content": think.SYSTEM_PROMPT},
                {"role": "user", "content": think.fill(template(self.reason), context=context, question=question)}]

    def render(self, tokenizer, context, question):
        r = super().render(ThinkingOff(tokenizer), context, question)
        r.info["start_ids"] = tokenizer(START[template_family(tokenizer)], add_special_tokens=False)["input_ids"]
        return r


POLICY = Policy()
