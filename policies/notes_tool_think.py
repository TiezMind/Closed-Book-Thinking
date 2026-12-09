"""Notes first as a tool call in the model's native tool format (protocol t1). The semi-sealed
vanilla prompt (policies/vanilla_semi.py) declares one tool, `put_away_document(notes)`, and asks
the model to call it once it has noted the facts it needs. Completing that call hides the context
for the rest of the response; the instructions, the question and everything generated (the notes
in the call's arguments included) stay visible. No tool runs: the controller forces the
template's tool-response tokens with a fixed confirmation (closedbook.think_tools), and the model keeps
thinking and answers in the same response. There is no way back to the context.

Options: v=<prompt version> (PROMPTS; every version is kept so its runs stay reproducible);
start=1 forces the opening of the call as the first output tokens (Qwen: its open thinking closed
empty, then the call up to the notes value; Gemma: the call up to the notes value), so the notes come
before any reasoning.
"""
import sys
from dataclasses import dataclass

from closedbook.llm import ROOT
from closedbook.policy_api import Rendered, load_policy
from closedbook.prompts import SYSTEM_PROMPT, fill
from closedbook.think_tools import CallScanner, ForcedResponses, continuation_info, response_text
from closedbook.transcript import template_family

BASE_SHA = "fedd5fbf1df2e04f266a1ad95544d30093c033bed08d481e15f001da0ae71a72"
base = sys.modules[type(load_policy(ROOT / "policies" / "vanilla_semi.py", sha=BASE_SHA)).__module__]
ANCHOR = "Reason through the context step by step."
TOOL_NAME = "put_away_document"
RESPONSE = "The Context is now hidden. Continue from your notes and the Question."

# v -> (tool description, notes parameter description, instruction paragraph)
PROMPTS = {
    1: ("Put the Context away once you have noted the facts you need from it. After this call the Context is "
        "hidden from you; the instructions, the Question, your notes and everything you have written stay visible.",
        "The facts from the Context needed to answer every part of the Question, one per line: a short label, a "
        "colon and the exact value (a name, number, date or short phrase).",
        """First read the Context and call the `put_away_document` tool once, passing as `notes` only the facts from the Context that you need to answer every part of the Question, one per line: a short label, a colon, and the exact value (a name, number, date or short phrase); for a summary, its key points in a few words each; for a question about many items (for example, counting or classifying them), one line per item, such as `Item 7: yes`. The call puts the Context away: after it, the Context is hidden from you, so continue thinking using only your notes and the Question, then give your answer. Call the tool exactly once."""),
    # v2: the call comes as soon as the facts are found, before the answer is worked out (v1 worked
    # out the answer first and called the tool just before answering).
    2: (None, None,
        """Call the `put_away_document` tool as soon as you have found the facts you need, before working out the answer: keep your thinking before the call to locating those facts in the Context. Pass as `notes` only the facts from the Context that you need to answer every part of the Question, one per line: a short label, a colon, and the exact value (a name, number, date or short phrase); for a summary, its key points in a few words each; for a question about many items (for example, counting or classifying them), one line per item, such as `Item 7: yes`. The call puts the Context away: after it, the Context is hidden from you, so work out the answer using only your notes and the Question. Call the tool exactly once. After the call and your remaining thinking, reply with the `<answer>` block alone."""),
}


def tool(v):
    desc, notes_desc, _ = PROMPTS[v]
    desc, notes_desc = desc or PROMPTS[1][0], notes_desc or PROMPTS[1][1]
    return {"type": "function", "function": {
        "name": TOOL_NAME, "description": desc,
        "parameters": {"type": "object", "properties": {"notes": {"type": "string", "description": notes_desc}},
                       "required": ["notes"]}}}


def template(v):
    text = base.template()
    if ANCHOR not in text:
        raise ValueError("vanilla_semi anchor missing")
    return text.replace(ANCHOR, PROMPTS[v][2])


GLOBAL, HIDDEN = "global", "hidden"


@dataclass(frozen=True)
class State:
    mode: str = GLOBAL


class StateMachine:
    """Global until the first completed `put_away_document` call, then hidden."""

    def __init__(self, family):
        self.state = State()
        self.scanner = CallScanner(family)
        self.tokens = 0
        self.calls, self.hidden_at, self.other_calls = 0, None, 0

    def feed(self, data):
        self.tokens += 1
        call = self.scanner.feed(data)
        if call is not None:
            if call[0] == TOOL_NAME:
                self.calls += 1
                if self.hidden_at is None:
                    self.hidden_at = self.tokens
                    self.state = State(HIDDEN)
            else:
                self.other_calls += 1
        return self.state

    def stats(self):
        return {"calls": self.calls, "other_calls": self.other_calls, "hidden_at": self.hidden_at}


START = {"qwen": f"</think>\n\n<tool_call>\n<function={TOOL_NAME}>\n<parameter=notes>\n",
         "gemma4": f'<|tool_call>call:{TOOL_NAME}{{notes:<|"|>'}


class Policy:
    name = "notes-tool-think"
    thinking = True

    def __init__(self, v=1, start=0):
        if v not in PROMPTS or start not in (0, 1):
            raise ValueError(f"unknown option v={v} (known {sorted(PROMPTS)}) or start={start} (0 or 1)")
        self.v, self.start = v, start

    def with_options(self, v=1, start=0):
        return Policy(v, start)

    def messages(self, context, question):
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": fill(template(self.v), context=context, question=question)}]

    def render(self, tokenizer, context, question):
        tools = [tool(self.v)]
        msgs = self.messages(context, question)
        text = tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=True)
        at = text.index(context.strip())
        # The forced response does not depend on the item: render it after a placeholder prompt.
        forced = response_text(tokenizer, self.messages("C", "Q"), tools, TOOL_NAME, {"notes": "N"}, RESPONSE)
        info = continuation_info(tokenizer, {TOOL_NAME: forced})
        if self.start:
            info["start_ids"] = tokenizer(START[template_family(tokenizer)], add_special_tokens=False)["input_ids"]
        return Rendered(text, {"~context": (at, at + len(context.strip()))}, [context], info)

    def new_state_machine(self, layout):
        return StateMachine(layout["info"]["family"])

    def new_controller(self, layout, token_bytes):
        return ForcedResponses(layout["info"], token_bytes)

    def visible_prompt_spans(self, state, layout):
        P = layout["prompt_len"]
        if state.mode == GLOBAL:
            return [(0, P)]
        start, end = layout["spans"]["~context"]
        return [(0, start), (end, P)]


POLICY = Policy()
