"""Notes first inside thinking (protocol t1), prompt only: the semi-sealed vanilla prompt
(policies/vanilla_semi.py: instructions and answer specification, then the context, then the
question) asks the model to open its thinking with a `<notes>` block of the facts it needs. The
first `</notes>` in the output, wherever it appears, hides the context for the rest of the
response (thinking and answer); the instructions, the question and everything generated stay
visible. There is no way back to the context.

Options: v=<prompt version> (NOTES; every version is kept so its runs stay reproducible);
start=1 forces the opening of the notes block as the first output tokens (Qwen: `<notes>` inside the
open thinking; Gemma: its thought channel, then `<notes>`), so the notes come before any reasoning.
"""
import re
import sys
from dataclasses import dataclass

from closedbook.llm import ROOT
from closedbook.policy_api import Rendered, load_policy
from closedbook.prompts import SYSTEM_PROMPT, fill
from closedbook.think_tools import ForcedStart
from closedbook.transcript import template_family

BASE_SHA = "fedd5fbf1df2e04f266a1ad95544d30093c033bed08d481e15f001da0ae71a72"
base = sys.modules[type(load_policy(ROOT / "policies" / "vanilla_semi.py", sha=BASE_SHA)).__module__]
ANCHOR = "Reason through the context step by step."

NOTES = {
    1: """Start your thinking with a `<notes>` block. In it, list only the facts from the Context that you need to answer every part of the Question, one per line: a short label, a colon, and the exact value (a name, number, date or short phrase); for a summary, its key points in a few words each; for a question about many items (for example, counting or classifying them), one line per item, such as `Item 7: yes`. For example:

```
<notes>
Founder: Maria Lopez
Revenue 2019: $4.2 billion
</notes>
```

Close the block with `</notes>` once your notes are complete. From then on the Context is hidden from you: continue thinking using only your notes and the Question, then give your answer.""",
    # v2: notes before any reasoning; the reply after thinking is the answer block alone (v1 put the
    # notes after working out the answer, then hesitated over where the notes belong).
    2: """Your thinking must open with a `<notes>` block: write `<notes>` before anything else, then, while you read the Context, list only the facts you need to answer every part of the Question, one per line: a short label, a colon, and the exact value (a name, number, date or short phrase); for a summary, its key points in a few words each; for a question about many items (for example, counting or classifying them), one line per item, such as `Item 7: yes`. For example:

```
<notes>
Founder: Maria Lopez
Revenue 2019: $4.2 billion
</notes>
```

Close the block with `</notes>` as soon as the facts are listed; do not work out the answer before closing it. From then on the Context is hidden from you: work out the answer in the rest of your thinking using only your notes and the Question. After your thinking, reply with the `<answer>` block alone; do not repeat the notes.""",
}


def template(v):
    text = base.template()
    if ANCHOR not in text:
        raise ValueError("vanilla_semi anchor missing")
    return text.replace(ANCHOR, NOTES[v])


SHOW, HIDE = re.compile(r"<notes\s*>"), re.compile(r"</notes\s*>")
MAX_TAG_CHARS = 64
GLOBAL, HIDDEN = "global", "hidden"


@dataclass(frozen=True)
class State:
    mode: str = GLOBAL


class StateMachine:
    """Byte stream (latin-1) of the output: global until the first `</notes>`, then hidden."""

    def __init__(self):
        self.state = State()
        self.tag = None
        self.tokens = 0
        self.opened_at = self.hidden_at = None

    def feed(self, data):
        self.tokens += 1
        for ch in data.decode("latin-1"):
            if ch == "<":
                self.tag = ch
            elif self.tag is not None:
                self.tag += ch
                if ch == ">":
                    self.on_tag(self.tag)
                    self.tag = None
                elif len(self.tag) > MAX_TAG_CHARS:
                    self.tag = None
        return self.state

    def on_tag(self, tag):
        if SHOW.fullmatch(tag) and self.opened_at is None:
            self.opened_at = self.tokens
        elif HIDE.fullmatch(tag) and self.hidden_at is None:
            self.hidden_at = self.tokens
            self.state = State(HIDDEN)

    def stats(self):
        return {"opened_at": self.opened_at, "hidden_at": self.hidden_at}


START = {"qwen": "<notes>\n", "gemma4": "<|channel>thought\n<notes>\n"}


class Policy:
    name = "notes-think"
    thinking = True

    def __init__(self, v=1, start=0):
        if v not in NOTES or start not in (0, 1):
            raise ValueError(f"unknown option v={v} (known {sorted(NOTES)}) or start={start} (0 or 1)")
        self.v, self.start = v, start

    def with_options(self, v=1, start=0):
        return Policy(v, start)

    def render(self, tokenizer, context, question):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": fill(template(self.v), context=context, question=question)}]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        at = text.index(context.strip())
        info = {}
        if self.start:
            info["start_ids"] = tokenizer(START[template_family(tokenizer)], add_special_tokens=False)["input_ids"]
        return Rendered(text, {"~context": (at, at + len(context.strip()))}, [context], info)

    def new_controller(self, layout, token_bytes):
        ids = layout["info"].get("start_ids")
        return ForcedStart(ids) if ids else None

    def new_state_machine(self, layout):
        return StateMachine()

    def visible_prompt_spans(self, state, layout):
        P = layout["prompt_len"]
        if state.mode == GLOBAL:
            return [(0, P)]
        start, end = layout["spans"]["~context"]
        return [(0, start), (end, P)]


POLICY = Policy()
