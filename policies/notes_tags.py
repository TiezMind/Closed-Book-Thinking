"""Closed-book in tag form, without thinking (paper appendix, Tag Form). Base: vanilla in the semi-sealed layout
(policies/vanilla_semi.py, inlined): the instructions and answer specification, then the context, then
the question.

Notes first: the response opens with a `<notes>` block of terse facts taken from the context (one
"label: value" line each, the label at most three words and not restating the question, one line
per item when the question is about many items; shown by an example, no reasoning or citations
inside), read with the whole prompt visible. After `</notes>` (and inside `<answer>`) the context
is hidden: decode steps see the instructions, the question and the response so far. A new
`<notes>` block shows the context again.

The contract is in closedbook.policy_api: render() returns the prompt text with the context delivered
losslessly and in order, and must not depend on the question except by substituting it after the
last context token; new_state_machine() and visible_prompt_spans() define what each decode step
sees; an optional controller(state, layout) may edit logits; exit_text is forced when a guard fires.
"""
import re
from dataclasses import dataclass

from closedbook.policy_api import Rendered

SYSTEM_PROMPT = 'You are a helpful assistant.'

TEMPLATE = """**INSTRUCTIONS:**
Find the answer to the Question based solely on information in the Context below.

Begin your response with `<notes>`. In it, list only the facts from the Context that you need to answer every part of the Question, one per line: a label of at most three words, a colon, and the exact value (a name, number, date or short phrase); for a summary, its key points in a few words each; for a question about many items (for example, counting or classifying them), one line per item, such as `Item 7: yes`. The Question stays visible to you, so do not repeat it in the labels. For example:

```
<notes>
Founder: Maria Lopez
Revenue 2019: $4.2 billion
</notes>
```

Do not reason, explain or cite sources inside the notes, and do not quote passages. Then close it with `</notes>`. From then on the Context is hidden from you: reason step by step using only your notes and the Question. If you realize that something is missing, open a new `<notes>` block to see the Context again.

**Answer**
End your response with the final answer wrapped in `<answer>...</answer>`. The content depends on the question type:

| Question type | Answer format | Example |
| --- | --- | --- |
| Multiple choice | the letter only | `<answer>D</answer>` |
| Cloze (`<mask-N>`) | the missing word(s) | `<answer>Britney</answer>` |
| Short factual | the value | `<answer>March 14, 2024</answer>` |
| Summary | 2–3 sentences | `<answer>Congress passed the BUILD Act in 2018, creating the IDFC.</answer>` |

After `</answer>`, the response is complete.

**Context**
{context}

**Question**
{question}"""


def fill(template, **values):
    """Substitute `{name}` placeholders in one pass, leaving every other brace untouched."""
    pattern = "|".join(map(re.escape, values))
    return re.sub(r"\{(" + pattern + r")\}", lambda m: values[m.group(1)], template)


SHOW = re.compile(r"<notes\s*>")
HIDE = re.compile(r"</notes\s*>|<answer\s*>")
MAX_TAG_CHARS = 64
GLOBAL, HIDDEN = "global", "hidden"


@dataclass(frozen=True)
class State:
    mode: str = GLOBAL


class StateMachine:
    """Reads the output as a byte stream (latin-1), so tags split across tokens parse the same:
    global (whole prompt) until `</notes>` or `<answer>`, then hidden (no context) until the next
    `<notes>`."""

    def __init__(self):
        self.state = State()
        self.tag = None
        self.tokens = 0
        self.blocks = 0
        self.hidden_at = None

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
        if SHOW.fullmatch(tag):
            self.blocks += 1
            self.state = State(GLOBAL)
        elif HIDE.fullmatch(tag):
            if self.hidden_at is None:
                self.hidden_at = self.tokens
            self.state = State(HIDDEN)

    def stats(self):
        return {"note_blocks": self.blocks, "hidden_at": self.hidden_at}


class Policy:
    name = "notes-tags"

    def render(self, tokenizer, context, question):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": fill(TEMPLATE, context=context, question=question)}]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        at = text.index(context.strip())
        return Rendered(text, {"~context": (at, at + len(context.strip()))}, [context], {})

    def new_state_machine(self, layout):
        return StateMachine()

    def visible_prompt_spans(self, state, layout):
        P = layout["prompt_len"]
        if state.mode == GLOBAL:
            return [(0, P)]
        start, end = layout["spans"]["~context"]
        return [(0, start), (end, P)]


POLICY = Policy()
