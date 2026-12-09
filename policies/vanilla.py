"""Vanilla: the whole prompt is visible at every step (paper Sec. 4, "V"); the harness's reference arm.

Options (arm spec `policies/vanilla.py#layout=sealed`):
  layout=leaky    the reproduction's prompt: context, then the question and instructions
  layout=sealed   question and instructions first, then the context; the only prompt tokens after
                  the context are the end of the user turn and the generation prompt
"""
from closedbook.policy_api import Rendered
from closedbook.prompts import SYSTEM_PROMPT, VANILLA_INSTRUCTION_PROMPT, fill

SEALED_EDITS = (
    ("based solely on information in the Context above", "based solely on information in the Context below"),
)


def instruction(context, question, layout):
    if layout == "leaky":
        return fill(VANILLA_INSTRUCTION_PROMPT, context=context, question=question)
    head, rest = VANILLA_INSTRUCTION_PROMPT.split("**Question**", 1)
    template = "**Question**" + rest.rstrip() + "\n\n" + head.rstrip()
    for a, b in SEALED_EDITS:
        if a not in template:
            raise ValueError(f"sealed edit anchor missing: {a!r}")
        template = template.replace(a, b)
    return fill(template, context=context, question=question)


class State:
    mode = "global"
    chunks = ()


class StateMachine:
    state = State()

    def feed(self, data):
        return self.state


class Policy:
    name = "vanilla"
    OPTIONS = {"layout": ("leaky", "sealed")}

    def __init__(self, layout="leaky"):
        if layout not in self.OPTIONS["layout"]:
            raise ValueError(f"layout {layout!r} not in {self.OPTIONS['layout']}")
        self.options = {"layout": layout}

    def with_options(self, **options):
        return Policy(**{**self.options, **options})

    def render(self, tokenizer, context, question):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": instruction(context, question, self.options["layout"])}]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        at = text.index(context.strip())
        return Rendered(text, {"~context": (at, at + len(context.strip()))}, [context], {})

    def new_state_machine(self, layout):
        return StateMachine()

    def visible_prompt_spans(self, state, layout):
        return [(0, layout["prompt_len"])]


POLICY = Policy()
