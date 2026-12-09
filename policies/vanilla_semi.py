"""Vanilla in the semi-sealed layout: instructions and answer specification, then the context, then
the question (the realistic cached-document prompt). The whole prompt is visible at every step,
as in policies/vanilla.py, whose leaky and sealed layouts it complements.
"""
from closedbook.policy_api import Rendered
from closedbook.prompts import SYSTEM_PROMPT, VANILLA_INSTRUCTION_PROMPT, fill

EDITS = (("based solely on information in the Context above", "based solely on information in the Context below"),)


def template():
    head, rest = VANILLA_INSTRUCTION_PROMPT.split("**Question**", 1)
    question, instructions = rest.split("**INSTRUCTIONS:**", 1)
    text = "**INSTRUCTIONS:**" + instructions.rstrip() + "\n\n" + head.rstrip() + "\n\n**Question**" + question.rstrip()
    for a, b in EDITS:
        if a not in text:
            raise ValueError(f"semi edit anchor missing: {a!r}")
        text = text.replace(a, b)
    return text


class State:
    mode = "global"
    chunks = ()


class StateMachine:
    state = State()

    def feed(self, data):
        return self.state


class Policy:
    name = "vanilla-semi"

    def render(self, tokenizer, context, question):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": fill(template(), context=context, question=question)}]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        at = text.index(context.strip())
        return Rendered(text, {"~context": (at, at + len(context.strip()))}, [context], {})

    def new_state_machine(self, layout):
        return StateMachine()

    def visible_prompt_spans(self, state, layout):
        return [(0, layout["prompt_len"])]


POLICY = Policy()
