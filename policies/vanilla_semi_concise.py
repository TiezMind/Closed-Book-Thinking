"""The concise vanilla control: policies/vanilla_semi.py plus one fixed sentence asking for a short
response (CONCISE, appended to the instruction to reason step by step). Frozen before any result:
it is the vanilla baseline matched to loop accepts whose saving comes mostly from shorter responses.
"""
from closedbook.policy_api import Rendered
from closedbook.prompts import SYSTEM_PROMPT, VANILLA_INSTRUCTION_PROMPT, fill

CONCISE = "Keep your response as short as possible."
STEP = "Reason through the context step by step."
EDITS = (("based solely on information in the Context above", "based solely on information in the Context below"),
         (STEP, STEP + " " + CONCISE))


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
    name = "vanilla-semi-concise"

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
