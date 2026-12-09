"""Vanilla in the semi-sealed layout with thinking enabled (protocol t1): the prompt of
policies/vanilla_semi.py (instructions and answer specification, then the context, then the
question), rendered with the chat template's thinking on. The whole prompt is visible at every step.
"""
import sys

from closedbook.llm import ROOT
from closedbook.policy_api import Rendered, load_policy
from closedbook.prompts import SYSTEM_PROMPT, fill

BASE_SHA = "fedd5fbf1df2e04f266a1ad95544d30093c033bed08d481e15f001da0ae71a72"
base = sys.modules[type(load_policy(ROOT / "policies" / "vanilla_semi.py", sha=BASE_SHA)).__module__]


class Policy:
    name = "vanilla-semi-think"
    thinking = True

    def render(self, tokenizer, context, question):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": fill(base.template(), context=context, question=question)}]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        at = text.index(context.strip())
        return Rendered(text, {"~context": (at, at + len(context.strip()))}, [context], {})

    def new_state_machine(self, layout):
        return base.StateMachine()

    def visible_prompt_spans(self, state, layout):
        return [(0, layout["prompt_len"])]


POLICY = Policy()
