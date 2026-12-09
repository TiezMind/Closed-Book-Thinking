"""DA with its mode switches as native tool declarations, without thinking: policies/da_v2_tools_think.py
(the thinking table's DA with tools) rendered with the chat template's thinking off, for the
non-thinking protocol g1. The layout, chunking, instructions, tools (get_magic_chunk and the mode tools
global, focus(magic_chunks), local), fixed tool response, state machine and visible spans are the
thinking policy's: this policy subclasses it, imported from its pinned file, and renders through a
tokenizer whose chat template always has thinking off, so the prompt and every forced tool response
are the template's thinking-off text (with thinking on, Qwen's tool response opens a thinking block
and Gemma's a thought channel).
"""
import sys

from closedbook.llm import ROOT
from closedbook.policy_api import load_policy

THINK_SHA = "7bc9761e924f1dba8e811e9b486a2a02674175522ead5be243a4cd5157a550ce"
think = sys.modules[type(load_policy(ROOT / "policies" / "da_v2_tools_think.py", sha=THINK_SHA)).__module__]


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


class Policy(think.Policy):
    name = "da-v2-tools-nothink"
    thinking = False

    def render(self, tokenizer, context, question):
        return super().render(ThinkingOff(tokenizer), context, question)


POLICY = Policy()
