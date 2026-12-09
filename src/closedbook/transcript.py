"""Prompt rendering for the three arms through each model's own chat template (App. F).

DA and DAnm share one prompt: system instruction, bootstrap user turn, one simulated
`get_magic_chunk` call + tool response per segment, then the DA instruction. Vanilla puts
the raw context inline in a single user turn. Region boundaries are located on the special
tokens that open each chunk's tool call and the final user turn; the prompt is tokenized
piecewise at those boundaries and checked against a whole-string tokenization, so the
layout indexes exactly the token ids that are served.
"""
import re
from dataclasses import dataclass

from . import prompts
from .protocol import PromptLayout
from .segmenter import segment

SINK_TOKENS = 16


@dataclass(frozen=True)
class _Markers:
    chunk_start: re.Pattern  # the k-th match opens magic chunk k's region
    tail_start: re.Pattern  # the last match opens the final user turn


_MARKERS = {
    # One assistant turn per tool call; tool responses render as user turns.
    "qwen": _Markers(re.compile(r"<\|im_start\|>assistant\n"), re.compile(r"<\|im_start\|>user\n")),
    # All tool calls and responses share one model turn, delimited by <|tool_call>.
    "gemma4": _Markers(re.compile(r"<\|tool_call>"), re.compile(r"<\|turn>user\n")),
}


def template_family(tokenizer):
    template = tokenizer.chat_template or ""
    if "<|im_start|>" in template:
        return "qwen"
    if "<|turn>" in template and "<|tool_call>" in template:
        return "gemma4"
    raise ValueError("unsupported chat template")


@dataclass
class RenderedPrompt:
    token_ids: list
    text: str
    layout: PromptLayout = None  # None for vanilla
    segments: list = None


def da_messages(segments, question, prompt_version="v1"):
    msgs = [
        {"role": "system", "content": prompts.SYSTEM_PROMPT},
        {"role": "user", "content": prompts.DELIVERY[prompt_version].bootstrap},
    ]
    for i, seg in enumerate(segments, 1):
        call_id = f"call_{i}"
        call = {"name": "get_magic_chunk", "arguments": {"magic_chunk": i}}
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": call}]})
        msgs.append({"role": "tool", "tool_call_id": call_id, "name": "get_magic_chunk", "content": prompts.magic_chunk_response(i, seg)})
    msgs.append({"role": "user", "content": prompts.da_instruction(question)})
    return msgs


def vanilla_messages(context, question):
    return [
        {"role": "system", "content": prompts.SYSTEM_PROMPT},
        {"role": "user", "content": prompts.vanilla_instruction(context, question)},
    ]


def _render(tokenizer, messages, tools=None):
    return tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def _encode(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def render_vanilla(tokenizer, context, question):
    text = _render(tokenizer, vanilla_messages(context, question))
    return RenderedPrompt(_encode(tokenizer, text), text)


def render_da(tokenizer, context, question, segments=None, prompt_version="v1"):
    """Render the DA/DAnm prompt and its token layout."""
    if segments is None:
        segments = segment(context, tokenizer)
    text = _render(tokenizer, da_messages(segments, question, prompt_version),
                   tools=[prompts.magic_chunk_tool(prompt_version)])
    markers = _MARKERS[template_family(tokenizer)]

    tails = [m.start() for m in markers.tail_start.finditer(text)]
    tail_char = tails[-1]
    starts = [m.start() for m in markers.chunk_start.finditer(text, 0, tail_char)]
    if len(starts) != len(segments):
        raise ValueError(f"found {len(starts)} chunk markers for {len(segments)} segments")
    bounds = [0] + starts + [tail_char, len(text)]

    ids, token_bounds = [], []
    for a, b in zip(bounds, bounds[1:]):
        token_bounds.append(len(ids))
        ids += _encode(tokenizer, text[a:b])
    if ids != _encode(tokenizer, text):
        raise ValueError("piecewise tokenization differs from whole-prompt tokenization")

    chunk_edges = token_bounds[1:]  # starts of chunk 1..N, then the tail start
    for k, seg in enumerate(segments):
        probe = seg.strip()[:64]
        if probe and probe not in text[bounds[k + 1] : bounds[k + 2]]:
            raise ValueError(f"segment {k + 1} text not found inside its chunk region")
    layout = PromptLayout(
        prompt_len=len(ids),
        sink_end=min(SINK_TOKENS, chunk_edges[0]),
        tail_start=chunk_edges[-1],
        chunk_spans=tuple(zip(chunk_edges[:-1], chunk_edges[1:])),
    )
    return RenderedPrompt(ids, text, layout, segments)
