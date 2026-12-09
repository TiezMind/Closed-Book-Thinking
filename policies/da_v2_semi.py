"""DA v2 in the semi-sealed layout: the instructions before the document, the question after it.

The realistic cached-document layout: everything before the question (system, tool, bootstrap
turn with the DA instructions, the magic chunks) does not depend on the question, and the final
user turn holds only the question and a one-line pointer to the instructions. Set against
layout=leaky (instructions and question after the document) and layout=sealed (both before it)
of policies/da_v2.py, it separates the leak carried by the question tokens from the leak carried by
the instruction tokens. Everything else (chunking, delivery, modes, state machine, visible spans)
is da_v2's, imported from its pinned file. Always visible: everything before magic chunk 1
(system, tool, instructions) and the final user turn onward.
"""
import sys

from closedbook.llm import ROOT
from closedbook.policy_api import ANSWER_SPEC, Rendered, load_policy
from closedbook.segmenter import segment

BASE_FILE = ROOT / "policies" / "da_v2.py"
BASE_SHA = "1cc2d8ed66460a6e77ed5e9246cdda783a4a394fd31a1517f73a0b06cf710f4f"
_BASE = load_policy(BASE_FILE, sha=BASE_SHA)
base = sys.modules[type(_BASE).__module__]

INSTRUCTION_EDITS = (
    ("**Question**\n{question}\n\n", ""),
    ("Answer the question above using only the retrieved document.",
     "Answer the question, which follows the document, using only the retrieved document."),
    ("Each `get_magic_chunk` response above is one magic chunk", "Each `get_magic_chunk` response below is one magic chunk"),
    ("The document is now fully retrieved. Do not call `get_magic_chunk` again.",
     "Once the last magic chunk is retrieved, do not call `get_magic_chunk` again."),
)
QUESTION_TURN = "**Question**\n{question}\n\nAnswer it following the instructions above."


def instructions():
    text = base.INSTRUCTION + ANSWER_SPEC
    for a, b in INSTRUCTION_EDITS:
        if a not in text:
            raise ValueError(f"semi edit anchor missing: {a!r}")
        text = text.replace(a, b)
    return text


def messages(segments, question):
    msgs = [{"role": "system", "content": base.SYSTEM_PROMPT},
            {"role": "user", "content": base.BOOTSTRAP + "\n\n" + instructions()}]
    for i, seg in enumerate(segments, 1):
        call = {"name": "get_magic_chunk", "arguments": {"magic_chunk": i}}
        msgs.append({"role": "assistant", "content": "",
                     "tool_calls": [{"id": f"call_{i}", "type": "function", "function": call}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "name": "get_magic_chunk",
                     "content": f"Magic Chunk {i}\n{seg}"})
    msgs.append({"role": "user", "content": QUESTION_TURN.replace("{question}", question)})
    return msgs


class Policy:
    name = "da-v2-semi"
    exit_text = _BASE.exit_text

    def render(self, tokenizer, context, question):
        segments = segment(context, tokenizer, base.CHUNK_TARGET_TOKENS, base.CHUNK_CAP_TOKENS)
        text = tokenizer.apply_chat_template(messages(segments, question), tools=[base.TOOL], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        chunk_marker, tail_marker = base.MARKERS[base.template_family(tokenizer)]
        tail = [m.start() for m in tail_marker.finditer(text)][-1]
        starts = [m.start() for m in chunk_marker.finditer(text, 0, tail)]
        if len(starts) != len(segments):
            raise ValueError(f"found {len(starts)} chunk markers for {len(segments)} segments")
        edges = starts + [tail]
        for k, seg in enumerate(segments):
            if seg.strip()[:64] not in text[edges[k]: edges[k + 1]]:
                raise ValueError(f"segment {k + 1} not inside its chunk region")
        spans = {f"chunk:{k + 1}": (edges[k], edges[k + 1]) for k in range(len(segments))}
        spans["tail"], spans["head"] = (tail, len(text)), (0, starts[0])
        return Rendered(text, spans, segments, {"num_chunks": len(segments)})

    def new_state_machine(self, layout):
        return base.StateMachine(layout["info"]["num_chunks"])

    def visible_prompt_spans(self, state, layout):
        return base.visible_spans(state.mode, state.chunks, layout)


POLICY = Policy()
