"""DA with its mode switches as native tool declarations, thinking enabled (protocol t1). The layout,
chunking and visible spans are policies/da_v2_semi.py's (instructions before the magic chunks, the
question last); the three modes are switched by calling the tools `global`, `focus(magic_chunks)`
and `local` instead of writing tags, and a mode lasts until the next mode call. The instructions are
DA's, with each tag's syntax replaced by its tool call. No tool runs: the controller forces the
template's tool-response tokens with a fixed confirmation (closedbook.think_tools). Calls of
get_magic_chunk while answering are counted and change nothing.
"""
import sys
from dataclasses import dataclass

from closedbook.llm import ROOT
from closedbook.policy_api import ANSWER_SPEC, Rendered, load_policy
from closedbook.segmenter import segment
from closedbook.think_tools import CallScanner, ForcedResponses, call_args, continuation_info, response_text

SEMI_SHA = "b8eced7582412db653bed836a51d6d678c7a193f187676f5136604c6150cec11"
_SEMI = load_policy(ROOT / "policies" / "da_v2_semi.py", sha=SEMI_SHA)
semi = sys.modules[type(_SEMI).__module__]
base = semi.base
GLOBAL, FOCUS, LOCAL = base.GLOBAL, base.FOCUS, base.LOCAL
RESPONSE = "OK"

BOOTSTRAP = (
    "Please retrieve the document one magic chunk at a time using the `get_magic_chunk` tool, starting from "
    "magic chunk 1. After the last magic chunk I will ask a question about the document; answer it in a single "
    "reply, calling no tools other than the mode tools `global`, `focus` and `local`, and keep writing until you "
    "have given the final `<answer>`."
)
GET_CHUNK = dict(base.TOOL, function={**base.TOOL["function"], "description": base.TOOL_DESCRIPTION.replace(
    "write a `<focus>` block instead.", "call the `focus` tool instead.")})


def _tool(name, description, properties=None, required=()):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties or {}, "required": list(required)}}}


MODE_TOOLS = [
    _tool("global", "Switch to global mode: all magic chunks are visible until your next mode call."),
    _tool("focus", "Switch to focus mode: only the named magic chunks (plus everything you have written) are visible "
                   "until your next mode call.",
          {"magic_chunks": {"type": "string", "description": 'The magic chunk numbers, e.g. "3" or "3,7".'}},
          ["magic_chunks"]),
    _tool("local", "Switch to local mode: no magic chunk is visible (only everything you have written) until your "
                   "next mode call."),
]

INSTRUCTION = """**Instructions**
Answer the question, which follows the document, using only the retrieved document. Each `get_magic_chunk` response below is one magic chunk of the document, in order from magic chunk 1. Magic chunks are arbitrary retrieval splits and do not align with the document's own sections or chapters. Once the last magic chunk is retrieved, do not call `get_magic_chunk` again.

Reason through the magic chunks using three modes, which you switch by calling the `global`, `focus` and `local` tools; a mode lasts until your next mode call. Use the `<answer>` tag to output your final answer, e.g., `<answer>...</answer>`.

| Mode | Switch with | What you can see | Use it when |
| --- | --- | --- | --- |
| global (default) | `global` | all magic chunks | ...you're identifying which magic chunk to focus on next. |
| focus | `focus` with `magic_chunks` "K" | only magic chunk K (plus values you've already extracted) | ...you're pulling a verbatim value out of magic chunk K. |
| local | `local` | only values you've already extracted (no magic chunks) | ...you're planning over the question, or synthesizing values you've already extracted. |

**Global mode (default)**
Use global mode to identify the next magic chunk to examine. Briefly explain why the magic chunk is relevant. Do not reason about the answer itself in global mode.

**Focus mode**
Call `focus` to examine a specific magic chunk and extract facts: `magic_chunks` is "K" (or "K,M", "K,M,N" for multiple magic chunks). Then write VALUE, the answer the magic chunk provides: a name, number, date, or short noun phrase (typically 1 to 12 words).

**Local mode**
**In local mode you cannot see the document magic chunks, and you cannot re-read them.** Local mode is for reasoning that builds on facts you have already extracted in focus mode, the question, and your prior reasoning. Call `local`, then reason.

Refer to verbatim values you extracted in focus mode by name. You do not need to re-state them. If you find you need a value you have not yet extracted, call `global` and identify the magic chunk to focus on next.

**Strategy**
Use the three modes in any order. Repeat any of them as needed, then write `<answer>`.

Three soft requirements:
1. **Use focus mode at least once.** The point of focus mode is to pull the exact value(s) into your attention before answering. Skipping focus and guessing from memory is the most common failure mode.
2. **End in local mode, naming the single value, phrase, or summary you will put inside `<answer>`.** This is the commitment step. Without it, the model often retrieves multiple values and forgets which one the question actually asks for.
3. **Don't try to recall magic chunk content in local mode.** Once you call `local`, the magic chunks are no longer visible to you. Anything you "remember" about a magic chunk you didn't focus on is a guess. If you need a value you haven't extracted, call `global` to pick the magic chunk to focus on next.

Examples of valid orders:
- local → global → focus → local → answer. **Typical shape for most questions**: plan, locate, extract, conclude.
- global → focus → local → answer. Short factual / needle-in-haystack: the target magic chunk is obvious from the question.
- global → focus → global → focus → local → answer. Multi-fact, separate magic chunks.
- global → focus → local → global → focus → local → answer. Extract, sanity-check, fetch what's still missing, commit.

"""


def messages(segments, question):
    msgs = semi.messages(segments, question)
    msgs[1] = {"role": "user", "content": BOOTSTRAP + "\n\n" + INSTRUCTION + ANSWER_SPEC}
    return msgs


@dataclass(frozen=True)
class State:
    mode: str = GLOBAL
    chunks: tuple = ()


class StateMachine:
    def __init__(self, family, num_chunks):
        self.family, self.n = family, num_chunks
        self.state = State()
        self.scanner = CallScanner(family)
        self.counts = {"global": 0, "focus": 0, "focus_valid": 0, "local": 0, "other": 0}

    def feed(self, data):
        call = self.scanner.feed(data)
        if call is not None:
            name, body = call
            if name == "focus":
                self.counts["focus"] += 1
                raw = call_args(self.family, body).get("magic_chunks", "")
                try:
                    ids = tuple(sorted({int(x) for x in raw.replace('"', "").split(",") if x.strip()}))
                except ValueError:
                    ids = ()
                if ids and all(1 <= k <= self.n for k in ids):
                    self.counts["focus_valid"] += 1
                    self.state = State(FOCUS, ids)
            elif name == "local":
                self.counts["local"] += 1
                self.state = State(LOCAL)
            elif name == "global":
                self.counts["global"] += 1
                self.state = State()
            else:
                self.counts["other"] += 1
        return self.state

    def stats(self):
        c = self.counts
        return {"calls": c["global"] + c["focus"] + c["local"], "other_calls": c["other"], "global_calls": c["global"],
                "focus_calls": c["focus"], "focus_valid": c["focus_valid"], "local_calls": c["local"]}


class Policy:
    name = "da-v2-tools-think"
    thinking = True
    exit_text = "\n<answer>"

    def render(self, tokenizer, context, question):
        segments = segment(context, tokenizer, base.CHUNK_TARGET_TOKENS, base.CHUNK_CAP_TOKENS)
        tools = [GET_CHUNK] + MODE_TOOLS
        text = tokenizer.apply_chat_template(messages(segments, question), tools=tools, tokenize=False,
                                             add_generation_prompt=True, enable_thinking=True)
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
        forced = {t["function"]["name"]: response_text(tokenizer, messages(["C"], "Q"), tools, t["function"]["name"],
                                                       {"magic_chunks": "1"} if t["function"]["name"] == "focus" else {},
                                                       RESPONSE)
                  for t in MODE_TOOLS + [GET_CHUNK]}
        return Rendered(text, spans, segments, {"num_chunks": len(segments), **continuation_info(tokenizer, forced)})

    def new_state_machine(self, layout):
        return StateMachine(layout["info"]["family"], layout["info"]["num_chunks"])

    def new_controller(self, layout, token_bytes):
        return ForcedResponses(layout["info"], token_bytes)

    def visible_prompt_spans(self, state, layout):
        return base.visible_spans(state.mode, state.chunks, layout)


POLICY = Policy()
