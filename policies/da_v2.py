"""DA with the v2 delivery text: the reproduction's Declarative Attention policy (paper Sec. 2, App. B, F).

The context is split into magic chunks of about 2K tokens and delivered as one simulated
get_magic_chunk tool call per chunk, through the model's own chat template; the question and the
DA instruction follow in a final user turn. While decoding, `<focus magic_chunks="K,...">` shows
only the attention sink, the named chunks and the tail (the final user turn onward), `<local>` only
the sink and the tail, and `<global>` (the default) the whole prompt. Generated tokens are always
visible.

Options (arm spec `policies/da_v2.py#key=value,...`; the defaults are the reproduction's v2):
  layout=leaky    question and instructions after the context (the tail saw the context in prefill)
  layout=sealed   question and instructions in the first user turn, before the context; the only
                  prompt tokens after the context are the generation prompt (Qwen: 8, Gemma: 0).
                  Always visible: everything before magic chunk 1 (system, tools, question) and
                  the tail.
  global_view=full      global mode sees the whole prompt
  global_view=landmark  global mode sees the always-visible spans plus the first
                        `landmark_tokens` (default 64) tokens of every chunk region (the tool-call
                        boilerplate naming the chunk and the start of its text)
  global_view=index     an extractive index (chunk number and first `index_words` words of each
                        chunk, default 24) is delivered before the chunks; global mode sees the
                        always-visible spans plus the index
  global_view=tail      global mode sees only the always-visible spans (as local mode)
visible_spans() is the pure definition of what a query sees; the training side builds its mask
from it (closedbook.protocol.kept_blocks turns spans into KV blocks).

closedbook.policy_api states the contract and what the harness checks.
"""
import re
from dataclasses import dataclass, field

from closedbook.policy_api import ANSWER_SPEC, Rendered
from closedbook.segmenter import segment

SINK_TOKENS = 16
CHUNK_TARGET_TOKENS, CHUNK_CAP_TOKENS = 2048, 2560

SYSTEM_PROMPT = "You are a helpful assistant."

# App. F describes but does not print the bootstrap user turn and the tool description; this is
# the reproduction's v2 wording, chosen on its prompt-dev draw (it removed Qwen3.6-27B's attempts
# to call the tool again while answering).
BOOTSTRAP = (
    "Please retrieve the document one magic chunk at a time using the `get_magic_chunk` tool, starting from "
    "magic chunk 1. After the last magic chunk I will ask a question about the document; answer it in a single "
    "reply, without tool calls, and keep writing until you have given the final `<answer>`."
)
TOOL_DESCRIPTION = (
    "Retrieve one magic chunk of the document. Magic chunks are arbitrary retrieval units that do not align "
    "with the document's own sections or chapters. This tool only delivers the document, once and in order, "
    "before the question is asked; it cannot be called while answering. To look at a magic chunk again while "
    "answering, write a `<focus>` block instead."
)
TOOL = {
    "type": "function",
    "function": {
        "name": "get_magic_chunk",
        "description": TOOL_DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {
                "magic_chunk": {"type": "integer", "description": "The 1-based index of the magic chunk to retrieve."}
            },
            "required": ["magic_chunk"],
        },
    },
}

INSTRUCTION = """**Question**
{question}

**Instructions**
Answer the question above using only the retrieved document. Each `get_magic_chunk` response above is one magic chunk of the document, in order from magic chunk 1. Magic chunks are arbitrary retrieval splits and do not align with the document's own sections or chapters. The document is now fully retrieved. Do not call `get_magic_chunk` again.

Reason through the magic chunks using three modes. Use the `<answer>` tag to output your final answer, e.g., `<answer>...</answer>`.

| Mode | What you can see | Use it when |
| --- | --- | --- |
| `<global>` (default) | all magic chunks | ...you're identifying which magic chunk to focus on next. |
| `<focus magic_chunks="K">` | only magic chunk K (plus values you've already extracted) | ...you're pulling a verbatim value out of magic chunk K. |
| `<local>` | only values you've already extracted (no magic chunks) | ...you're planning over the question, or synthesizing values you've already extracted. |

**Global mode (default)**
Use global mode to identify the next magic chunk to examine. Briefly explain why the magic chunk is relevant. Do not reason about the answer itself in global mode.

**Focus mode**
Switch to focus mode to examine a specific magic chunk and extract facts.

Syntax: `<focus magic_chunks="K">VALUE</focus>` (or `<focus magic_chunks="K,M">`, `<focus magic_chunks="K,M,N">` for multiple magic chunks).

VALUE is the answer the magic chunk provides: a name, number, date, or short noun phrase (typically 1 to 12 words).

When the document was delivered without any magic chunk retrievals (short document, inline only), this tag is unavailable.

**Local mode**
**In local mode you cannot see the document magic chunks, and you cannot re-read them.** Local mode is for reasoning that builds on facts you have already extracted via earlier `<focus>` blocks, the question, and your prior reasoning.

Syntax: `<local>your reasoning here</local>`

Refer to verbatim values you extracted in earlier focus blocks by name. You do not need to re-state them. If you find you need a value you have not yet extracted, close the `<local>` block, open `<global>`, and identify the magic chunk to focus on next.

**Strategy**
Use `<global>`, `<focus ...>`, and `<local>` in any order. Repeat any of them as needed, then write `<answer>`.

Three soft requirements:
1. **Use at least one `<focus>` block.** The point of focus mode is to pull the exact value(s) into your attention before answering. Skipping focus and guessing from memory is the most common failure mode.
2. **End with a `<local>` block that names the single value, phrase, or summary you will put inside `<answer>`.** This is the commitment step. Without it, the model often retrieves multiple values and forgets which one the question actually asks for.
3. **Don't try to recall magic chunk content in `<local>`.** Once you open `<local>`, the magic chunks are no longer visible to you. Anything you "remember" about a magic chunk you didn't focus on is a guess. If you need a value you haven't extracted, close `</local>` and go back to `<global>` to pick the magic chunk to focus on next.

Examples of valid orders:
- `<local>` → `<global>` → `<focus>` → `<local>` → `<answer>`. **Typical shape for most questions**: plan, locate, extract, conclude.
- `<global>` → `<focus>` → `<local>` → `<answer>`. Short factual / needle-in-haystack: the target magic chunk is obvious from the question.
- `<global>` → `<focus>` → `<global>` → `<focus>` → `<local>` → `<answer>`. Multi-fact, separate magic chunks.
- `<global>` → `<focus>` → `<local>` → `<global>` → `<focus>` → `<local>` → `<answer>`. Extract, sanity-check, fetch what's still missing, commit.

"""


# Regions are located on template markers: the k-th chunk marker opens magic chunk k, the last
# tail marker opens the final user turn.
MARKERS = {
    # One assistant turn per tool call; tool responses render as user turns.
    "qwen": (re.compile(r"<\|im_start\|>assistant\n"), re.compile(r"<\|im_start\|>user\n")),
    # All tool calls and responses share one model turn, delimited by <|tool_call>.
    "gemma4": (re.compile(r"<\|tool_call>"), re.compile(r"<\|turn>user\n")),
}


def template_family(tokenizer):
    template = tokenizer.chat_template or ""
    if "<|im_start|>" in template:
        return "qwen"
    if "<|turn>" in template and "<|tool_call>" in template:
        return "gemma4"
    raise ValueError("unsupported chat template")


SEALED_BOOTSTRAP = (
    "Please retrieve the document one magic chunk at a time using the `get_magic_chunk` tool, starting from "
    "magic chunk 1. The document has {n} magic chunks. After the last magic chunk, answer the question below in a "
    "single reply, without tool calls, and keep writing until you have given the final `<answer>`."
)
SEALED_INSTRUCTION_EDITS = (
    ("Each `get_magic_chunk` response above is one magic chunk", "Each `get_magic_chunk` response below is one magic chunk"),
    ("The document is now fully retrieved. Do not call `get_magic_chunk` again.",
     "Once the last magic chunk is retrieved, do not call `get_magic_chunk` again."),
)


def index_text(segments, words):
    lines = [f"[{k}] " + " ".join(seg.split()[:words]) + " ..." for k, seg in enumerate(segments, 1)]
    return "Index of the magic chunks (the first words of each):\n" + "\n".join(lines)


def messages(segments, question, layout="leaky", index=None):
    question_turn = INSTRUCTION.replace("{question}", question) + ANSWER_SPEC
    if layout == "sealed":
        instruction = question_turn
        for a, b in SEALED_INSTRUCTION_EDITS:
            if a not in instruction:
                raise ValueError(f"sealed edit anchor missing: {a!r}")
            instruction = instruction.replace(a, b)
        first = SEALED_BOOTSTRAP.format(n=len(segments)) + "\n\n" + instruction
    else:
        first = BOOTSTRAP
    if index is not None:
        first = first + "\n\n" + index
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": first}]
    for i, seg in enumerate(segments, 1):
        call = {"name": "get_magic_chunk", "arguments": {"magic_chunk": i}}
        msgs.append({"role": "assistant", "content": "",
                     "tool_calls": [{"id": f"call_{i}", "type": "function", "function": call}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "name": "get_magic_chunk",
                     "content": f"Magic Chunk {i}\n{seg}"})
    if layout != "sealed":
        msgs.append({"role": "user", "content": question_turn})
    return msgs


GLOBAL, FOCUS, LOCAL = "global", "focus", "local"
_FOCUS_OPEN = re.compile(r"<focus\s+magic_chunks\s*=\s*([\"'])([^\"'<>]*)\1\s*>")
_ID_LIST = re.compile(r"\s*[0-9]+\s*(?:,\s*[0-9]+\s*)*")
_FOCUS_CLOSE = re.compile(r"</focus\s*>")
_LOCAL_OPEN = re.compile(r"<local\s*>")
_LOCAL_CLOSE = re.compile(r"</local\s*>")
_FOCUS_PREFIX = re.compile(r"<focus[\s>]")
MAX_TAG_CHARS = 512


@dataclass(frozen=True)
class State:
    mode: str = GLOBAL
    chunks: tuple = ()


@dataclass
class StateMachine:
    """Reads the output as a byte stream (latin-1), so tags split across tokens parse the same. A
    mode opens on the closing ">" of `<focus magic_chunks="...">` or `<local>` and reverts to global
    on the matching closing tag; a focus tag naming no valid chunk is recorded and ignored.
    `<global>` and `<answer>` are prompting structure only."""

    num_chunks: int
    state: State = State()
    focus_attempts: list = field(default_factory=list)  # (tag, chunks, valid)
    _tag: str = None

    def feed(self, data):
        for ch in data.decode("latin-1"):
            if ch == "<":
                self._tag = ch
            elif self._tag is not None:
                self._tag += ch
                if ch == ">":
                    self._on_tag(self._tag)
                    self._tag = None
                elif len(self._tag) > MAX_TAG_CHARS:
                    self._tag = None
        return self.state

    def _on_tag(self, tag):
        m = _FOCUS_OPEN.fullmatch(tag)
        if m or _FOCUS_PREFIX.match(tag):
            ids = ()
            if m and _ID_LIST.fullmatch(m.group(2)):
                ids = tuple(sorted({int(x) for x in m.group(2).split(",")}))
            valid = bool(ids) and all(1 <= k <= self.num_chunks for k in ids)
            self.focus_attempts.append((tag, ids, valid))
            if valid:
                self.state = State(FOCUS, ids)
        elif _LOCAL_OPEN.fullmatch(tag):
            self.state = State(LOCAL)
        elif _FOCUS_CLOSE.fullmatch(tag):
            if self.state.mode == FOCUS:
                self.state = State()
        elif _LOCAL_CLOSE.fullmatch(tag):
            if self.state.mode == LOCAL:
                self.state = State()

    def stats(self):
        return {"focus_attempts": len(self.focus_attempts), "focus_valid": sum(v for _, _, v in self.focus_attempts)}


def visible_spans(mode, chunks, layout, global_view="full", landmark_tokens=64):
    """Prompt token spans [(start, end)] visible to the next query in `mode` with focus set
    `chunks`, for a layout of this policy (render_checked). Generated tokens are always visible
    and not included. Pure: depends only on its arguments."""
    P, s = layout["prompt_len"], layout["spans"]
    first = s["chunk:1"][0]
    always = [tuple(s["head"])] if "head" in s else [(0, min(SINK_TOKENS, first))]
    if s["tail"][1] > s["tail"][0]:
        always.append(tuple(s["tail"]))
    if mode == GLOBAL:
        if global_view == "full":
            return [(0, P)]
        if global_view == "landmark":
            n = layout["info"]["num_chunks"]
            return always + [(s[f"chunk:{k}"][0], min(s[f"chunk:{k}"][1], s[f"chunk:{k}"][0] + landmark_tokens))
                             for k in range(1, n + 1)]
        if global_view == "index":
            return always + [tuple(s["~index"])]
        if global_view == "tail":
            return always
        raise ValueError(f"unknown global_view {global_view!r}")
    if mode == FOCUS:
        return always + [tuple(s[f"chunk:{k}"]) for k in chunks]
    return always


class Policy:
    name = "da-v2"
    exit_text = "\n<local>\n<answer>"
    OPTIONS = {"layout": ("leaky", "sealed"), "global_view": ("full", "landmark", "index", "tail"),
               "landmark_tokens": int, "index_words": int}

    def __init__(self, layout="leaky", global_view="full", landmark_tokens=64, index_words=24):
        self.options = {"layout": layout, "global_view": global_view, "landmark_tokens": landmark_tokens,
                        "index_words": index_words}
        for k, v in self.options.items():
            allowed = self.OPTIONS[k]
            if (isinstance(allowed, tuple) and v not in allowed) or (allowed is int and not isinstance(v, int)):
                raise ValueError(f"option {k}={v!r} not in {allowed}")

    def with_options(self, **options):
        return Policy(**{**self.options, **options})

    def render(self, tokenizer, context, question):
        o = self.options
        segments = segment(context, tokenizer, CHUNK_TARGET_TOKENS, CHUNK_CAP_TOKENS)
        index = index_text(segments, o["index_words"]) if o["global_view"] == "index" else None
        text = tokenizer.apply_chat_template(messages(segments, question, o["layout"], index), tools=[TOOL],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
        chunk_marker, tail_marker = MARKERS[template_family(tokenizer)]
        if o["layout"] == "sealed":
            starts = [m.start() for m in chunk_marker.finditer(text)]
            # Qwen's generation prompt is another assistant turn; Gemma continues the model turn.
            tail = starts.pop() if len(starts) == len(segments) + 1 else len(text)
        else:
            tail = [m.start() for m in tail_marker.finditer(text)][-1]
            starts = [m.start() for m in chunk_marker.finditer(text, 0, tail)]
        if len(starts) != len(segments):
            raise ValueError(f"found {len(starts)} chunk markers for {len(segments)} segments")
        edges = starts + [tail]
        for k, seg in enumerate(segments):
            if seg.strip()[:64] not in text[edges[k]: edges[k + 1]]:
                raise ValueError(f"segment {k + 1} not inside its chunk region")
        spans = {f"chunk:{k + 1}": (edges[k], edges[k + 1]) for k in range(len(segments))}
        spans["tail"] = (tail, len(text))
        if o["layout"] == "sealed":
            spans["head"] = (0, starts[0])
        if index is not None:
            at = text.index(index)
            spans["~index"] = (at, at + len(index))  # soft: mapped to the tokens it overlaps
        return Rendered(text, spans, segments, {"num_chunks": len(segments)})

    def new_state_machine(self, layout):
        return StateMachine(layout["info"]["num_chunks"])

    def visible_prompt_spans(self, state, layout):
        return visible_spans(state.mode, state.chunks, layout, self.options["global_view"],
                             self.options["landmark_tokens"])


POLICY = Policy()
