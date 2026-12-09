"""DA state machine and mask policies (paper Sec. 2.3 and App. B).

The state machine reads the model's output as a byte stream, so tags split across tokens
in any way parse identically. It starts in global mode, transitions on the closing ">" of
an opening `<focus magic_chunks="...">` or `<local>` tag, and reverts to global on the
matching closing tag. `<global>` and `<answer>` are prompting structure only.

A policy maps (state, prompt layout) to the prompt token spans visible to the next query;
generated tokens are always visible. Policies are registered by name so the vLLM hook,
offline accounting and tests all resolve the same object.
"""
import re
from dataclasses import dataclass, field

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


@dataclass(frozen=True)
class PromptLayout:
    """Token-index regions of a DA prompt; spans are half-open [start, end)."""

    prompt_len: int
    sink_end: int
    tail_start: int
    chunk_spans: tuple

    @property
    def num_chunks(self):
        return len(self.chunk_spans)

    def to_dict(self):
        return {
            "prompt_len": self.prompt_len,
            "sink_end": self.sink_end,
            "tail_start": self.tail_start,
            "chunk_spans": [list(s) for s in self.chunk_spans],
        }

    @classmethod
    def from_dict(cls, d):
        return cls(d["prompt_len"], d["sink_end"], d["tail_start"], tuple(tuple(s) for s in d["chunk_spans"]))


@dataclass
class FocusAttempt:
    tag: str
    chunks: tuple
    valid: bool


@dataclass
class DAStateMachine:
    num_chunks: int
    state: State = State()
    focus_attempts: list = field(default_factory=list)
    _tag: str = None

    def feed(self, data: bytes) -> State:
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
            self.focus_attempts.append(FocusAttempt(tag, ids, valid))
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


class DAPolicy:
    """Paper policy: sink + tail (+ named chunks in focus) stay visible; global sees all."""

    name = "da"
    masks = True

    def new_state_machine(self, num_chunks):
        return DAStateMachine(num_chunks)

    def visible_prompt_spans(self, state, layout):
        if state.mode == GLOBAL:
            return [(0, layout.prompt_len)]
        spans = [(0, layout.sink_end)]
        if state.mode == FOCUS:
            spans += [layout.chunk_spans[k - 1] for k in state.chunks]
        spans.append((layout.tail_start, layout.prompt_len))
        return merge_spans(spans)


class NoMaskPolicy(DAPolicy):
    """DAnm: same parsing (for logging), full causal attention."""

    name = "none"
    masks = False

    def visible_prompt_spans(self, state, layout):
        return [(0, layout.prompt_len)]


POLICIES = {p.name: p for p in (DAPolicy(), NoMaskPolicy())}


def get_policy(name):
    return POLICIES[name]


def merge_spans(spans):
    out = []
    for s, e in sorted(x for x in spans if x[1] > x[0]):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def span_tokens(spans):
    return sum(e - s for s, e in spans)


def kept_blocks(prompt_spans, num_tokens, prompt_len, block_size):
    """Block indices the query at position num_tokens-1 reads: prompt spans rounded outward,
    plus every block holding generated tokens (the response so far, including the query)."""
    blocks = set()
    for s, e in prompt_spans:
        blocks.update(range(s // block_size, (e - 1) // block_size + 1))
    if num_tokens > prompt_len:
        blocks.update(range(prompt_len // block_size, (num_tokens - 1) // block_size + 1))
    return sorted(blocks)


def kept_block_tokens(prompt_spans, num_tokens, prompt_len, block_size):
    """Tokens the block-aligned kernel reads for that query: len(kept_blocks) blocks, the last one
    filled up to the query; computed from block ranges without listing the blocks."""
    ranges = sorted((s // block_size, (e - 1) // block_size) for s, e in prompt_spans if e > s)
    if num_tokens > prompt_len:
        ranges = sorted(ranges + [(prompt_len // block_size, (num_tokens - 1) // block_size)])
    count, hi = 0, -1
    for a, b in ranges:
        if b > hi:
            count += b - max(a, hi + 1) + 1
            hi = b
    return (count - 1) * block_size + (num_tokens - 1) % block_size + 1
