"""The contract between the fixed harness and an editable policy file (policy.py, policies/*.py).

A policy decides how a context and a question become a prompt and what the model sees while it
decodes. The harness owns everything that scores it: the vanilla arm, sampling, the answer format
and its extraction, the judge, the accounting and the statistics. A policy file defines POLICY,
an object with

  name: str
  render(tokenizer, context, question) -> Rendered
  with_options(**options) -> a policy object   (optional; arm spec "<file>#key=value,...")
  exit_text: str   (optional; what the harness forces when its guard or read budget ends a
      response, before the answer; default "\n<answer>")
  new_state_machine(layout) -> an object with .state and feed(data: bytes) -> state; state.mode is
      a str (logged per token); an optional stats() -> dict of JSON values is logged per response
  visible_prompt_spans(state, layout) -> [(start, end)]: the prompt token spans the next query may
      attend to (generated tokens are always visible)
  new_controller(layout, token_bytes) -> None or f(output_ids, logits) -> logits   (optional)

`layout` is the JSON dict built by render_checked: {"prompt_len", "spans": {name: [start, end]}
(token indices of Rendered.spans), "info": Rendered.info, "post_context_tokens", "content": the
[start, end) token spans lying wholly inside the located segment texts (the only prompt tokens
closedbook.accounting does not charge), "question_start": the token at the first occurrence of the
question outside the segment texts}. Masks apply to decode steps only: the query of the first
output token is the last prompt token, computed in the (causal) prefill.

Every prompt is checked (render_checked): the context is delivered losslessly (the segments
partition it and appear in order in the text, up to the leading and trailing whitespace some chat
templates trim from message content), the question and one of the harness's answer
specifications (ANSWER_SPECS) appear verbatim, and piecewise tokenization at the span boundaries
equals whole-text tokenization, so span token indices address exactly the served token ids.
Spans whose name starts with "~" are soft: they need not fall on token boundaries and map to the
tokens they overlap. post_context_tokens counts the prompt tokens after the end of the last
segment: they saw the whole context during the prefill (the "leaky" channel). The mask applied
inside vLLM is cross-checked against the harness's offline replay (closedbook.accounting.replay_policy).
"""
import hashlib
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .prompts import DA_INSTRUCTION_PROMPT, VANILLA_INSTRUCTION_PROMPT

ANSWER_SPEC = DA_INSTRUCTION_PROMPT[DA_INSTRUCTION_PROMPT.index("**Answer**"):]
ANSWER_SPECS = (ANSWER_SPEC, VANILLA_INSTRUCTION_PROMPT[VANILLA_INSTRUCTION_PROMPT.index("**Answer**"):])


@dataclass
class Rendered:
    text: str
    spans: dict  # name -> (char start, char end), half-open
    segments: list  # the context pieces, in order; "".join(segments) == context
    info: dict = field(default_factory=dict)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


_LOADED = {}


EDITABLE_IMPORTS = {"re", "math", "dataclasses", "functools", "itertools", "collections", "bisect", "heapq", "string",
                    "typing", "closedbook.policy_api", "closedbook.segmenter"}
_FORBIDDEN_NAMES = {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "globals", "locals",
                    "vars", "getattr", "setattr", "delattr", "load_policy"}
# The state machine may resolve pointers the model states in full (chunk numbers, exact quotes) but
# may not score, rank or fuzzily match document text against the output.
# These names serve only such scoring (idf, vector norms, term counts); hand-written scoring without
# them is not caught here and is forbidden all the same.
_SCORING_NAMES = {"math": {"log", "log2", "log10", "log1p", "exp", "sqrt", "hypot", "dist"},
                  "collections": {"Counter"}}


def check_policy_source(path):
    """Raise unless the editable policy file is closed over its arguments: imports only from
    EDITABLE_IMPORTS, no file, eval or reflection builtins, no dunder attribute access, none of the
    scoring primitives in _SCORING_NAMES. Rendering
    and decoding run in different processes, so this also rules out passing the question or the
    document from render to the state machine or controller through the file system, and reading
    the data, the judgments or other outputs."""
    import ast

    tree = ast.parse(Path(path).read_text(), str(path))
    modules = {a.asname or a.name: a.name for node in ast.walk(tree) if isinstance(node, ast.Import)
               for a in node.names if a.name in _SCORING_NAMES}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad = [a.name for a in node.names if a.name not in EDITABLE_IMPORTS]
        elif isinstance(node, ast.ImportFrom):
            bad = [] if node.level == 0 and node.module in EDITABLE_IMPORTS else [node.module or "."]
            bad += [f"{node.module}.{a.name}" for a in node.names if a.name in _SCORING_NAMES.get(node.module, ())]
        elif (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in modules
              and node.attr in _SCORING_NAMES[modules[node.value.id]]):
            bad = [f"{modules[node.value.id]}.{node.attr}"]
        elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            bad = [node.id]
        elif isinstance(node, ast.alias) and node.name in _FORBIDDEN_NAMES:
            bad = [node.name]
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            bad = [node.attr]
        else:
            continue
        if bad:
            raise ValueError(f"{path}:{node.lineno}: {bad[0]!r} is not allowed in the editable policy")


def load_policy(path, sha=None, options=None):
    """POLICY of a policy file, imported once per content hash, with `options` applied through its
    with_options; with sha, the file must still hold that content (a policy is identified by its
    file's sha256 and its options)."""
    path = str(Path(path).resolve())
    digest = file_sha(path)
    if sha is not None and digest != sha:
        raise RuntimeError(f"{path} changed: sha256 {digest[:12]} != {sha[:12]}")
    if digest not in _LOADED:
        name = f"da_policy_{digest[:16]}"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _LOADED[digest] = module.POLICY
    if not options:
        return _LOADED[digest]
    key = (digest, tuple(sorted(options.items())))
    if key not in _LOADED:
        base = _LOADED[digest]
        if not hasattr(base, "with_options"):
            raise ValueError(f"{path} takes no options (no with_options)")
        _LOADED[key] = base.with_options(**options)
    return _LOADED[key]


def parse_options(text):
    """"k=v,k=v" -> {k: v} with integer values as int."""
    out = {}
    for part in filter(None, (text or "").split(",")):
        k, _, v = part.partition("=")
        if not k or not v:
            raise ValueError(f"malformed option {part!r}")
        out[k] = int(v) if v.lstrip("-").isdigit() else v
    return out


def format_options(options):
    return ",".join(f"{k}={options[k]}" for k in sorted(options))


def _encode(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def _content_ranges(r):
    """Char ranges of the segment texts located in order in the prompt (the free document tokens)."""
    pos, ranges = 0, []
    for k, seg in enumerate(r.segments):
        needle = seg.strip()  # chat templates may trim message content (Qwen does)
        at = r.text.find(needle, pos)
        if at < 0:
            raise ValueError(f"segment {k + 1} not found in order in the prompt")
        if needle:
            ranges.append((at, at + len(needle)))
        pos = at + len(needle)
    return ranges, pos


QUESTION_PLACEHOLDER = "\ue000QUESTION\ue000"


def check_question_invariant(policy, tokenizer, context, question):
    """Raise unless the policy's render depends on the question only through its verbatim
    occurrences: rendering with a placeholder question and substituting the question back must
    give the same text, span positions, segments and info. So no question-conditioned
    computation over the document (ranking, selection, reordering, summaries) happens outside
    the model, where no attended token would pay for it."""
    r = policy.render(tokenizer, context, question)
    p = policy.render(tokenizer, context, QUESTION_PLACEHOLDER)
    if p.text.replace(QUESTION_PLACEHOLDER, question) != r.text:
        raise ValueError("the rendered text depends on the question beyond its verbatim occurrences")
    if p.segments != r.segments or p.info != r.info or set(p.spans) != set(r.spans):
        raise ValueError("the segments, info or span names depend on the question")
    occ, at = [], p.text.find(QUESTION_PLACEHOLDER)
    while at >= 0:
        occ.append(at + len(QUESTION_PLACEHOLDER))
        at = p.text.find(QUESTION_PLACEHOLDER, at + 1)
    shift = len(question) - len(QUESTION_PLACEHOLDER)

    def to_real(x):
        return x + shift * sum(e <= x for e in occ)

    for name, (s, e) in p.spans.items():
        if (to_real(s), to_real(e)) != tuple(r.spans[name]):
            raise ValueError(f"span {name} moves with the question beyond its length")


def render_checked(policy, tokenizer, context, question, strict=False):
    """(token ids, layout) of the policy's prompt, after the checks in the module docstring;
    strict (the harness applies it to the editable policy.py) adds check_question_invariant and
    requires every occurrence of the question to follow the last document token."""
    if strict:
        check_question_invariant(policy, tokenizer, context, question)
    r = policy.render(tokenizer, context, question)
    if "".join(r.segments) != context:
        raise ValueError("segments do not partition the context")
    ranges, context_end = _content_ranges(r)
    if question not in r.text or not any(spec in r.text for spec in ANSWER_SPECS):
        raise ValueError("the question and one of ANSWER_SPECS must appear verbatim in the prompt")
    hard = {n: v for n, v in r.spans.items() if not n.startswith("~")}
    bounds = sorted({0, len(r.text), *(x for span in hard.values() for x in span)})
    if bounds[0] < 0 or bounds[-1] > len(r.text) or any(not 0 <= x <= len(r.text) for v in r.spans.values() for x in v):
        raise ValueError("span out of the prompt text")
    ids, at = [], {}
    for a, b in zip(bounds, bounds[1:]):
        at[a] = len(ids)
        ids += _encode(tokenizer, r.text[a:b])
    at[len(r.text)] = len(ids)
    enc = tokenizer(r.text, add_special_tokens=False, return_offsets_mapping=True)
    if ids != enc["input_ids"]:
        raise ValueError("piecewise tokenization at the span boundaries differs from whole-prompt tokenization")
    ends = [e for _, e in enc["offset_mapping"]]

    def token_at(char):  # index of the first token ending after `char`
        import bisect

        return bisect.bisect_right(ends, char)

    spans = {n: [at[s], at[e]] for n, (s, e) in hard.items()}
    for n, (s, e) in r.spans.items():
        if n.startswith("~"):
            spans[n] = [token_at(s), token_at(e - 1) + 1 if e > s else token_at(s)]
    content, k = [], 0
    for a, b in ranges:  # tokens lying wholly inside a segment's text
        while k < len(ids) and enc["offset_mapping"][k][0] < a:
            k += 1
        first = k
        while k < len(ids) and enc["offset_mapping"][k][1] <= b:
            k += 1
        if k > first:
            content.append([first, k])
    occurrences, at = [], r.text.find(question)
    while at >= 0:  # the question as prompt text, not as document text
        if not any(a < at + len(question) and at < b for a, b in ranges):
            occurrences.append(at)
        at = r.text.find(question, at + 1)
    if not occurrences:
        raise ValueError("the question appears only inside the document text")
    if strict and ranges and occurrences[0] < ranges[-1][1]:
        raise ValueError("the question precedes the end of the document: the document tokens (free) would be "
                         "encoded knowing the question; the harness fixes the question after the document")
    q = occurrences[0]
    layout = {"prompt_len": len(ids), "spans": spans, "info": r.info,
              "post_context_tokens": len(ids) - token_at(context_end - 1) - 1,
              "content": content, "question_start": token_at(q)}
    return ids, layout


def check_spans(spans, prompt_len):
    """Merged, sorted spans within [0, prompt_len); raises on a malformed span."""
    out = []
    for s, e in sorted(spans):
        if not (0 <= s <= e <= prompt_len):
            raise ValueError(f"visible span {(s, e)} outside the prompt [0, {prompt_len})")
        if e == s:
            continue
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out
