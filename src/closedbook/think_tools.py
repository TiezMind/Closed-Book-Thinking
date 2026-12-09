"""Tool calls inside one decoded response, for policies that expose an operation as a tool in the
model's native tool format (thinking-mode arms, protocol t1).

No tool runs. When the model completes a call, the policy's controller forces the template's own
tool-response tokens (the rest of the turn, the tool turn and the next generation prompt, exactly
as the chat template renders them after that call), so the model continues in the same request:
its KV cache, the policy's mask and the accounting stay those of one response. The forced tokens
are decoded one per step under the policy's mask and are counted like any other output token.

Forced tokens may include the template's stop tokens (Qwen's <|im_end|>, Gemma's
<|tool_response>); those are listed in the layout info "nonstop_ids", the harness then runs the
request with EOS ignored and only the other stop ids (closedbook.harness.continuation_stops), and the
controller forces "terminal_id" wherever the model itself samples a nonstop id outside a forced
response (the step where it would have stopped).
"""
import re

from .harness import END_OF_TURN, stop_ids
from .transcript import template_family

# (open, close) of a tool call in each chat-template family's output.
CALL_MARKERS = {"qwen": ("<tool_call>", "</tool_call>"), "gemma4": ("<|tool_call>", "<tool_call|>")}
_QWEN_NAME = re.compile(r"<function=([A-Za-z0-9_]+)>")
_GEMMA_NAME = re.compile(r"call:([A-Za-z0-9_]+)\{")


def call_name(family, body):
    m = (_QWEN_NAME if family == "qwen" else _GEMMA_NAME).search(body)
    return m.group(1) if m else None


def call_args(family, body):
    """{parameter: string value} of a call body (best effort; for statistics only)."""
    if family == "qwen":
        return {k: v.strip("\n") for k, v in re.findall(r"<parameter=([A-Za-z0-9_]+)>(.*?)</parameter>", body, re.DOTALL)}
    return dict(re.findall(r'([A-Za-z0-9_]+):<\|"\|>(.*?)<\|"\|>', body, re.DOTALL))


def response_text(tokenizer, messages, tools, name, arguments, content):
    """The template's text after a call `name(arguments)` that follows `messages`: the end of the
    call's turn, the tool response `content` and the next generation prompt (thinking enabled)."""
    family = template_family(tokenizer)
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": name, "arguments": arguments}}]}
    tool = {"role": "tool", "tool_call_id": "call_1", "name": name, "content": content}
    text = tokenizer.apply_chat_template(messages + [call, tool], tools=tools, tokenize=False,
                                         add_generation_prompt=True, enable_thinking=True)
    close = CALL_MARKERS[family][1]
    return text[text.rindex(close) + len(close):]


def continuation_info(tokenizer, forced):
    """Layout info of a policy that forces forced[name] (text) after each completed call of tool
    `name` (Gemma's tool response names the tool, so each tool has its own); a call of any other
    name gets the first tool's."""
    family = template_family(tokenizer)
    if isinstance(forced, str):  # one response for every tool (policy files written before per-tool responses)
        forced = {"": forced}
    responses = {name: tokenizer(text, add_special_tokens=False)["input_ids"] for name, text in forced.items()}
    stops = stop_ids(tokenizer, family)
    nonstop = sorted(set().union(*responses.values()) & set(stops))
    eot = tokenizer.convert_tokens_to_ids(END_OF_TURN[family])
    terminal = eot if eot not in nonstop else next(i for i in stops if i not in nonstop)
    return {"family": family, "responses": responses, "default_tool": next(iter(forced)), "nonstop_ids": nonstop,
            "terminal_id": terminal}


class ForcedStart:
    """A controller that forces `ids` as the first output tokens, then nothing."""

    def __init__(self, ids):
        self.ids = list(ids)

    def __call__(self, output_ids, logits):
        n = len(output_ids)
        if n < len(self.ids):
            logits.fill_(float("-inf"))
            logits[self.ids[n]] = 0.0
        return logits


class CallScanner:
    """Completed tool calls in an output byte stream: feed(data) returns (name, body) when this
    token closes a call, else None."""

    def __init__(self, family):
        self.family = family
        self.open, self.close = (m.encode() for m in CALL_MARKERS[family])
        self.tail, self.body = b"", None

    def feed(self, data):
        self.tail = (self.tail + data)[-max(len(self.open), len(self.close)):]
        if self.body is None:
            if self.tail.endswith(self.open):
                self.body = b""
            return None
        self.body += data
        if self.body.endswith(self.close):
            body = self.body[: -len(self.close)].decode("latin-1")
            self.body = None
            return call_name(self.family, body), body
        return None


class ForcedResponses:
    """The controller of a continuation policy: it forces info["start_ids"] (if any) as the first
    output tokens; after every completed tool call it forces that tool's info["responses"]; where
    the model samples a nonstop id outside a forced response it forces info["terminal_id"].

    Its decisions are a function of the output alone, whatever the call history: vLLM rebuilds a
    request's logits processor when the request re-enters the persistent batch after a step left
    unscheduled, so a new controller may first be called with several tokens already generated. The
    tokens it would have forced are recomputed from the start (a queue is advanced by the token at
    each position it covers), not taken from the positions this instance happened to see. Otherwise a
    controller rebuilt after its first forced token would force the start again."""

    def __init__(self, info, token_bytes):
        self.info, self.token_bytes = info, token_bytes
        self.scanner = CallScanner(info["family"])
        self.nonstop = set(info["nonstop_ids"])
        self.t, self.queue = 0, list(info.get("start_ids") or ())
        self.decided, self.decision = None, None

    def __call__(self, output_ids, logits):
        decision = self.decide(output_ids)
        if decision is not None:
            logits.fill_(float("-inf"))
            logits[decision] = 0.0
        return logits

    def decide(self, output_ids):
        """The token forced after output_ids (the tokens generated so far), or None."""
        n = len(output_ids)
        if n != self.decided:
            while self.t < n:
                tok = output_ids[self.t]
                if self.queue:  # a forced position, whether or not this instance was called at it
                    if self.queue[0] == tok:
                        self.queue.pop(0)
                    self.t += 1
                    self.scanner.feed(self.token_bytes[tok])
                    continue
                if tok in self.nonstop:
                    self.queue = [self.info["terminal_id"]]
                call = self.scanner.feed(self.token_bytes[tok])
                if call is not None:
                    r = self.info["responses"]
                    self.queue = list(r.get(call[0]) or r[self.info["default_tool"]])
                self.t += 1
            self.decided, self.decision = n, (self.queue[0] if self.queue else None)
        return self.decision
