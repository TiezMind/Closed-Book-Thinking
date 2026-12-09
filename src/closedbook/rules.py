"""Evaluation protocols: what ends a response and what the harness forces, identically for every
arm (vanilla, policy, nomask). A protocol is part of the evaluation, never of a policy; its id
names the output directory level above the arm (outputs/harness/<model>/<split>/<protocol>/...).

  repro     the reproduction's protocol: sample until EOS or max_tokens, nothing forced.
  g1        unified stop rule and runaway guard:
              - generation stops after "</answer>": the harness forces the end-of-turn token
                right after it (a stop string would end the request one engine step late, and
                that step's reads would be counted by the engine but not by the replay);
              - loop guard: when any `loop_ngram`-token window of the response occurs for the
                `loop_repeats`-th time, the harness forces the arm's exit text (the policy's
                `exit_text`, default "\\n<answer>") and allows `answer_tokens` more tokens
                before forcing "</answer>";
              - length guard: the same exit is forced once the response is within the exit's
                length of max_tokens, so no response is cut off without an answer.
  g1-b<f>   g1 plus a read budget (acc@B): the item's budget is f times the attended tokens
            (prompt charge included, closedbook.accounting) of the reference arm (REFERENCE_ARM: vanilla in
            the loop's layout, instructions before the document and the question after it; protocol
            g1, seed 0) on that item. The prompt charge is spent before the first output token;
            the exit is forced as soon as the attended tokens so far plus a conservative estimate of the exit's own
            cost would exceed the budget. The response's actual attended tokens are reported, so
            any overshoot is visible.
  g1r       g1, and the response must contain an answer: the model's stop tokens (end of turn,
            EOS) are banned until "</answer>" is written, so a model that would end its turn
            without answering keeps writing until it answers or a guard forces the exit.
  probe     navigation probe: the response is forced to start with `<focus magic_chunks="` and
            decoded greedily for a few tokens; the chunk ids the model writes are its choice.
  cf        counterfactual answer probe: each request is forced to start with its own prefix (a
            recorded response up to its final `<answer>`, decoded under the arm's mask), then
            decoded greedily until "</answer>".
  t1        g1 in thinking mode (policies render with thinking enabled; model-card thinking
            sampling, closedbook.engine.SAMPLING_THINKING; max_tokens 32768). The guard tracks whether
            the model is inside its thinking (the family's THINK markers): "</answer>" ends the
            response only outside thinking, and a guard firing inside thinking forces the
            thinking's close before the exit text.
  t2        t1 with loop_repeats 8 (thinking re-quotes context passages while checking them).
  t2s       t2 with max_tokens 8192, the training response length (SFT traces, RL rollouts).

Guard is a pure function of the output tokens so far; the same class runs inside vLLM (as a
logits processor, closedbook.controller) and offline (replay: which guard fired, at which step).
"""
import re
from dataclasses import dataclass, replace

from .protocol import span_tokens

DEFAULT_EXIT = "\n<answer>"
CLOSE = "</answer>"
_CLOSE_BYTES = CLOSE.encode()
VANILLA = "policies/vanilla.py"  # the arm spec alias "vanilla"
REFERENCE_ARM = "policies/vanilla_semi.py"  # budgets and attended-vs-vanilla of the loop


@dataclass(frozen=True)
class Protocol:
    id: str
    stop_at_answer: bool = False
    loop_ngram: int = 0
    loop_repeats: int = 3
    length_exit: bool = False
    budget: float = None
    answer_tokens: int = 64
    prefix: str = None
    max_tokens: int = 8192
    greedy: bool = False
    require_answer: bool = False
    item_prefix: bool = False
    thinking: bool = False

    @property
    def forces(self):
        """Whether the harness's logits processor has anything to do under this protocol."""
        return bool(self.guarded or self.prefix or self.item_prefix or self.stop_at_answer or self.require_answer)

    @property
    def guarded(self):
        return bool(self.loop_ngram or self.length_exit or self.budget)

    @property
    def base(self):
        """The protocol without its budget (the reference arm's protocol)."""
        return PROTOCOLS[self.id.split("-b")[0]]


PROTOCOLS = {
    "repro": Protocol("repro"),
    "g1": Protocol("g1", stop_at_answer=True, loop_ngram=64, loop_repeats=3, length_exit=True),
    "g1r": Protocol("g1r", stop_at_answer=True, loop_ngram=64, loop_repeats=3, length_exit=True, require_answer=True),
    "cf": Protocol("cf", stop_at_answer=True, item_prefix=True, greedy=True),
    "probe": Protocol("probe", prefix='<focus magic_chunks="', max_tokens=24, greedy=True),
    "t1": Protocol("t1", stop_at_answer=True, loop_ngram=64, loop_repeats=3, length_exit=True, max_tokens=32768,
                   thinking=True),
    # t1 with a looser loop guard: thinking re-quotes passages of the context verbatim while checking
    # them, which three repeats of a 64-token window cut off (13% of Qwen3.6-27B's vanilla thinking).
    "t2": Protocol("t2", stop_at_answer=True, loop_ngram=64, loop_repeats=8, length_exit=True, max_tokens=32768,
                   thinking=True),
    # t2 at the training response length (closedbook.train.rl and SFT rows hold at most 8192 response tokens).
    "t2s": Protocol("t2s", stop_at_answer=True, loop_ngram=64, loop_repeats=8, length_exit=True, max_tokens=8192,
                    thinking=True),
}
# (open, close, inside at the first output token) of each chat-template family's thinking with
# thinking enabled: Qwen's generation prompt opens <think>; Gemma 4 opens a thought channel itself.
THINK = {"qwen": ("<think>", "</think>", True), "gemma4": ("<|channel>", "<channel|>", False)}


class ThinkTracker:
    """Whether the output so far is inside the model's thinking, from its byte stream."""

    def __init__(self, think):
        self.open, self.close = think["open"].encode(), think["close"].encode()
        self.inside, self.tail = bool(think["inside"]), b""
        self.keep = max(len(self.open), len(self.close))

    def feed(self, data):
        """Returns "open" or "close" when this token completes a marker, else None."""
        self.tail = (self.tail + data)[-self.keep:]
        if self.tail.endswith(self.close):
            self.inside = False
            return "close"
        if self.tail.endswith(self.open):
            self.inside = True
            return "open"
        return None


def think_split(think, token_bytes, output_ids):
    """{"post_start": index of the first token after the last thinking (None while the response
    ends inside thinking), "think_tokens": tokens inside thinking, markers included, "blocks":
    thinking blocks opened}."""
    tr = ThinkTracker(think)
    inside0, post, n, blocks = tr.inside, 0 if not tr.inside else None, 0, int(tr.inside)
    for t, tok in enumerate(output_ids):
        was = tr.inside
        ev = tr.feed(token_bytes[tok])
        n += was or tr.inside
        if ev == "close":
            post = t + 1
        elif ev == "open":
            post, blocks = None, blocks + 1
    return {"post_start": post, "think_tokens": n, "blocks": blocks, "inside_at_start": inside0}
_BUDGET = re.compile(r"^(?P<base>[a-z0-9]+)-b(?P<f>[0-9]*\.?[0-9]+)$")


def get_protocol(pid):
    if pid in PROTOCOLS:
        return PROTOCOLS[pid]
    m = _BUDGET.match(pid)
    if not m or m["base"] not in PROTOCOLS or not PROTOCOLS[m["base"]].guarded:
        raise ValueError(f"unknown protocol {pid!r}; known: {sorted(PROTOCOLS)} and <guarded>-b<fraction>")
    return replace(PROTOCOLS[m["base"]], id=pid, budget=float(m["f"]))


class Guard:
    """Decides, before each output token, whether the harness forces it. step(output_ids) is
    called with the tokens generated so far (t of them, t = 0, 1, ...) and returns the forced
    token id for position t, or None. Attended tokens follow closedbook.accounting.replay_policy: the
    prompt charge (which includes step 0, the last prompt token's query), then for step t >= 1 the
    visible spans of the state after t tokens plus t."""

    def __init__(self, protocol, meta, token_bytes, policy=None):
        self.p = protocol
        self.token_bytes = token_bytes
        self.policy, self.layout = policy, meta.get("layout")
        self.P = meta["prompt_len"]
        self.masked = policy is not None and meta.get("mask", False)
        self.sm = policy.new_state_machine(self.layout) if policy is not None else None
        self.exit_ids, self.close_ids = list(meta.get("exit_ids") or []), list(meta.get("close_ids") or [])
        self.think_exit_ids = list(meta.get("think_exit_ids") or self.exit_ids)
        self.think = ThinkTracker(meta["think"]) if protocol.thinking else None
        self.prefix_ids = list(meta.get("prefix_ids") or [])
        self.eos_id = meta.get("eos_id")
        self.stop_ids = list(meta.get("stop_ids") or [])
        self.tail = b""
        self.budget = meta.get("budget_tokens")
        self.max_tokens = meta.get("max_tokens") or protocol.max_tokens
        self.reserve_len = max(len(self.exit_ids), len(self.think_exit_ids)) + protocol.answer_tokens + len(self.close_ids)
        self.t = 0  # tokens consumed
        from .accounting import prompt_charges

        self.attended = prompt_charges(self.layout)["prompt_charge"]  # the prompt, then steps 1..t
        self.seen = {}
        self.forced = []  # queue of token ids still to force
        self.phase = "prefix" if self.prefix_ids else "free"
        self.answer_left = None
        self.fired = None  # (reason, step)
        self._cost_cache = {}
        self.state = self.sm.state if self.sm is not None else None
        if self.prefix_ids:
            self.forced = list(self.prefix_ids)
        self.decided, self.decision = None, None  # step() is idempotent per position

    def _visible(self, state):
        if not self.masked:
            return self.P
        try:
            return self._cost_cache[state]
        except (KeyError, TypeError):  # TypeError: an unhashable state is not cached
            from .policy_api import check_spans

            n = span_tokens(check_spans(self.policy.visible_prompt_spans(state, self.layout), self.P))
        try:
            self._cost_cache[state] = n
        except TypeError:
            pass
        return n

    def _exit_state(self):
        """The state after the exit text, from the current one (for the budget reserve)."""
        if self.sm is None:
            return None
        import copy

        sm = copy.deepcopy(self.sm)
        for tok in self.exit_ids:
            sm.feed(self.token_bytes[tok])
        return sm.state

    def _consume(self, output_ids, upto):
        n = self.p.loop_ngram
        while self.t < upto:
            if self.decided == self.t and self.decision is not None and self.forced:
                self.forced.pop(0)
            tok = output_ids[self.t]
            data = self.token_bytes[tok]
            self.tail = (self.tail + data)[-len(_CLOSE_BYTES):]
            if self.think is not None:
                self.think.feed(data)
            if self.sm is not None:
                self.state = self.sm.feed(data)
            self.t += 1
            self.attended += self._visible(self.state) + self.t
            if n and self.phase == "free" and self.t >= n:
                key = tuple(output_ids[self.t - n: self.t])
                c = self.seen[key] = self.seen.get(key, 0) + 1
                if c >= self.p.loop_repeats and self.fired is None:
                    self._fire("loop")
            if self.phase == "answer":
                self.answer_left -= 1

    def _fire(self, reason):
        self.fired = (reason, self.t)
        self.phase = "exit"
        self.forced = list(self.think_exit_ids if self.thinking else self.exit_ids)

    @property
    def thinking(self):
        return self.think is not None and self.think.inside

    def step(self, output_ids, upto=None):
        """The token forced at position upto (default len(output_ids)), or None. Decisions are made at every
        position in turn, so a guard first called with several tokens already generated decides as one called
        at each position: vLLM rebuilds a request's logits processor when the request re-enters the persistent
        batch after a step left unscheduled (closedbook.think_tools.ForcedResponses)."""
        upto = len(output_ids) if upto is None else upto
        if upto < self.t:
            raise RuntimeError("output shrank; the guard state is per request and per attempt")
        if upto == self.decided:
            return self.decision
        if self.decided is None:
            self.decision, self.decided = self._decide(), 0
        while self.decided < upto:
            self._consume(output_ids, self.decided + 1)
            self.decision, self.decided = self._decide(), self.decided + 1
        return self.decision

    def _decide(self):
        p = self.p
        if self.phase == "prefix" and not self.forced:
            self.phase = "free"
        if self.phase == "free" and self.fired is None and p.guarded:
            if p.length_exit and self.t >= self.max_tokens - self.reserve_len:
                self._fire("length")
            elif self.budget is not None:
                cur = self._visible(self.state) + self.t
                ex = self._visible(self._exit_state()) + self.t + self.reserve_len
                reserve = len(self.exit_ids) * cur + (p.answer_tokens + len(self.close_ids)) * ex
                if self.attended + reserve > self.budget:
                    self._fire("budget")
        if p.stop_at_answer and self.eos_id is not None and self.tail == _CLOSE_BYTES and self.t > 0 and not self.thinking:
            self.phase, self.forced = "done", []
            return self.eos_id
        if self.phase == "exit" and not self.forced:
            self.phase, self.answer_left = "answer", p.answer_tokens
        if self.phase == "answer" and self.answer_left <= 0:
            self.phase, self.forced = "close", list(self.close_ids)
        return self.forced[0] if self.forced else None

    def banned(self):
        """Token ids the harness bans at the position of the last step() (none when it forces)."""
        if self.p.require_answer and self.decision is None and self.phase != "done":
            return self.stop_ids
        return []

    def summary(self):
        return {"fired": self.fired[0] if self.fired else None, "fired_at": self.fired[1] if self.fired else None}


def replay_guard(protocol, meta, token_bytes, output_ids, policy=None):
    """Which guard fired on a finished response and whether every forced token is where the
    guard would have forced it (a mismatch means the engine did not run the same protocol)."""
    g = Guard(protocol, meta, token_bytes, policy)
    consistent = True
    for t in range(len(output_ids)):
        f = g.step(output_ids, t)
        if (f is not None and f != output_ids[t]) or output_ids[t] in g.banned():
            consistent = False
    return {**g.summary(), "guard_consistent": consistent}
