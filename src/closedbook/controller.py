"""Decode-time control as a vLLM V1 logits processor: a policy's controller and the harness's guard.

The harness registers ControllerLogitsProcessor when a policy of the run defines
new_controller(layout, token_bytes) or the run's protocol forces tokens (closedbook.rules). For every
request, vLLM calls the per-request function on the request's next-token logits row before
sampling; output_ids is the live list of tokens generated so far. The policy's controller (policy
and nomask arms alike: the controller is part of the protocol, the mask is not) runs first; the
harness's Guard (SamplingParams.extra_args["harness"]) runs last, so a token the guard forces is
forced whatever the policy did.
"""
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

from .policy_api import load_policy
from .rules import Guard, get_protocol


class ControllerLogitsProcessor(AdapterLogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        super().__init__(vllm_config, device, is_pin_memory)
        self._model_config = vllm_config.model_config
        self._token_bytes = None

    def is_argmax_invariant(self):
        return False

    def _bytes(self):
        if self._token_bytes is None:
            from transformers import AutoTokenizer

            from .tokens import token_bytes_table

            mc = self._model_config
            tok = AutoTokenizer.from_pretrained(mc.tokenizer, revision=mc.tokenizer_revision,
                                                trust_remote_code=mc.trust_remote_code)
            self._token_bytes = token_bytes_table(tok, mc.get_vocab_size())
        return self._token_bytes

    def new_req_logits_processor(self, params):
        extra = params.extra_args or {}
        meta, hmeta = extra.get("da"), extra.get("harness")
        if not meta and not hmeta:
            return None
        policy = load_policy(meta["policy_file"], meta["policy_sha"], meta.get("options")) if meta else None
        make = getattr(policy, "new_controller", None)
        controller = make(meta["layout"], self._bytes()) if make else None
        guard = Guard(get_protocol(hmeta["protocol"]), {**(meta or {}), **hmeta}, self._bytes(), policy) if hmeta else None
        if controller is None and guard is None:
            return None

        def f(output_ids, logits):
            if controller is not None:
                logits = controller(output_ids, logits)
            if guard is not None:
                forced = guard.step(output_ids)
                if forced is not None:
                    logits.fill_(float("-inf"))
                    logits[forced] = 0.0
                elif guard.banned():
                    logits[guard.banned()] = float("-inf")
            return logits

        return f
