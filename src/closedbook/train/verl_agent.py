"""The "da_agent" verl agent loop: one DA rollout per sample, exactly as the harness runs it.

A dataset row names an item and how to run it in extra_info: samples, source, id (an Example of
data/samples/<samples>/), arm (a harness arm spec, e.g. "policies/da_v2.py#layout=sealed"),
protocol (a closedbook.rules protocol id) and a_ref (the item's reference attended tokens, which budgeted
protocols scale). The loop renders the prompt with the arm's policy, generates on the DA rollout
server (closedbook.train.verl_server) under the protocol's guard, and exports what the update and the reward
read (extra_fields, from closedbook.train.replay.replay):
  da_spec   the replay mask (closedbook.train.mask.DASpec as JSON), for the actor and reference forwards;
  da_trace  per decode step: reads, the tokens attended (closedbook.train.mask.step_attended, summing to
            closedbook.accounting's attended); modes, the policy mode (first letter); focus, the focus
            runs [t0, t1, chunks];
  da_stats  per-response totals, the guard's decision and the plugin cross-check;
  judged_text  under a thinking protocol, what the reward scores (closedbook.harness.judged_text: the text
            after the last thinking block, "" if the response ends inside thinking).
Tokens the guard or the policy's controller forced get response_mask 0: the policy did not choose them.

A response whose tokens disagree with what the controller or the guard forces (the replay's
guard_consistent is False; 1 in 11,904 rollouts of grpo-27b-notes-hard) is logged in full to
$DA_INCONSISTENT_LOG and generated again, up to REGENERATIONS times; if the last is still
inconsistent, it is kept out of the loss (response_mask 0, closedbook.train.advantage leaves it out of its
group's baseline). closedbook.train.advantage stops the run when such responses are more than occasional.
"""
import asyncio
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from closedbook.harness import continuation_stops, think_markers
from closedbook.rules import get_protocol, think_split
from closedbook.transcript import template_family
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.utils.profiler import simple_timer

from .replay import arm as load_arm
from .replay import inconsistency, rendered, replay, settings, token_bytes

_cpu = ThreadPoolExecutor(1, thread_name_prefix="da-agent")  # the tokenizer is not safe across threads
REGENERATIONS = 3
INCONSISTENT_LOG = "/tmp/da_train/logs/inconsistent.jsonl"


def dump_inconsistent(record):
    path = Path(os.environ.get("DA_INCONSISTENT_LOG", INCONSISTENT_LOG))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, default=repr) + "\n")


@register("da_agent")
class DAAgentLoop(AgentLoopBase):
    def __init__(self, *args, **kwargs):
        from transformers import AutoConfig

        super().__init__(*args, **kwargs)
        self.response_length = self.rollout_config.response_length
        self.family = template_family(self.tokenizer)
        self.vocab_size = AutoConfig.from_pretrained(self.config.actor_rollout_ref.model.path).get_text_config().vocab_size

    async def run(self, sampling_params, **kwargs):
        info = kwargs["extra_info"]
        protocol = get_protocol(info["protocol"])
        if protocol.max_tokens != self.response_length:
            raise ValueError(f"rollout.response_length {self.response_length} != protocol {protocol.id}'s "
                             f"max_tokens {protocol.max_tokens}: the length guard would not fire before the cut")
        loop = asyncio.get_running_loop()
        spec = info["arm"]
        arm, policy = await loop.run_in_executor(_cpu, load_arm, spec)
        ids, layout = await loop.run_in_executor(
            _cpu, rendered, self.tokenizer, spec, info["samples"], info["source"], info["id"])
        table = await loop.run_in_executor(_cpu, token_bytes, self.tokenizer, self.vocab_size)
        a_ref = info.get("a_ref")
        da, h, budget = settings(arm, policy, layout, self.tokenizer, self.family, protocol, a_ref)
        params = {**sampling_params, "max_tokens": protocol.max_tokens,
                  "extra_args": {"da": da, **({"harness": h} if h else {})},
                  **continuation_stops(layout, self.tokenizer, self.family)}
        if protocol.greedy:
            params["temperature"] = 0.0

        meta = {**da, **h} if h else None
        metrics, inconsistent = {}, 0
        for regenerated in range(REGENERATIONS + 1):
            with simple_timer("generate_sequences", metrics):
                # One routing key per prompt: its samples share a server and so the prefix cache.
                out = await self.server_manager.generate(
                    request_id=f"{arm.policy_sha}|{info['source']}|{info['id']}|{arm.options}",
                    prompt_ids=list(ids), sampling_params=params)
            output_ids = list(out.token_ids)
            block = out.extra_fields["da_kernel_block"]
            spec_, trace, forced, stats = await loop.run_in_executor(
                _cpu, replay, policy, arm.masked, layout, meta, protocol, output_ids, table, block)
            plugin = out.extra_fields.get("da_plugin")
            P = layout["prompt_len"]
            if arm.masked and (plugin is None or P + plugin["attended"] != stats["attended"]
                               or P + plugin["attended_blocks"] != stats["attended_block_tokens"]):
                raise RuntimeError(f"plugin accounting {plugin} does not match the replay {stats} "
                                   f"({info['source']} {info['id']}, arm {spec})")
            if stats["guard_consistent"]:
                break
            inconsistent += 1
            why = await loop.run_in_executor(_cpu, inconsistency, policy, layout, meta, protocol, output_ids, table)
            text = await loop.run_in_executor(_cpu, lambda: self.tokenizer.decode(output_ids))
            dump_inconsistent({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "item": info, "arm": spec,
                               "protocol": protocol.id, "attempt": regenerated + 1, "prompt_ids": list(ids),
                               "layout": layout, "sampling_params": params, "output_ids": output_ids,
                               "output_text": text, **why, "stats": stats, "request": out.model_dump()})
        dropped = not stats["guard_consistent"]
        metrics["num_preempted"] = out.num_preempted if out.num_preempted is not None else -1
        stats.update({"arm": arm.id, "protocol": protocol.id, "a_ref": a_ref, "budget_tokens": budget,
                      "attempts": out.extra_fields.get("da_attempts"), "stop_reason": out.stop_reason,
                      "inconsistent": inconsistent, "regenerated": regenerated, "dropped_inconsistent": dropped})
        judged = {}
        if protocol.thinking:
            stats["think"] = th = think_split(think_markers(self.family), table, output_ids)
            judged["judged_text"] = "" if th["post_start"] is None else await loop.run_in_executor(
                _cpu, lambda: self.tokenizer.decode(output_ids[th["post_start"]:], skip_special_tokens=True))
        return AgentLoopOutput(
            prompt_ids=list(ids),
            response_ids=output_ids,
            response_mask=[0 if f or dropped else 1 for f in forced],
            response_logprobs=out.log_probs or None,
            num_turns=2,
            metrics=metrics,
            extra_fields={"da_spec": spec_.to_json(), "da_trace": trace, "da_stats": stats,
                          "turn_scores": [], "tool_rewards": [], **judged},
        )
