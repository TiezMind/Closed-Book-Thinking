"""verl hooks for DA training, imported by every verl process through
VERL_USE_EXTERNAL_MODULES=closedbook.train.verl_ext (closedbook.train.rl sets it):

- the "da_flex" attention implementation, and the FSDP engine passing each packed micro-batch's
  replay masks (closedbook.train.mask, from the rollout's da_spec) to it; the actor, old-log-prob and
  reference forwards all go through FSDPEngineWithLMHead.prepare_model_inputs;
- rollout replicas built on the DA server, and the adapter sending them weights (closedbook.train.verl_server);
- with optimizer offload, the optimizer state on the GPU only around the step (not during forward/backward);
- the "bda" advantage estimator (closedbook.train.advantage, which calls recipe.advantages) and DA metrics.
The "da_agent" loop is registered through the agent loop config file (configs/verl_agent_loops.yaml).
"""
import os

from . import advantage
from .gemma4 import install as install_gemma4, prepare_inputs as prepare_gemma4_inputs
from .mask import ATTN_IMPLEMENTATION, DASpec, block_masks, pack, register_attention

MASK_TILE = 128


def _sliding_window(hf_config):
    text = hf_config.get_text_config()
    types = getattr(text, "layer_types", None) or ()
    return getattr(text, "sliding_window", None) if "sliding_attention" in types else None


def da_block_masks(engine, micro_batch, model_inputs, output_args, specs):
    """BlockMasks of the packed sequence prepare_model_inputs built (remove-padding layout:
    sequences back to back in input_ids' nested order, then the static and SP pads). They cover the
    whole global sequence also under Ulysses SP, where da_flex attention sees it whole (heads split)."""
    if model_inputs.get("attention_mask") is not None:
        raise NotImplementedError("DA masks need use_remove_padding=True")
    attn = getattr(engine.model_config.hf_config, "_attn_implementation", None)
    if attn != ATTN_IMPLEMENTATION:
        raise RuntimeError(f"the batch carries DA masks but the model uses attention {attn!r}; "
                           f"set actor_rollout_ref.model.override_config.attn_implementation={ATTN_IMPLEMENTATION}")
    specs = [DASpec.from_json(s) for s in specs]
    lengths = micro_batch["input_ids"].offsets().diff().tolist()
    for i, (spec, L) in enumerate(zip(specs, lengths, strict=True)):
        if L - spec.prompt_len != spec.num_response:
            raise ValueError(f"sequence {i}: {L} tokens, but its DA spec covers {spec.prompt_len} + {spec.num_response}")
    sizes = {s.block_size for s in specs}
    if len(sizes) != 1:
        raise ValueError(f"mixed kernel block sizes {sizes} in one micro-batch")
    ids = model_inputs["input_ids"]
    total = sum(lengths) + output_args["pad_size"]
    if not engine.use_ulysses_sp and total != ids.shape[-1]:
        raise ValueError(f"packed length {ids.shape[-1]}, but sequences and pads take {total}")
    p = pack(specs, lengths, total, ids.device, sizes.pop())
    return block_masks(p, _sliding_window(engine.model_config.hf_config), block=MASK_TILE, compile=ids.is_cuda)


def _patch_engine():
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    base = FSDPEngineWithLMHead.prepare_model_inputs

    def prepare_model_inputs(self, micro_batch):
        model_inputs, output_args = base(self, micro_batch)
        prepare_gemma4_inputs(self, model_inputs, output_args)
        specs = tu.get(micro_batch, "da_spec")
        if specs is not None:
            model_inputs["da_block_masks"] = da_block_masks(self, micro_batch, model_inputs, output_args, specs)
        return model_inputs, output_args

    FSDPEngineWithLMHead.prepare_model_inputs = prepare_model_inputs


def _dump_grad_norms(module, path):
    """Appends one JSON line of gradient L2 norms (rank 0) before an optimizer step: per module kind
    (embed, lm_head, linear_attn, self_attn, mlp, norm, visual, other) and per (layer, kind)."""
    import json
    import re

    import torch

    sq = {}
    for name, p in module.named_parameters():
        if p.grad is None:
            continue
        m = re.search(r"layers\.(\d+)\.(linear_attn|self_attn|mlp)", name)
        kind = (m.group(2) if m else "embed" if "embed_tokens" in name else "lm_head" if "lm_head" in name
                else "visual" if "visual" in name else "norm" if "norm" in name else "other")
        n = torch.linalg.vector_norm(p.grad.float())
        n = (n.full_tensor() if hasattr(n, "full_tensor") else n).item() ** 2
        sq[kind] = sq.get(kind, 0.0) + n
        if m:
            sq[f"{m.group(1)}.{kind}"] = sq.get(f"{m.group(1)}.{kind}", 0.0) + n
    if torch.distributed.get_rank() == 0:
        with open(path, "a") as f:
            f.write(json.dumps({k: v**0.5 for k, v in sq.items()}) + "\n")


def _dump_grads(module, path):
    """Saves every full gradient (rank 0) to <path>.<k> before the k-th optimizer step (the
    gradient-equivalence gates; 27B: 108 GB per dump). Every rank takes part in the gathers, only
    rank 0 keeps a copy."""
    import torch

    rank0, grads = torch.distributed.get_rank() == 0, {}
    for n, p in module.named_parameters():
        if p.grad is not None:
            g = p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad
            if rank0:
                grads[n] = g.float().cpu()
            del g
    if rank0:
        _dump_grads.k = getattr(_dump_grads, "k", 0) + 1
        torch.save(grads, f"{path}.{_dump_grads.k}")


def _patch_optimizer_offload():
    """With optimizer offload, verl loads the optimizer state for the whole train context, forward
    and backward included; for 27B on 8 GPUs that fp32 Adam state (2x the sharded fp32 params,
    27 GB per GPU) then sits next to the activations from the second step on. Load it only around
    the step instead."""
    from verl.utils.device import get_device_name
    from verl.utils.fsdp_utils import load_fsdp_optimizer, offload_fsdp_optimizer
    from verl.workers.engine.base import BaseEngineCtx
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    base_switch, base_step = BaseEngineCtx._context_switch, FSDPEngineWithLMHead.optimizer_step

    def _context_switch(self, device):
        e = self.engine
        if self.mode != "train" or self.disable_auto_offload or not e.is_optimizer_offload_enabled:
            return base_switch(self, device)
        if e.is_param_offload_enabled:
            e.to(device=device, model=True, optimizer=False, grad=True)

    def optimizer_step(self):
        if os.environ.get("DA_GRAD_NORMS"):
            _dump_grad_norms(self.module, os.environ["DA_GRAD_NORMS"])
        if os.environ.get("DA_GRAD_DUMP"):
            _dump_grads(self.module, os.environ["DA_GRAD_DUMP"])
        if not self.is_optimizer_offload_enabled:
            return base_step(self)
        load_fsdp_optimizer(self.optimizer, get_device_name())
        try:
            return base_step(self)
        finally:
            offload_fsdp_optimizer(self.optimizer)

    BaseEngineCtx._context_switch = _context_switch
    FSDPEngineWithLMHead.optimizer_step = optimizer_step


def _load_replica():
    from .verl_server import DAvLLMReplica

    return DAvLLMReplica


def _patch_trainer():
    import verl.trainer.ppo.ray_trainer as rt
    from verl.trainer.ppo import core_algos
    from verl.workers.rollout import base as rollout
    from verl.workers.rollout.replica import RolloutReplicaRegistry

    RolloutReplicaRegistry.register("vllm", _load_replica)
    rollout._ROLLOUT_REGISTRY[("vllm", "async")] = "closedbook.train.verl_server.DAServerAdapter"
    core_algos.register_adv_est(advantage.NAME)(advantage.unsupported)
    base_advantage, base_metrics = rt.compute_advantage, rt.compute_data_metrics

    def compute_advantage(data, adv_estimator, *args, **kwargs):
        if adv_estimator == advantage.NAME:
            return advantage.apply(data)
        return base_advantage(data, adv_estimator, *args, **kwargs)

    def compute_data_metrics(batch, use_critic=True):
        return {**base_metrics(batch=batch, use_critic=use_critic), **advantage.metrics(batch)}

    rt.compute_advantage, rt.compute_data_metrics = compute_advantage, compute_data_metrics


def _patch_checkpoints():
    """DA_NO_SAVE=1 (closedbook.train.sft train --no-save): no checkpoint at all. verl's SFT trainer saves on its
    last step whatever save_freq says, and a 27B checkpoint takes ~408 GB of the worker's /tmp."""
    if os.environ.get("DA_NO_SAVE") != "1":
        return
    from verl.utils.checkpoint.checkpoint_handler import CheckpointHandler

    CheckpointHandler.save_checkpoint = lambda self, step: None


def _patch_freeze():
    """DA_FREEZE=<name>,...: parameters whose last name component is listed get requires_grad=False
    before FSDP wraps the model (where verl freezes a LoRA base), so they get no gradient and the
    optimizer leaves them as loaded. 27B RL: A_log,dt_bias, the GDN decay."""
    names = {n for n in os.environ.get("DA_FREEZE", "").split(",") if n}
    if not names:
        return
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    build = FSDPEngine._build_module

    def _build_module(self):
        module = build(self)
        frozen = [p.requires_grad_(False) for n, p in module.named_parameters() if n.rsplit(".", 1)[-1] in names]
        if not frozen:
            raise RuntimeError(f"DA_FREEZE={sorted(names)} matches no parameter")
        print(f"DA_FREEZE: {len(frozen)} tensors, {sum(p.numel() for p in frozen)} values frozen", flush=True)
        return module

    FSDPEngine._build_module = _build_module


def _patch_vocab_grad():
    """verl's fused log-prob forwards (model.use_fused_kernels) read lm_head.weight without calling
    lm_head, so an untied lm_head (fully_shard-ed on its own) is still a sharded DTensor there, and the
    backward of its full_tensor() keeps each rank's own gradient shard: no reduction over ranks (every
    untied 27B run before this patch). Its gradient is reduced here as FSDP reduces the others, the mean
    over the mesh (tests/test_vocab_grad.py)."""
    import functools

    from torch.distributed.tensor import DTensor, Partial
    from verl.models.transformers import qwen3_5, qwen3_vl

    full_tensor = DTensor.full_tensor

    def wrap(forward):
        @functools.wraps(forward)
        def wrapped(self, *args, **kwargs):
            w = self.lm_head.weight
            if not isinstance(w, DTensor):
                return forward(self, *args, **kwargs)

            def reduced(t, *, grad_placements=None):
                if t is w and grad_placements is None:
                    grad_placements = [Partial("avg")] * t.device_mesh.ndim
                return full_tensor(t, grad_placements=grad_placements)

            DTensor.full_tensor = reduced
            try:
                return forward(self, *args, **kwargs)
            finally:
                DTensor.full_tensor = full_tensor

        return wrapped

    for module in (qwen3_5, qwen3_vl):
        module.forward_with_torch_backend = wrap(module.forward_with_torch_backend)
        module.forward_with_triton_backend = wrap(module.forward_with_triton_backend)


if os.environ.get("VERL_PLATFORM") == "cpu":
    from . import cpu_platform  # noqa: F401
register_attention()
install_gemma4()
_patch_checkpoints()
_patch_freeze()
_patch_vocab_grad()
_patch_engine()
_patch_optimizer_offload()
_patch_trainer()
