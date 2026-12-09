"""Opt-in Gemma4 training forward with native attention and bounded exact statistics."""
import functools
import math
from types import MethodType

import torch
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, Partial
from torch.autograd.function import once_differentiable
from verl.models.transformers.dense_common import CausalLMOutputForPPO


# At vocabulary size 262144, each fp32 token chunk is at most 32 MiB.
TOKEN_CHUNK_SIZE = 32


def _chunk_statistics(hidden, weight, labels, temperature, softcap):
    logits = F.linear(hidden.to(weight.dtype), weight)
    return _logit_statistics(logits, labels, temperature, softcap)


def _logit_statistics(logits, labels, temperature, softcap):
    # Keep the native projection/softcap dtype and order, then normalize in fp32.
    if softcap is not None:
        logits = (logits / softcap).tanh() * softcap
    log_dist = (logits.float() / temperature).log_softmax(dim=-1)
    log_probs = log_dist.gather(-1, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    log_probs = log_probs.masked_fill(labels == -100, 0.0)
    entropy = -(log_dist.exp() * log_dist).sum(dim=-1)
    return log_probs, entropy


class _ChunkedStatistics(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, temperature, softcap, chunk_size):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(hidden, weight, labels)
        ctx.temperature, ctx.softcap, ctx.chunk_size = temperature, softcap, chunk_size
        ctx.autocast_enabled = torch.is_autocast_enabled(hidden.device.type)
        ctx.autocast_dtype = torch.get_autocast_dtype(hidden.device.type)
        lp = torch.empty(hidden.shape[0], device=hidden.device, dtype=torch.float32)
        ent = torch.empty_like(lp)
        for start in range(0, hidden.shape[0], chunk_size):
            stop = start + chunk_size
            lp[start:stop], ent[start:stop] = _chunk_statistics(
                hidden[start:stop], weight, labels[start:stop], temperature, softcap)
        return lp, ent

    @staticmethod
    @once_differentiable
    def backward(ctx, dlp, dent):
        hidden, weight, labels = ctx.saved_tensors
        dh = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        dw = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
        with torch.autocast(hidden.device.type, dtype=ctx.autocast_dtype, enabled=ctx.autocast_enabled):
            for start in range(0, hidden.shape[0], ctx.chunk_size):
                stop = start + ctx.chunk_size
                h = hidden[start:stop].to(weight.dtype)
                # Differentiate only the small logit chunk; never allocate a full
                # vocabulary-weight gradient for each chunk's linear backward.
                logits = F.linear(h, weight).detach().requires_grad_()
                with torch.enable_grad():
                    lp, ent = _logit_statistics(logits, labels[start:stop], ctx.temperature, ctx.softcap)
                    outputs, gradients = [], []
                    if dlp is not None:
                        outputs.append(lp)
                        gradients.append(dlp[start:stop])
                    if dent is not None:
                        outputs.append(ent)
                        gradients.append(dent[start:stop])
                    dlogits, = torch.autograd.grad(outputs, logits, grad_outputs=gradients)
                if dh is not None:
                    dh[start:stop] = torch.mm(dlogits, weight).to(weight.dtype).to(hidden.dtype)
                if dw is not None:
                    if dlogits.dtype == weight.dtype:
                        dw.addmm_(dlogits.t(), h)
                    else:
                        # Round each GEMM in the forward compute dtype before
                        # casting into dw, using only O(vocab * chunk_size) scratch.
                        h = h.to(dlogits.dtype)
                        for column in range(0, weight.shape[1], ctx.chunk_size):
                            columns = slice(column, column + ctx.chunk_size)
                            dw[:, columns].add_(torch.mm(dlogits.t(), h[:, columns]))
        return dh, dw, None, None, None, None


def chunked_log_probs_entropy(hidden_states, vocab_weight, labels, *, temperature=1.0, softcap=None,
                             chunk_size=TOKEN_CHUNK_SIZE):
    """Exact token statistics with O(chunk_size * vocab) logit storage in both passes.

    Recompute statistics in backward, retaining hidden states, labels and the
    vocabulary weight once. Accumulate directly into one full weight-gradient
    buffer instead of allocating one per token chunk. First derivatives only.
    DTensor gradients are rank-local contributions, so gathering requests a mean
    reduction on backward. Ordinary tensors (including FSDP-unsharded tied weights)
    use normal autograd accumulation and FSDP's own reduction.
    """
    if isinstance(temperature, torch.Tensor) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a finite positive host scalar")
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if softcap is not None and (not math.isfinite(softcap) or softcap <= 0):
        raise ValueError("softcap must be None or a finite positive scalar")
    shape = hidden_states.shape[:-1]
    if labels.shape != shape:
        if labels.ndim == 1 and len(shape) == 2 and shape[0] == 1 and labels.numel() == shape[1]:
            labels = labels.unsqueeze(0)
        else:
            raise ValueError(f"label shape {tuple(labels.shape)} does not match hidden shape {tuple(shape)}; "
                             "SP needs globally shifted labels sliced to the local hidden states")
    weight = vocab_weight
    if isinstance(weight, DTensor):
        weight = weight.full_tensor(grad_placements=[Partial("avg")] * weight.device_mesh.ndim)
    hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    labels = labels.to(device=hidden.device, dtype=torch.long).reshape(-1)
    log_probs, entropy = _ChunkedStatistics.apply(hidden, weight, labels, temperature, softcap, chunk_size)
    return log_probs.reshape(shape), entropy.reshape(shape)


def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
            inputs_embeds=None, labels=None, use_cache=None, output_attentions=None,
            output_hidden_states=None, return_dict=None, logits_to_keep=0, temperature=1.0,
            shift_labels=None, chunk_size=TOKEN_CHUNK_SIZE, **kwargs):
    """Gemma-only PPO output; the installed native model body owns every hidden-state operation."""
    if shift_labels is not None:
        targets = shift_labels
    else:
        from verl.utils.ulysses import get_ulysses_sequence_parallel_world_size

        if get_ulysses_sequence_parallel_world_size() > 1:
            raise ValueError("Gemma SP requires globally shifted, locally sliced shift_labels")
        source = labels if labels is not None else input_ids
        if source is None:
            raise ValueError("Gemma statistics require shift_labels, labels or input_ids")
        targets = source.roll(-1, dims=-1)
    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=True,
        **kwargs,
    )
    hidden = outputs.last_hidden_state
    if targets.ndim == 1 and hidden.shape[0] == 1:
        targets = targets.unsqueeze(0)
    if targets.shape != hidden.shape[:-1]:
        raise ValueError(f"label shape {tuple(targets.shape)} does not match hidden shape {tuple(hidden.shape[:-1])}; "
                         "check Gemma Ulysses input slicing")
    selection = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
    log_probs, entropy = chunked_log_probs_entropy(
        hidden[:, selection, :], self.lm_head.weight, targets[:, selection],
        temperature=temperature, softcap=self.config.get_text_config().final_logit_softcapping,
        chunk_size=chunk_size,
    )
    result = CausalLMOutputForPPO(
        log_probs=log_probs,
        entropy=entropy,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
    )
    if return_dict is None:
        return_dict = getattr(self.config, "return_dict", True)
    return result if return_dict else result.to_tuple()


def prepare_inputs(engine, model_inputs, output_args):
    """Slice globally padded conditional-Gemma text inputs before DA mask creation.

    Mutates and returns model_inputs. The engine already shifted and sliced the
    labels; only input_ids and position_ids need the matching Ulysses shard.
    """
    if not getattr(engine, "use_ulysses_sp", False):
        return model_inputs
    sp_size = engine.ulysses_sequence_parallel_size
    if sp_size <= 1 or getattr(engine.model_config.hf_config, "model_type", None) != "gemma4":
        return model_inputs

    def nonempty(value):
        if value is None:
            return False
        if isinstance(value, torch.Tensor):
            return value.numel() > 0
        if isinstance(value, (list, tuple)):
            return any(nonempty(item) for item in value)
        return True

    for name in ("pixel_values", "pixel_values_videos", "input_features",
                 "image_position_ids", "video_position_ids", "input_features_mask"):
        if nonempty(model_inputs.get(name)):
            raise NotImplementedError(f"Gemma SP supports text-only inputs, not multimodal {name}")

    ids = model_inputs.get("input_ids")
    positions = model_inputs.get("position_ids")
    local_labels = output_args["input_ids_rmpad_rolled"]
    local_length = local_labels.shape[-1]
    if ids is None or ids.ndim != 2 or local_length <= 0:
        raise ValueError("Gemma SP requires packed input_ids and nonempty local labels")
    if positions is None or positions.shape != ids.shape:
        raise ValueError("Gemma SP requires position_ids matching the padded input_ids shape")
    if ids.shape[-1] == local_length:
        return model_inputs
    if ids.shape[-1] != local_length * sp_size:
        raise ValueError("Gemma SP input_ids length must equal local label length times SP size")
    from verl.utils.ulysses import get_ulysses_sequence_parallel_rank

    rank = get_ulysses_sequence_parallel_rank()
    if not 0 <= rank < sp_size:
        raise ValueError(f"Gemma Ulysses rank {rank} is outside SP size {sp_size}")
    start = rank * local_length
    model_inputs["input_ids"] = ids[:, start:start + local_length].contiguous()
    model_inputs["position_ids"] = positions[:, start:start + local_length].contiguous()
    return model_inputs


def _freeze_multimodal_parameters(model):
    """Keep non-language Gemma tensors for export, without training them."""
    if model.config.model_type != "gemma4":
        return
    body = model.model
    language_ids = {id(p) for p in body.language_model.parameters()}
    language_ids.update(id(p) for p in model.lm_head.parameters())
    for name in ("vision_tower", "embed_vision", "audio_tower", "embed_audio"):
        module = getattr(body, name, None)
        if module is not None:
            for parameter in module.parameters():
                if id(parameter) not in language_ids:
                    parameter.requires_grad_(False)


def install():
    """Install once through verl's dispatch; no import-time or class-wide forward patch."""
    from verl.models.transformers import monkey_patch

    original = monkey_patch.patch_forward_with_backends
    if getattr(original, "_bda_gemma4_dispatch", False):
        return

    @functools.wraps(original)
    def dispatch(model, use_fused_kernels=False, fused_kernels_backend=None):
        if getattr(model.config, "model_type", None) not in ("gemma4", "gemma4_text"):
            return original(model, use_fused_kernels=use_fused_kernels,
                            fused_kernels_backend=fused_kernels_backend)
        # FSDPEngine dispatches after loading weights, before FSDP and the optimizer.
        _freeze_multimodal_parameters(model)
        if not use_fused_kernels:
            saved = model.__dict__.pop("_bda_gemma4_original_forward", None)
            if saved is not None:
                model.forward = saved
            return
        if fused_kernels_backend not in ("torch", "triton", "liger"):
            return original(model, use_fused_kernels=use_fused_kernels,
                            fused_kernels_backend=fused_kernels_backend)
        if "_bda_gemma4_original_forward" not in model.__dict__:
            model._bda_gemma4_original_forward = model.forward
        model.forward = MethodType(forward, model)
        model._verl_fused_kernels_backend = fused_kernels_backend

    dispatch._bda_gemma4_dispatch = True
    monkey_patch.patch_forward_with_backends = dispatch
