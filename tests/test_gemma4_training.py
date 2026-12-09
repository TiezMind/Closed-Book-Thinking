"""CPU contracts for the Gemma-only verl statistics head; no pretrained weights."""
import copy
import importlib
import importlib.util
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import Shard, distribute_tensor
from torch.utils.checkpoint import checkpoint
from transformers import Gemma4Config, Gemma4ForCausalLM, Gemma4ForConditionalGeneration, Gemma4TextConfig
from verl.models.transformers import monkey_patch
from verl.models.transformers.dense_common import CausalLMOutputForPPO


def implementation():
    assert importlib.util.find_spec("closedbook.train.gemma4") is not None, "Gemma training hook is not implemented"
    return importlib.import_module("closedbook.train.gemma4")


def tiny_model(conditional=False, softcap=30.0, tied=True, per_layer=0):
    config = Gemma4TextConfig(
        vocab_size=37,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        global_head_dim=8,
        hidden_size_per_layer_input=per_layer,
        vocab_size_per_layer_input=37,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=3,
        final_logit_softcapping=softcap,
        tie_word_embeddings=tied,
        use_cache=False,
    )
    if conditional:
        config = Gemma4Config(text_config=config, tie_word_embeddings=tied)
        model = Gemma4ForConditionalGeneration(config)
    else:
        model = Gemma4ForCausalLM(config)
    model.set_attn_implementation("eager")
    return model


def dense_stats(logits, labels, temperature):
    log_dist = (logits.float() / temperature).log_softmax(-1)
    safe_labels = labels.clamp_min(0)
    log_probs = log_dist.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    log_probs = log_probs.masked_fill(labels == -100, 0.0)
    entropy = -(log_dist.exp() * log_dist).sum(-1)
    return log_probs, entropy


def objective(log_probs, entropy):
    coefficients = torch.linspace(-0.7, 0.9, log_probs.numel()).reshape(log_probs.shape)
    return (log_probs * coefficients + entropy * coefficients.flip(-1) * 0.31).sum()


def checkpoint_statistics(hidden, weight, labels, *, temperature=1.0, softcap=None, chunk_size=32):
    """Pre-bounded-backward reference, including the original native dtype order."""
    shape = hidden.shape[:-1]
    hidden, labels = hidden.reshape(-1, hidden.shape[-1]), labels.reshape(-1)

    def chunk(inputs, weights, targets):
        logits = torch.nn.functional.linear(inputs.to(weights.dtype), weights)
        if softcap is not None:
            logits = (logits / softcap).tanh() * softcap
        return dense_stats(logits, targets, temperature)

    stats = [checkpoint(chunk, hidden[start:start + chunk_size], weight,
                        labels[start:start + chunk_size], use_reentrant=False, preserve_rng_state=False)
             for start in range(0, hidden.shape[0], chunk_size)]
    return tuple(torch.cat(values).reshape(shape) for values in zip(*stats, strict=True))


def profile_head_backward(function, *, chunks=8, dtype=torch.float32, hidden_grad=True, weight_grad=True,
                          autocast_dtype=None):
    """CPU allocation events without dispatch modes that change autograd accumulation."""
    torch.manual_seed(52)
    hidden = torch.randn(chunks * 4, 128, dtype=dtype, requires_grad=hidden_grad)
    weight = torch.randn(4096, 128, dtype=dtype, requires_grad=weight_grad)
    labels = torch.randint(0, 4096, (chunks * 4,))
    # Include forward so the profiler can account for frees of its saved tensors.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                profile_memory=True, record_shapes=True) as profile:
        with torch.autocast("cpu", dtype=autocast_dtype, enabled=autocast_dtype is not None):
            stats = function(hidden, weight, labels, softcap=30.0, chunk_size=4)
            loss = objective(*stats)
        with torch.profiler.record_function("head_backward"):
            loss.backward()
    backward = next(event for event in profile.events() if event.name == "head_backward")
    events = [event for event in profile.events()
              if backward.time_range.start <= event.time_range.start < backward.time_range.end]
    return weight.nbytes, events, profile


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("chunks", [2, 8])
def test_backward_allocates_only_one_full_vocabulary_gradient(dtype, chunks):
    nbytes, old_events, _ = profile_head_backward(checkpoint_statistics, chunks=chunks, dtype=dtype)
    old_mm = [event for event in old_events
              if event.name == "aten::mm" and event.self_cpu_memory_usage == nbytes]
    assert len(old_mm) == chunks
    _, events, _ = profile_head_backward(implementation().chunked_log_probs_entropy,
                                         chunks=chunks, dtype=dtype)
    full_allocations = [(event.name, event.self_cpu_memory_usage) for event in events
                        if event.self_cpu_memory_usage >= nbytes]
    assert len(full_allocations) == 1, full_allocations
    assert full_allocations[0][1] == nbytes
    accumulations = [event for event in events if event.name == "aten::addmm_"]
    assert len(accumulations) == chunks
    assert all(event.self_cpu_memory_usage == 0 for event in accumulations)


@pytest.mark.parametrize("hidden_grad,weight_grad", [(True, False), (False, True)])
def test_backward_only_allocates_requested_gradients(hidden_grad, weight_grad):
    nbytes, events, _ = profile_head_backward(
        implementation().chunked_log_probs_entropy, hidden_grad=hidden_grad, weight_grad=weight_grad
    )
    full_allocations = [event for event in events if event.self_cpu_memory_usage >= nbytes]
    assert len(full_allocations) == int(weight_grad)
    hidden_mm = [event for event in events if event.name == "aten::mm"
                 and event.input_shapes[:2] == [[4, 4096], [4096, 128]]]
    assert len(hidden_mm) == (8 if hidden_grad else 0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("chunks", [2, 8])
def test_autocast_backward_keeps_single_full_gradient_buffer(dtype, chunks):
    nbytes, events, _ = profile_head_backward(
        implementation().chunked_log_probs_entropy, dtype=dtype, chunks=chunks,
        autocast_dtype=torch.bfloat16,
    )
    full_allocations = [(event.name, event.self_cpu_memory_usage) for event in events
                        if event.self_cpu_memory_usage >= nbytes]
    assert len(full_allocations) == 1, full_allocations
    assert full_allocations[0][1] == nbytes
    full_gradient_mm = [event for event in events if event.name == "aten::mm"
                        and event.input_shapes[:2] == [[4096, 4], [4, 128]]]
    assert not full_gradient_mm
    if dtype == torch.bfloat16:
        accumulations = [event for event in events if event.name == "aten::addmm_"]
        assert len(accumulations) == chunks
        assert all(event.self_cpu_memory_usage == 0 for event in accumulations)


@pytest.mark.parametrize("chunk_size", [1, 3, 32])
def test_statistics_save_hidden_weight_labels_once(chunk_size):
    hidden = torch.randn(2, 5, 8, requires_grad=True)
    weight = torch.randn(37, 8, requires_grad=True)
    labels = torch.randint(0, 37, (2, 5))
    saved = []

    def save(tensor):
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
        stats = implementation().chunked_log_probs_entropy(hidden, weight, labels, chunk_size=chunk_size)
    assert len(saved) == 3, [tuple(tensor.shape) for tensor in saved]
    assert {tensor.untyped_storage().data_ptr() for tensor in saved} == {
        tensor.untyped_storage().data_ptr() for tensor in (hidden, weight, labels)
    }
    objective(*stats).backward()


@pytest.mark.parametrize("dtype,weight_dtype", [
    (torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16),
    (torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32),
])
@pytest.mark.parametrize("chunk_size", [1, 3, 32])
@pytest.mark.parametrize("softcap", [None, 0.7, 30.0])
def test_chunked_dtype_gradients_against_existing_chunking_floor(dtype, weight_dtype, chunk_size, softcap):
    torch.manual_seed(53)
    hidden = (torch.randn(2, 5, 8) * 2).to(dtype)
    weight = (torch.randn(37, 8) * 2).to(weight_dtype)
    labels = torch.randint(0, 37, (2, 5))
    labels[:, 1] = -100
    lp_grad, ent_grad = torch.randn(2, 5), torch.randn(2, 5) * 0.31
    lp_grad[:, 2::2], ent_grad[:, 2::2] = 0, 0

    def run(function, size):
        inputs, weights = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
        stats = function(inputs, weights, labels, temperature=0.6, softcap=softcap, chunk_size=size)
        grads = torch.autograd.grad(stats, (inputs, weights), grad_outputs=(lp_grad, ent_grad))
        return stats, grads

    dense, dense_grad = run(checkpoint_statistics, 32)
    old, old_grad = run(checkpoint_statistics, chunk_size)
    actual, actual_grad = run(implementation().chunked_log_probs_entropy, chunk_size)
    for got, want in zip(actual, old, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)
    for got, prior, want in zip(actual_grad, old_grad, dense_grad, strict=True):
        if dtype == weight_dtype == torch.float32:
            torch.testing.assert_close(got, want, atol=6e-5, rtol=6e-5)
        else:
            # Measure the existing chunking error; allow one output-dtype rounding
            # unit for fused addmm accumulation instead of separate mm then add.
            floor = (prior.float() - want.float()).abs().max()
            rounding = torch.finfo(got.dtype).eps * want.float().abs().max()
            error = (got.float() - want.float()).abs().max()
            assert error <= floor + rounding + 1e-6, (error, floor, rounding)


@pytest.mark.parametrize("dtype,weight_dtype", [
    (torch.float32, torch.float32), (torch.bfloat16, torch.float32),
    (torch.float32, torch.bfloat16), (torch.bfloat16, torch.bfloat16),
])
@pytest.mark.parametrize("backward_autocast", [False, True])
@pytest.mark.parametrize("softcap", [None, 0.7, 30.0])
@pytest.mark.parametrize("chunk_size", [1, 3])
def test_autocast_forward_and_gradients_match_checkpoint(
        dtype, weight_dtype, backward_autocast, softcap, chunk_size):
    torch.manual_seed(53)
    hidden = (torch.randn(2, 5, 8) * 2).to(dtype)
    weight = (torch.randn(37, 8) * 2).to(weight_dtype)
    labels = torch.randint(0, 37, (2, 5))
    labels[:, 1] = -100
    gradients = (torch.randn(2, 5), torch.randn(2, 5) * 0.31)

    def run(function):
        inputs, weights = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
        # Independent casts compare each chunk's native derivative, without the
        # shared autocast weight cache introducing BF16 cross-chunk accumulation.
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            stats = function(inputs, weights, labels, temperature=0.6,
                             softcap=softcap, chunk_size=chunk_size)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=backward_autocast):
            grads = torch.autograd.grad(stats, (inputs, weights), grad_outputs=gradients)
        return stats, grads

    expected, expected_grads = run(checkpoint_statistics)
    actual, actual_grads = run(implementation().chunked_log_probs_entropy)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)
    torch.testing.assert_close(actual_grads[0], expected_grads[0], atol=0, rtol=0)
    if weight_dtype == torch.float32:
        torch.testing.assert_close(actual_grads[1], expected_grads[1], atol=2e-6, rtol=2e-6)
    else:
        rounding = torch.finfo(weight_dtype).eps * expected_grads[1].float().abs().max()
        error = (actual_grads[1].float() - expected_grads[1].float()).abs().max()
        assert error <= rounding + 1e-6, (error, rounding)


def test_backward_autocast_does_not_change_fp32_forward_gradients():
    torch.manual_seed(55)
    hidden = torch.randn(5, 8, requires_grad=True)
    weight = torch.randn(37, 8, requires_grad=True)
    labels = torch.randint(0, 37, (5,))
    stats = implementation().chunked_log_probs_entropy(hidden, weight, labels, chunk_size=2)
    expected = torch.autograd.grad(objective(*stats), (hidden, weight), retain_graph=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = torch.autograd.grad(objective(*stats), (hidden, weight))
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)


@pytest.mark.parametrize("active_output", ["log_probs", "entropy", "both"])
@pytest.mark.parametrize("hidden_grad,weight_grad", [(True, True), (True, False), (False, True)])
def test_noncontiguous_inputs_and_unused_or_masked_output_gradients(active_output, hidden_grad, weight_grad):
    torch.manual_seed(54)
    hidden = torch.randn(3, 2, 8).transpose(0, 1).requires_grad_(hidden_grad)
    weight = torch.randn(8, 37).t().requires_grad_(weight_grad)
    labels = torch.randint(0, 37, (3, 2)).t()
    labels[0, :] = -100
    reference_hidden = hidden.detach().clone().requires_grad_(hidden_grad)
    reference_weight = weight.detach().clone().requires_grad_(weight_grad)
    kwargs = dict(temperature=1.7, softcap=0.7, chunk_size=2)
    actual = implementation().chunked_log_probs_entropy(hidden, weight, labels, **kwargs)
    expected = checkpoint_statistics(reference_hidden, reference_weight, labels, **kwargs)
    gradients = (torch.tensor([[0., 0., 0.], [0.3, 0., -0.5]]),
                 torch.tensor([[0.2, -0.1, 0.], [0., 0.7, 0.]]))
    selected = {"log_probs": (0,), "entropy": (1,), "both": (0, 1)}[active_output]
    for stats in (actual, expected):
        torch.autograd.backward([stats[index] for index in selected],
                                [gradients[index] for index in selected])
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-5)
    for got, want in ((hidden, reference_hidden), (weight, reference_weight)):
        if got.requires_grad:
            torch.testing.assert_close(got.grad, want.grad, atol=6e-5, rtol=6e-5)
        else:
            assert got.grad is None


@pytest.mark.parametrize("requires_grad", [False, True])
def test_statistics_no_grad_saves_nothing(requires_grad):
    hidden = torch.randn(2, 5, 8, requires_grad=requires_grad)
    weight = torch.randn(37, 8, requires_grad=requires_grad)
    labels = torch.randint(0, 37, (2, 5))
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda tensor: saved.append(tensor), lambda tensor: tensor):
        with torch.no_grad():
            actual = implementation().chunked_log_probs_entropy(hidden, weight, labels, chunk_size=2)
    expected = dense_stats(torch.nn.functional.linear(hidden, weight), labels, 1.0)
    assert not saved
    for got, want in zip(actual, expected, strict=True):
        assert not got.requires_grad
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("hidden_grad,weight_grad", [(True, True), (True, False), (False, True)])
def test_empty_statistics_return_zero_requested_gradients(hidden_grad, weight_grad):
    hidden = torch.empty(2, 0, 8, requires_grad=hidden_grad)
    weight = torch.randn(37, 8, requires_grad=weight_grad)
    stats = implementation().chunked_log_probs_entropy(hidden, weight, torch.empty(2, 0, dtype=torch.long))
    assert all(value.shape == (2, 0) for value in stats)
    sum(value.sum() for value in stats).backward()
    for tensor in (hidden, weight):
        if tensor.requires_grad:
            torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor), atol=0, rtol=0)
        else:
            assert tensor.grad is None


def test_statistics_explicitly_disallow_second_derivatives():
    hidden = torch.randn(3, 8, requires_grad=True)
    weight = torch.randn(37, 8, requires_grad=True)
    labels = torch.tensor([1, 2, 3])
    stats = implementation().chunked_log_probs_entropy(hidden, weight, labels, chunk_size=2)
    gradients = torch.autograd.grad(objective(*stats), (hidden, weight), create_graph=True)
    with pytest.raises(RuntimeError, match="differentiat|grad"):
        torch.autograd.grad(sum(gradient.sum() for gradient in gradients), (hidden, weight))


@pytest.mark.parametrize("softcap", [None, 0.7, 30.0])
@pytest.mark.parametrize("temperature", [0.35, 1.0, 2.4])
def test_chunked_values_and_hidden_weight_gradients_match_dense(softcap, temperature):
    gemma = implementation()
    torch.manual_seed(1)
    hidden = (torch.randn(2, 5, 8) * 7).requires_grad_()
    weight = (torch.randn(37, 8) * 3).requires_grad_()
    labels = torch.randint(0, 37, (2, 5))
    reference_hidden = hidden.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    logits = torch.nn.functional.linear(reference_hidden, reference_weight)
    if softcap is not None:
        logits = (logits / softcap).tanh() * softcap
    expected = dense_stats(logits, labels, temperature)
    actual = gemma.chunked_log_probs_entropy(
        hidden, weight, labels, temperature=temperature, softcap=softcap, chunk_size=3
    )
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, atol=3e-5, rtol=3e-5)
    objective(*actual).backward()
    objective(*expected).backward()
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, atol=6e-5, rtol=6e-5)
    torch.testing.assert_close(weight.grad, reference_weight.grad, atol=6e-5, rtol=6e-5)


@pytest.mark.parametrize("conditional,per_layer", [(False, 0), (True, 0), (True, 4)])
@pytest.mark.parametrize("temperature", [0.6, 1.7])
def test_native_gemma_outputs_and_all_tied_parameter_gradients(conditional, per_layer, temperature):
    gemma = implementation()
    torch.manual_seed(10)
    native = tiny_model(conditional, softcap=0.3, per_layer=per_layer)
    fused = copy.deepcopy(native)
    ids = torch.randint(3, 37, (2, 7))
    labels = torch.randint(3, 37, ids.shape)
    positions = torch.arange(7).expand(2, -1) + 3
    native_output = native(input_ids=ids, position_ids=positions, output_hidden_states=True)
    expected = dense_stats(native_output.logits, labels, temperature)
    output = gemma.forward(
        fused, input_ids=ids, position_ids=positions, shift_labels=labels,
        temperature=temperature, output_hidden_states=True, chunk_size=3, return_dict=True,
    )
    assert isinstance(output, CausalLMOutputForPPO)
    assert output.logits is None
    assert fused.get_input_embeddings().weight is fused.lm_head.weight
    for got, want in zip((output.log_probs, output.entropy), expected, strict=True):
        torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-5)
    for got, want in zip(output.hidden_states, native_output.hidden_states, strict=True):
        torch.testing.assert_close(got, want)
    objective(output.log_probs, output.entropy).backward()
    objective(*expected).backward()
    reference_params = dict(native.named_parameters())
    for name, parameter in fused.named_parameters():
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, reference_params[name].grad, atol=2e-5, rtol=2e-4, msg=name)


@pytest.mark.parametrize("label_source", ["shift", "labels", "input_ids"])
def test_label_priority_and_local_sp_boundary(label_source):
    gemma = implementation()
    torch.manual_seed(5)
    model = tiny_model()
    global_ids = torch.tensor([[3, 5, 7, 11, 13, 17]])
    local_ids = global_ids[:, :3]
    global_shift_local = global_ids.roll(-1, -1)[:, :3]
    kwargs = {}
    if label_source == "shift":
        kwargs = {"shift_labels": global_shift_local, "labels": local_ids.flip(-1)}
        wanted_labels = global_shift_local
        assert wanted_labels[0, -1] != local_ids.roll(-1, -1)[0, -1]
    elif label_source == "labels":
        kwargs = {"labels": local_ids.flip(-1)}
        wanted_labels = kwargs["labels"].roll(-1, -1)
    else:
        wanted_labels = local_ids.roll(-1, -1)
    expected = dense_stats(model(local_ids).logits, wanted_labels, 1.0)
    output = gemma.forward(model, input_ids=local_ids, **kwargs)
    torch.testing.assert_close(output.log_probs, expected[0])
    assert output.log_probs.shape == local_ids.shape


def test_inputs_embeds_flat_shift_labels_and_ignored_labels():
    gemma = implementation()
    torch.manual_seed(6)
    model = tiny_model()
    embeds = torch.randn(1, 5, 16, requires_grad=True)
    labels = torch.tensor([5, 6, -100, 8, 9])
    expected = dense_stats(model(inputs_embeds=embeds).logits, labels.unsqueeze(0), 1.0)
    output = gemma.forward(model, inputs_embeds=embeds, shift_labels=labels, chunk_size=2)
    torch.testing.assert_close(output.log_probs, expected[0])
    torch.testing.assert_close(output.entropy, expected[1])
    objective(output.log_probs, output.entropy).backward()
    assert torch.isfinite(embeds.grad).all()


@pytest.mark.parametrize("conditional", [False, True])
def test_native_cache_attentions_and_tuple_return(conditional):
    gemma = implementation()
    model = tiny_model(conditional)
    ids = torch.tensor([[3, 4, 5]])
    output = gemma.forward(model, input_ids=ids, use_cache=True, output_attentions=True)
    assert output.past_key_values.get_seq_length() == 3
    assert len(output.attentions) == 2
    continued = gemma.forward(
        model, input_ids=ids[:, :1], past_key_values=output.past_key_values,
        position_ids=torch.tensor([[3]]), use_cache=True,
    )
    assert continued.past_key_values is output.past_key_values
    assert continued.past_key_values.get_seq_length() == 4
    as_tuple = gemma.forward(model, input_ids=ids, use_cache=False, return_dict=False)
    assert isinstance(as_tuple, tuple)
    assert len(as_tuple) == 2
    assert all(value.shape == ids.shape for value in as_tuple)


@pytest.mark.parametrize("selection", [2, torch.tensor([0, 3])])
def test_logits_to_keep_selects_matching_statistics_and_labels(selection):
    gemma = implementation()
    model = tiny_model()
    ids = torch.tensor([[3, 4, 5, 6, 7]])
    labels = ids.roll(-1, -1)
    indices = slice(-selection, None) if isinstance(selection, int) else selection
    expected = dense_stats(model(ids, logits_to_keep=selection).logits, labels[:, indices], 1.0)
    output = gemma.forward(model, input_ids=ids, shift_labels=labels, logits_to_keep=selection)
    torch.testing.assert_close(output.log_probs, expected[0])
    torch.testing.assert_close(output.entropy, expected[1])


def test_real_vocabulary_chunk_bound_and_backward_recomputation(monkeypatch):
    gemma = implementation()
    torch.manual_seed(9)
    hidden = torch.randn(1, 7, 4, requires_grad=True)
    weight = torch.randn(262144, 4, requires_grad=True)
    labels = torch.randint(0, weight.shape[0], (1, 7))
    linear = torch.nn.functional.linear
    calls, saved_shapes = [], []

    def tracked_linear(inputs, weights, bias=None):
        if weights.shape == weight.shape:
            calls.append(inputs.shape)
            assert inputs.numel() // inputs.shape[-1] <= 2
        return linear(inputs, weights, bias)

    def save(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    monkeypatch.setattr(torch.nn.functional, "linear", tracked_linear)
    with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
        log_probs, entropy = gemma.chunked_log_probs_entropy(
            hidden, weight, labels, softcap=30.0, chunk_size=2
        )
    assert len(calls) == 4
    assert not any(len(shape) >= 2 and shape[-1] == 262144 for shape in saved_shapes)
    objective(log_probs, entropy).backward()
    assert len(calls) >= 8
    assert torch.isfinite(weight.grad).all()
    assert torch.isfinite(hidden.grad).all()


@pytest.mark.parametrize("bad_temperature", [0.0, -1.0, float("inf"), float("nan")])
def test_reject_invalid_temperature(bad_temperature):
    gemma = implementation()
    with pytest.raises(ValueError, match="temperature"):
        gemma.chunked_log_probs_entropy(torch.zeros(1, 2, 4), torch.zeros(5, 4),
                                      torch.zeros(1, 2, dtype=torch.long), temperature=bad_temperature)


def test_reject_mismatched_sp_labels_and_missing_labels():
    gemma = implementation()
    model = tiny_model()
    with pytest.raises(ValueError, match="label.*shape|shape.*label"):
        gemma.forward(model, input_ids=torch.tensor([[3, 4, 5, 6]]), shift_labels=torch.tensor([[4, 5]]))
    with pytest.raises(ValueError, match="labels|input_ids"):
        gemma.forward(model, inputs_embeds=torch.randn(1, 3, 16))
    with pytest.raises(ValueError, match="chunk_size"):
        gemma.chunked_log_probs_entropy(torch.randn(1, 2, 4), torch.randn(5, 4),
                                      torch.tensor([[1, 2]]), chunk_size=0)


def test_install_idempotence_and_non_gemma_delegation(monkeypatch):
    gemma = implementation()
    seen = []

    def original(model, use_fused_kernels=False, fused_kernels_backend=None):
        seen.append((model, use_fused_kernels, fused_kernels_backend))
        return "delegated"

    monkeypatch.setattr(monkey_patch, "patch_forward_with_backends", original)
    gemma.install()
    installed = monkey_patch.patch_forward_with_backends
    gemma.install()
    assert monkey_patch.patch_forward_with_backends is installed
    from transformers import Qwen2Config, Qwen2ForCausalLM

    qwen = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=37, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1,
    ))
    previous_forward = type(qwen).forward
    assert installed(qwen, True, "torch") == "delegated"
    assert type(qwen).forward is previous_forward
    assert seen == [(qwen, True, "torch")]


@pytest.mark.parametrize("conditional", [False, True])
@pytest.mark.parametrize("backend", ["torch", "triton", "liger"])
def test_gemma_dispatch_is_instance_local_and_can_be_disabled(monkeypatch, conditional, backend):
    gemma = implementation()
    monkeypatch.setattr(monkey_patch, "patch_forward_with_backends", monkey_patch.patch_forward_with_backends)
    gemma.install()
    model, untouched = tiny_model(conditional), tiny_model(conditional)
    original = type(model).forward
    native_body = type(model.model).forward
    weight = model.lm_head.weight
    dispatch = monkey_patch.patch_forward_with_backends
    dispatch(model, False, backend)
    assert model.forward.__func__ is original
    dispatch(model, True, backend)
    assert model.forward.__func__ is gemma.forward
    assert type(model).forward is original
    assert untouched.forward.__func__ is original
    assert type(model.model).forward is native_body
    assert model.lm_head.weight is weight is model.get_input_embeddings().weight
    assert model(torch.tensor([[3, 4]])).logits is None
    dispatch(model, False, backend)
    assert model.forward.__func__ is original
    assert model(torch.tensor([[3, 4]])).logits.shape == (1, 2, 37)


@pytest.mark.parametrize("conditional", [False, True])
@pytest.mark.parametrize("block_size", [1, 32])
def test_da_kwargs_and_full_sliding_batch_isolation(monkeypatch, conditional, block_size):
    gemma = implementation()
    from closedbook.train.mask import DASpec, block_masks, pack, register_attention
    from transformers.integrations import flex_attention as hf_flex
    from torch.nn.attention.flex_attention import flex_attention

    # Exercise the actual DA adapter and Flex operator, without compiling CPU kernels (patched after
    # registration, which installs the compiled one).
    def eager_flex(query, key, value, training=False, **kwargs):
        return flex_attention(query, key, value, **kwargs)

    register_attention()
    monkeypatch.setattr(hf_flex, "compile_friendly_flex_attention", eager_flex)
    torch.manual_seed(20)
    model = tiny_model(conditional)
    model.set_attn_implementation("da_flex")
    prompt_len, length = 3 * block_size, 3 * block_size + 3
    spec = DASpec(prompt_len, 3, block_size, (0,), (((1, 2),),))
    masks = block_masks(pack([spec, spec], [length, length], 2 * length, "cpu", block_size), sliding_window=3)
    ids = torch.randint(3, 37, (1, 2 * length))
    positions = torch.arange(length).repeat(2).unsqueeze(0)
    seen = []
    decoder = model.model.language_model if conditional else model.model

    def record(module, args, kwargs):
        assert kwargs["da_block_masks"] is masks
        assert kwargs["position_ids"] is positions
        assert kwargs["da_sentinel"] == "preserved"
        seen.append(module.self_attn.layer_type)

    handles = [layer.register_forward_pre_hook(record, with_kwargs=True) for layer in decoder.layers]
    try:
        # The installed Torch explicitly disallows Flex backward on CPU.
        with torch.no_grad():
            output = gemma.forward(
                model, input_ids=ids, shift_labels=ids, position_ids=positions,
                da_block_masks=masks, da_sentinel="preserved", output_hidden_states=True,
            )
    finally:
        for handle in handles:
            handle.remove()
    assert seen == ["sliding_attention", "full_attention"]
    changed = ids.clone()
    changed[:, :length] = 3 + (changed[:, :length] + 10) % 34
    with torch.no_grad():
        other = gemma.forward(model, input_ids=changed, shift_labels=ids, position_ids=positions, da_block_masks=masks)
    torch.testing.assert_close(output.log_probs[:, length:], other.log_probs[:, length:], atol=1e-6, rtol=1e-6)
    q, k = torch.arange(2 * length)[:, None], torch.arange(2 * length)[None, :]
    causal_local = (q // length == k // length) & (q >= k)
    expected_masks = {
        "full_attention": causal_local & ((q % length < prompt_len) | (k % length >= block_size)),
        "sliding_attention": causal_local & (q - k < 3),
    }
    for layer_type, mask in masks.items():
        allowed = mask.mask_mod(torch.tensor(0), torch.tensor(0), q, k)
        assert not allowed[length:, :length].any(), layer_type
        torch.testing.assert_close(allowed, expected_masks[layer_type])

    # Independent dense masks verify both Flex values and differentiable masked semantics.
    dense_masks = {name: torch.zeros(1, 1, 2 * length, 2 * length).masked_fill(~allowed, float("-inf"))
                   for name, allowed in expected_masks.items()}
    native = copy.deepcopy(model)
    native.set_attn_implementation("eager")
    reference = native(ids, attention_mask=dense_masks, position_ids=positions)
    expected = dense_stats(reference.logits, ids, 1.0)
    torch.testing.assert_close(output.log_probs, expected[0], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(output.entropy, expected[1], atol=2e-6, rtol=2e-5)
    model.set_attn_implementation("eager")
    differentiable = gemma.forward(model, input_ids=ids, shift_labels=ids,
                                  position_ids=positions, attention_mask=dense_masks)
    objective(differentiable.log_probs, differentiable.entropy).backward()
    objective(*expected).backward()
    for (name, param), (_, ref) in zip(model.named_parameters(), native.named_parameters(), strict=True):
        torch.testing.assert_close(param.grad, ref.grad, atol=4e-5, rtol=3e-4, msg=name)


def _distributed_worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=90))
    try:
        gemma = implementation()
        mesh = init_device_mesh("cpu", (2,))
        # Rank-distinct hidden states expose full_tensor's default replicated-gradient bug.
        torch.manual_seed(11)
        full_weight = torch.randn(38, 8)
        inputs = torch.randn(2, 1, 5, 8)
        labels = torch.randint(0, 38, (2, 1, 5))
        weight = torch.nn.Parameter(distribute_tensor(full_weight, mesh, [Shard(0)]))
        hidden = inputs[rank].clone().requires_grad_()
        objective(*gemma.chunked_log_probs_entropy(
            hidden, weight, labels[rank], temperature=0.8, softcap=3.0, chunk_size=2
        )).backward()
        reference_weight = full_weight.clone().requires_grad_()
        for r in range(2):
            logits = (torch.nn.functional.linear(inputs[r], reference_weight) / 3.0).tanh() * 3.0
            (objective(*dense_stats(logits, labels[r], 0.8)) / 2).backward()
        torch.testing.assert_close(weight.grad.full_tensor(), reference_weight.grad, atol=2e-5, rtol=2e-4)

        # Real FSDP2 ownership: tied embeddings stay with the root; untied heads stay sharded.
        for tied in (True, False):
            torch.manual_seed(12)
            native = tiny_model(conditional=True, tied=tied)
            model = copy.deepcopy(native)
            model.forward = gemma.forward.__get__(model)
            if not tied:
                fully_shard(model.model.language_model.embed_tokens, mesh=mesh)
                fully_shard(model.lm_head, mesh=mesh)
            for layer in model.model.language_model.layers:
                fully_shard(layer, mesh=mesh)
            fully_shard(model, mesh=mesh)
            if tied:
                assert model.get_input_embeddings().weight is model.lm_head.weight
            batches = torch.randint(3, 37, (2, 2, 1, 5))
            for micro in range(2):
                ids = batches[micro, rank]
                output = model(input_ids=ids, shift_labels=ids.roll(-1, -1), chunk_size=2)
                objective(output.log_probs, output.entropy).backward()
                for r in range(2):
                    ids = batches[micro, r]
                    stats = dense_stats(native(ids).logits, ids.roll(-1, -1), 1.0)
                    (objective(*stats) / 2).backward()
            reference_params = dict(native.named_parameters())
            for name, param in model.named_parameters():
                assert param.grad is not None, name
                torch.testing.assert_close(param.grad.full_tensor(), reference_params[name].grad,
                                           atol=2e-5, rtol=3e-4, msg=f"tied={tied}: {name}")
    finally:
        dist.destroy_process_group()


def test_two_rank_dtensor_reduction_and_fsdp2_tied_gradient_accumulation(tmp_path):
    implementation()
    mp.spawn(_distributed_worker, args=(f"file://{tmp_path / 'gloo'}",), nprocs=2, join=True)


def prepare_implementation():
    gemma = implementation()
    assert hasattr(gemma, "prepare_inputs"), "Gemma SP prepare_inputs is not implemented"
    return gemma.prepare_inputs


def fake_engine(model_type="gemma4", sp=2):
    return SimpleNamespace(
        use_ulysses_sp=sp > 1, ulysses_sequence_parallel_size=sp,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
    )


@pytest.mark.parametrize("rank", [0, 1])
def test_prepare_inputs_slices_global_padding_preserving_labels_and_da_kwargs(monkeypatch, rank):
    prepare = prepare_implementation()
    from verl.utils import ulysses

    monkeypatch.setattr(ulysses, "get_ulysses_sequence_parallel_rank", lambda: rank)
    ids = torch.tensor([[3, 4, 5, 6, 7, 0, 0, 0]])
    positions = torch.tensor([[0, 1, 2, 0, 1, 0, 0, 0]])
    local_labels = torch.tensor([4, 5, 6, 7]) if rank == 0 else torch.tensor([3, 0, 0, 0])
    shift_labels, masks = local_labels.unsqueeze(0), {"full_attention": object()}
    inputs = dict(input_ids=ids, position_ids=positions, attention_mask=None,
                  shift_labels=shift_labels, da_block_masks=masks, temperature=0.7,
                  pixel_values=None, pixel_values_videos=[], input_features=torch.empty(0))
    output_args = {"input_ids_rmpad_rolled": local_labels, "pad_size": 3}
    assert prepare(fake_engine(), inputs, output_args) is inputs
    selection = slice(rank * 4, (rank + 1) * 4)
    torch.testing.assert_close(inputs["input_ids"], ids[:, selection])
    torch.testing.assert_close(inputs["position_ids"], positions[:, selection])
    assert inputs["input_ids"].is_contiguous()
    assert inputs["position_ids"].is_contiguous()
    assert inputs["shift_labels"] is shift_labels
    assert inputs["da_block_masks"] is masks
    assert inputs["temperature"] == 0.7
    assert output_args["input_ids_rmpad_rolled"] is local_labels
    assert output_args["pad_size"] == 3
    # Calling twice must not slice the local shard again.
    local_ids = inputs["input_ids"]
    prepare(fake_engine(), inputs, output_args)
    assert inputs["input_ids"] is local_ids


@pytest.mark.parametrize("model_type,sp", [("qwen3_5", 2), ("gemma4", 1), ("gemma4_text", 2)])
def test_prepare_inputs_noop_other_models_or_sp1(model_type, sp):
    prepare = prepare_implementation()
    inputs = {"input_ids": torch.tensor([[3, 4]]), "pixel_values": torch.ones(1)}
    before = dict(inputs)
    assert prepare(fake_engine(model_type, sp), inputs, {}) is inputs
    assert all(inputs[key] is value for key, value in before.items())


@pytest.mark.parametrize("key", ["pixel_values", "pixel_values_videos", "input_features",
                                "image_position_ids", "video_position_ids", "input_features_mask"])
@pytest.mark.parametrize("payload", [torch.ones(1), [torch.ones(1)]])
def test_prepare_inputs_rejects_nonempty_multimodal_before_slicing(key, payload):
    prepare = prepare_implementation()
    ids = torch.tensor([[3, 4, 5, 6]])
    inputs = {"input_ids": ids, "position_ids": torch.arange(4)[None], key: payload}
    with pytest.raises(NotImplementedError, match="multimodal"):
        prepare(fake_engine(), inputs, {"input_ids_rmpad_rolled": torch.tensor([4, 5])})
    assert inputs["input_ids"] is ids


@pytest.mark.parametrize("positions", [torch.arange(3)[None], None])
def test_prepare_inputs_rejects_invalid_global_position_shape(monkeypatch, positions):
    prepare = prepare_implementation()
    from verl.utils import ulysses

    monkeypatch.setattr(ulysses, "get_ulysses_sequence_parallel_rank", lambda: 0)
    ids = torch.tensor([[3, 4, 5, 6]])
    inputs = {"input_ids": ids, "position_ids": positions}
    with pytest.raises(ValueError, match="position_ids"):
        prepare(fake_engine(), inputs, {"input_ids_rmpad_rolled": torch.tensor([4, 5])})
    assert inputs["input_ids"] is ids


def _sp_prepare_worker(rank, rendezvous, world=2):
    from closedbook.train.mask import block_masks, pack, register_attention
    from transformers.integrations import flex_attention as hf_flex
    from torch.nn.attention.flex_attention import flex_attention
    from verl.utils import ulysses

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=60))
    try:
        gemma = implementation()
        torch.manual_seed(33)
        config = tiny_model(conditional=True, per_layer=4).config
        config.text_config.num_key_value_heads = 2
        if world == 4:
            # Native 31B topology at a quarter of its heads: per SP4 rank 4 query / 2 KV sliding
            # and 4 query / 1 KV global (K=V) heads, as 8/4 and 8/1 in the real model.
            config.text_config.num_attention_heads = 16
            config.text_config.num_key_value_heads = 8
            config.text_config.num_global_key_value_heads = 4
            config.text_config.attention_k_eq_v = True
        model = Gemma4ForConditionalGeneration(config)
        if world == 4:
            full = model.model.language_model.layers[1].self_attn
            assert full.v_proj is None and full.k_proj.out_features == 4 * full.head_dim
        model.set_attn_implementation("eager")
        ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 0]])
        positions = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 0]])
        shifted = torch.tensor([[4, 5, 6, 7, 8, 9, 3, 0]])
        q, k = torch.arange(8)[:, None], torch.arange(8)[None, :]
        local_causal = (q // 4 == k // 4) & (q >= k)
        dense_masks = {
            "full_attention": torch.zeros(1, 1, 8, 8).masked_fill(~local_causal, float("-inf")),
            "sliding_attention": torch.zeros(1, 1, 8, 8).masked_fill(~(local_causal & (q-k < 3)), float("-inf")),
        }
        with torch.no_grad():
            expected = dense_stats(model(ids, position_ids=positions, attention_mask=dense_masks).logits, shifted, 1.0)
        register_attention()
        model.set_attn_implementation("da_flex")
        masks = block_masks(pack([None, None], [4, 4], 8, "cpu", 32), sliding_window=3)
        local = 8 // world
        local_labels = shifted[0, rank * local:(rank + 1) * local]
        inputs = dict(input_ids=ids, position_ids=positions, shift_labels=local_labels[None], da_block_masks=masks)
        ulysses.set_ulysses_sequence_parallel_group(dist.group.WORLD)
        gemma.prepare_inputs(fake_engine(sp=world), inputs, {"input_ids_rmpad_rolled": local_labels, "pad_size": 1})
        assert inputs["input_ids"].shape == (1, local)

        # Gloo lacks list all_to_all; use its real all_to_all_single transport on CPU.
        def gloo_all_to_all(output_list, input_list, group=None, async_op=False):
            assert not async_op
            packed = torch.stack(input_list)
            received = torch.empty_like(packed)
            dist.all_to_all_single(received, packed, group=group)
            for output, value in zip(output_list, received.unbind(), strict=True):
                output.copy_(value)

        def eager_flex(query, key, value, training=False, **kwargs):
            return flex_attention(query, key, value, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(dist, "all_to_all", gloo_all_to_all)
            patch.setattr(hf_flex, "compile_friendly_flex_attention", eager_flex)
            with torch.no_grad():
                output = gemma.forward(model, **inputs)
        for actual, reference in zip((output.log_probs, output.entropy), expected, strict=True):
            torch.testing.assert_close(actual, reference[:, rank * local:(rank + 1) * local], atol=3e-6, rtol=3e-5)
    finally:
        ulysses.set_ulysses_sequence_parallel_group(None)
        dist.destroy_process_group()


def test_prepare_inputs_real_two_rank_gemma_sp_forward(tmp_path):
    prepare_implementation()
    mp.spawn(_sp_prepare_worker, args=(f"file://{tmp_path / 'gloo-sp'}",), nprocs=2, join=True)


def test_prepare_inputs_real_four_rank_gemma_sp4_forward(tmp_path):
    prepare_implementation()
    mp.spawn(_sp_prepare_worker, args=(f"file://{tmp_path / 'gloo-sp4'}", 4), nprocs=4, join=True)


def test_da_flex_rejects_kv_heads_that_do_not_divide_over_sp(monkeypatch):
    from closedbook.train.mask import da_flex_attention
    from verl.utils import ulysses

    # The SP2 tiny gate model (2 KV heads) cannot run SP4; the SP4 gate needs its own heads.
    monkeypatch.setattr(ulysses, "get_ulysses_sequence_parallel_world_size", lambda *a: 4)
    query, key = torch.zeros(1, 4, 8, 16), torch.zeros(1, 2, 8, 16)
    with pytest.raises(NotImplementedError, match="2 KV heads over Ulysses SP 4"):
        da_flex_attention(SimpleNamespace(is_causal=True), query, key, key, None, da_block_masks={})


def tiny_multimodal_model():
    from transformers import Gemma4AudioConfig, Gemma4VisionConfig

    config = tiny_model(conditional=True, per_layer=4).config
    config.vision_config = Gemma4VisionConfig(
        hidden_size=16, intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8,
        patch_size=2, pooling_kernel_size=2, position_embedding_size=16,
        standardize=True,
    )
    config.audio_config = Gemma4AudioConfig(
        hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        output_proj_dims=16, subsampling_conv_channels=(4, 4), conv_kernel_size=3,
    )
    model = Gemma4ForConditionalGeneration(config)
    model.set_attn_implementation("eager")
    return model


@pytest.mark.parametrize("use_fused", [False, True])
def test_language_boundary_freezes_only_multimodal_parameters_before_optimizer(monkeypatch, use_fused):
    gemma = implementation()
    from verl.workers.config.optimizer import FSDPOptimizerConfig, build_optimizer

    monkeypatch.setattr(monkey_patch, "patch_forward_with_backends", monkey_patch.patch_forward_with_backends)
    gemma.install()
    torch.manual_seed(41)
    model = tiny_multimodal_model()
    language = model.model.language_model
    language.norm.weight.requires_grad_(False)
    language_flags = {id(p): p.requires_grad for p in language.parameters()}
    language_flags[id(model.lm_head.weight)] = model.lm_head.weight.requires_grad
    parameters = dict(model.named_parameters())
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    native_forward = type(model).forward
    monkey_patch.apply_monkey_patch(model, use_remove_padding=False, use_fused_kernels=use_fused,
                                   fused_kernels_backend="torch" if use_fused else None)
    multimodal = [p for name in ("vision_tower", "embed_vision", "audio_tower", "embed_audio")
                  for p in getattr(model.model, name).parameters()]
    assert multimodal
    assert all(not p.requires_grad for p in multimodal), "non-language parameters are still trainable"
    assert {id(p): p.requires_grad for p in language.parameters()} == language_flags
    assert model.lm_head.weight is language.embed_tokens.weight
    assert model.lm_head.weight.requires_grad
    assert all(dict(model.named_parameters())[name] is param for name, param in parameters.items())
    assert model.state_dict().keys() == before.keys()
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, before[name], rtol=0, atol=0)
    if not use_fused:
        assert model.forward.__func__ is native_forward

    # Match verl: AdamW receives all parameters, but skips frozen parameters entirely.
    optimizer = build_optimizer(model.parameters(), FSDPOptimizerConfig(lr=0.01, weight_decay=0.1))
    candidates = {id(p) for group in optimizer.param_groups for p in group["params"] if p.requires_grad}
    assert not candidates.intersection(map(id, multimodal))
    assert candidates == {pid for pid, trainable in language_flags.items() if trainable}
    ids = torch.tensor([[3, 4, 5, 6]])
    output = model(ids)
    stats = (output.log_probs, output.entropy) if use_fused else dense_stats(output.logits, ids.roll(-1, -1), 1.0)
    objective(*stats).backward()
    for parameter in language.parameters():
        assert (parameter.grad is not None) == language_flags[id(parameter)]
    assert model.lm_head.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in multimodal)
    optimizer.step()
    assert all(p not in optimizer.state for p in multimodal)
    assert not torch.equal(model.lm_head.weight, before["lm_head.weight"])
    for name, tensor in model.state_dict().items():
        if name.startswith(("model.vision_tower.", "model.embed_vision.", "model.audio_tower.", "model.embed_audio.")):
            torch.testing.assert_close(tensor, before[name], rtol=0, atol=0)
    # Repeated dispatch must not thaw a language parameter frozen by another policy.
    model.lm_head.weight.requires_grad_(False)
    monkey_patch.patch_forward_with_backends(model, use_fused_kernels=use_fused, fused_kernels_backend="torch")
    assert not model.lm_head.weight.requires_grad


def test_language_boundary_export_retains_all_tensors_and_tied_alias(monkeypatch, tmp_path):
    gemma = implementation()
    monkeypatch.setattr(monkey_patch, "patch_forward_with_backends", monkey_patch.patch_forward_with_backends)
    gemma.install()
    model = tiny_multimodal_model()
    original = {name: value.clone() for name, value in model.state_dict().items()}
    monkey_patch.patch_forward_with_backends(model, use_fused_kernels=False)
    assert not model.model.embed_vision.embedding_projection.weight.requires_grad
    model.save_pretrained(tmp_path)
    restored = Gemma4ForConditionalGeneration.from_pretrained(tmp_path)
    assert restored.state_dict().keys() == original.keys()
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)
    assert restored.lm_head.weight is restored.model.language_model.embed_tokens.weight


def test_language_boundary_leaves_non_gemma_parameters_unchanged(monkeypatch):
    gemma = implementation()
    from transformers import Qwen2Config, Qwen2ForCausalLM

    monkeypatch.setattr(monkey_patch, "patch_forward_with_backends", monkey_patch.patch_forward_with_backends)
    gemma.install()
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=37, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1,
    ))
    model.model.vision_tower = torch.nn.Linear(16, 16)
    model.model.norm.weight.requires_grad_(False)
    flags = {name: p.requires_grad for name, p in model.named_parameters()}
    monkey_patch.patch_forward_with_backends(model, use_fused_kernels=False)
    assert {name: p.requires_grad for name, p in model.named_parameters()} == flags
    assert model.model.vision_tower.weight.requires_grad
