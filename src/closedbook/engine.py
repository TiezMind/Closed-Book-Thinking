"""vLLM engine factory and the paper's sampling parameters.

Every arm runs on one engine with one configuration (V1 model runner, piecewise CUDA graphs,
synchronous scheduling), so arms differ only in prompt, mask and controller (closedbook.harness).
"""
import os

# Paper App. D.3 (officially recommended, non-thinking).
SAMPLING = {
    "qwen": dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5),
    "gemma4": dict(temperature=1.0, top_p=0.95, top_k=64),
}
# Model cards, thinking mode for general tasks (protocols with thinking, closedbook.rules).
SAMPLING_THINKING = {
    "qwen": dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0),
    "gemma4": dict(temperature=1.0, top_p=0.95, top_k=64),
}


def make_llm(model, tensor_parallel_size=1, max_model_len=None, gpu_memory_utilization=0.9,
             enable_prefix_caching=True, seed=0, da_hooks=True, **kwargs):
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    os.environ["DA_VLLM_HOOKS"] = "1" if da_hooks else "0"
    from vllm import LLM

    return LLM(
        model=model,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=enable_prefix_caching,
        async_scheduling=False,
        compilation_config={"cudagraph_mode": "PIECEWISE"},
        disable_cascade_attn=True,
        language_model_only=True,
        seed=seed,
        **kwargs,
    )
