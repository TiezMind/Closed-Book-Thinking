"""Roofline decode wall-time per response (paper Sec. 3, Sec. 5.4 and App. C).

T = 2·N_active·D / (F·MFU) + A·b_kv / (W·MBU) + s_local·D / (W·MBU), with D decode steps,
A attended tokens, b_kv the global-attention KV bytes per token and s_local the fixed
per-step read of the efficient layers. Hardware: one B200 in bf16.
"""
from dataclasses import dataclass

PEAK_FLOPS = 2.25e15
PEAK_BW = 8e12
MFU = 0.40
MBU = 0.70


@dataclass(frozen=True)
class ModelCost:
    active_params: float
    kv_bytes_per_token: int  # global-attention layers, K and V, bf16
    local_bytes_per_step: float  # SWA window or GDN state, bf16


# Paper Table 5 / App. C constants.
MODELS = {
    "gemma-4-31B-it": ModelCost(31e9, 81_920, 838.9e6),
    "Qwen3.6-27B": ModelCost(27e9, 65_536, 78.45e6),
}


def wall_time(model, decode_steps, attended):
    """Per-response roofline decode time in seconds, split into its three terms."""
    c = MODELS[model]
    matmul = 2 * c.active_params * decode_steps / (PEAK_FLOPS * MFU)
    global_mem = attended * c.kv_bytes_per_token / (PEAK_BW * MBU)
    local_mem = c.local_bytes_per_step * decode_steps / (PEAK_BW * MBU)
    return {"matmul": matmul, "global_memory": global_mem, "local_memory": local_mem,
            "total": matmul + global_mem + local_mem}
