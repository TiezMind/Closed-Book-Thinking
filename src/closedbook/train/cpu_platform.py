"""A CPU "platform" for verl (gloo, no-op device calls), registered by closedbook.train.verl_ext when
VERL_PLATFORM=cpu: the real closedbook.train.sft path on a tiny model on CPU, for the gradient-equivalence gate
(tests/test_bda_rl.py). Not for training."""
from contextlib import contextmanager

import torch
from verl.plugin.platform.platform_base import PlatformBase
from verl.plugin.platform.platform_manager import PlatformRegistry


class _DeviceModule:
    """torch.cpu plus the torch.cuda memory queries verl calls (all 0 on CPU)."""

    def __getattr__(self, name):
        if hasattr(torch.cpu, name):
            return getattr(torch.cpu, name)
        if name == "get_device_name":
            return lambda *a, **k: "CPU"
        if "mem" in name or name.startswith("max_") or name in ("empty_cache", "ipc_collect"):
            return lambda *a, **k: (0, 0) if name == "mem_get_info" else ({} if name.endswith("_stats") else 0)
        raise AttributeError(name)


@PlatformRegistry.register(platform="cpu")
class PlatformCPU(PlatformBase):
    device_name = "cpu"
    vendor_name = "cpu"
    device_module = _DeviceModule()

    def is_available(self):
        return True

    def is_platform_available(self, use_smi_check=False):
        return True

    def current_device(self):
        return "cpu"  # used as a device (model.to(device=...)); an int would mean cuda:<int>

    def device_count(self):
        return 1

    def set_device(self, device_index):
        pass

    def synchronize(self, device_index=None):
        pass

    def manual_seed(self, seed):
        torch.manual_seed(seed)

    def manual_seed_all(self, seed):
        torch.manual_seed(seed)

    def set_allocator_settings(self, settings):
        pass

    def empty_cache(self):
        pass

    def get_device_capability(self, device_index=0):
        return None, None

    def communication_backend_name(self):
        return "gloo"

    def visible_devices_envvar(self):
        return "CUDA_VISIBLE_DEVICES"

    @contextmanager
    def nvtx_range(self, msg):
        yield

    def profiler_start(self):
        pass

    def profiler_stop(self):
        pass

    def ray_resource_name(self):
        return "CPU"

    def ray_noset_envvars(self):
        return []

    def is_ipc_supported(self):
        return False

    def cudart(self):
        return None


def _init_process_group(timeout_second=36000):
    import os
    from datetime import timedelta

    torch.distributed.init_process_group(backend="gloo", timeout=timedelta(seconds=timeout_second))
    return int(os.environ["LOCAL_RANK"]), int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])


def _dense_flex_attention(module, query, key, value, block_mask, scaling=None, softcap=None, s_aux=None,
                          kernel_options=None, **kwargs):
    """transformers' flex_attention_forward as dense SDPA under the BlockMask's mask_mod (FlexAttention
    has no backward on CPU); a row with no visible key gives 0, as in FlexAttention."""
    from torch.nn.attention.flex_attention import create_mask

    assert softcap is None and s_aux is None
    L, S = query.shape[2], key.shape[2]
    m = create_mask(block_mask.mask_mod, None, None, L, S, device=query.device)
    empty = ~m.any(-1, keepdim=True)
    m = m | (empty & torch.eye(L, S, dtype=torch.bool, device=query.device))
    rep = query.shape[1] // key.shape[1]
    key, value = key.repeat_interleave(rep, 1), value.repeat_interleave(rep, 1)
    out = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=m, scale=scaling)
    out = out.masked_fill(empty, 0.0)
    return out.transpose(1, 2).contiguous(), None


import transformers.integrations.flex_attention  # noqa: E402
import verl.utils.distributed  # noqa: E402

verl.utils.distributed.initialize_global_process_group = _init_process_group  # its "cpu:gloo,<device>:..." repeats cpu
transformers.integrations.flex_attention.flex_attention_forward = _dense_flex_attention
