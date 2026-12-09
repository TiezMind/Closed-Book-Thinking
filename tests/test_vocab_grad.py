"""verl's fused log-prob forward with an untied, separately fully_shard-ed lm_head (closedbook.train.verl_ext
_patch_vocab_grad): the lm_head gradient must be the data-parallel mean, as FSDP gives the body.
CPU, gloo, 2 ranks."""
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

V, H, T = 32, 8, 6


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, H)
        self.body = nn.Linear(H, H, bias=False)
        self.lm_head = nn.Linear(H, V, bias=False)

    def model(self, input_ids, **kwargs):
        return Out(self.body(self.embed(input_ids)))


class Out(tuple):
    hidden_states = None

    def __new__(cls, h):
        return super().__new__(cls, (h,))


def loss(m, ids, forward):
    return -forward(m, input_ids=ids).log_probs.mean()


def worker(rank, n, port, patched, out):
    try:
        _worker(rank, n, port, patched, out)
    except Exception as e:  # the parent would otherwise wait on the queue until its timeout
        out.put(repr(e))
        raise


def _worker(rank, n, port, patched, out):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=n)
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from verl.models.transformers import qwen3_5

    forward = qwen3_5.forward_with_torch_backend
    if patched:
        from closedbook.train import verl_ext  # noqa: F401  (patches the module attributes)

        forward = qwen3_5.forward_with_torch_backend
    torch.manual_seed(0)
    base, ids = Tiny(), torch.randint(0, V, (n, 1, T))
    m = Tiny()
    m.load_state_dict(base.state_dict())
    mesh = init_device_mesh("cpu", (n,))
    for sub in (m.embed, m.lm_head, m.body):
        fully_shard(sub, mesh=mesh)
    fully_shard(m, mesh=mesh)
    loss(m, ids[rank], forward).backward()
    got = {k: p.grad.full_tensor() for k, p in m.named_parameters()}
    if rank == 0:
        ref = Tiny()
        ref.load_state_dict(base.state_dict())
        sum(loss(ref, ids[i], forward) for i in range(n)).div(n).backward()
        out.put({k: (got[k] - p.grad).abs().max().item() for k, p in ref.named_parameters()})
    dist.destroy_process_group()


def run(patched):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, 2, port, patched, out)) for r in range(2)]
    for p in procs:
        p.start()
    diff = out.get(timeout=300)
    for p in procs:
        p.join(60)
    assert isinstance(diff, dict), diff
    return diff


@pytest.mark.parametrize("patched", [False, True])
def test_fused_lm_head_gradient_is_the_data_parallel_mean(patched):
    diff = run(patched)
    assert diff["body.weight"] < 1e-6
    if patched:
        assert diff["lm_head.weight"] < 1e-6
    else:  # documents the bug the patch fixes
        assert diff["lm_head.weight"] > 1e-3
