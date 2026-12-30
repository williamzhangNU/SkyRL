import ast
import os
import runpy
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _verify():
    runpy.run_path(str(DISTRIBUTED / "nccl_canary.py"))[
        "verify_collective_rank_order"
    ]()


def _worker(rank, store):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=store,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=30),
    )
    try:
        _verify()
        value = torch.tensor(rank)
        dist.all_reduce(value)
        assert value.item() == 6
    finally:
        dist.destroy_process_group()


def _inject(monkeypatch, fault):
    sizes = []
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 4)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(dist, "get_backend", lambda group: "gloo")

    def gather(out, src, group):
        sizes.append(out.nbytes)
        assert src.dtype == torch.int32
        rows = out.view(4, -1)
        for i in range(4):
            rows[i] = src + 1024 * i
        if fault == "all_gather" and out.nbytes <= 324 * 1024:
            rows[:2] = rows[[1, 0]]

    def scatter(out, src, op, group):
        sizes.append(src.nbytes)
        assert op == dist.ReduceOp.SUM
        rows = src.view(4, -1)
        if fault == "reduce_scatter" and src.nbytes <= 64 * 1024:
            rows[:2] = rows[[1, 0]]
        out.copy_(4 * rows[0])

    def reduce(flag, op, group):
        assert op == dist.ReduceOp.SUM
        assert flag.item() == (fault != "peer")
        flag.fill_(1)

    monkeypatch.setattr(dist, "all_gather_single", gather, raising=False)
    monkeypatch.setattr(dist, "reduce_scatter_single", scatter, raising=False)
    monkeypatch.setattr(dist, "all_reduce", reduce)
    with pytest.raises(RuntimeError, match="NCCL" if fault == "peer" else fault):
        _verify()
    assert sizes == [16384, 262144, 1048576, 4096, 65536, 1048576]


def test_canary_rejects_peer_only_failure(monkeypatch):
    _inject(monkeypatch, "peer")


def test_canary_passes_on_gloo_4_ranks(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "store").as_uri(),), nprocs=4)


def test_canary_noop_when_uninitialized_or_world_size_1(monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    _verify()
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 1)
    _verify()


def test_canary_catches_all_gather_small_chunk_swap_only(monkeypatch):
    _inject(monkeypatch, "all_gather")


def test_canary_catches_reduce_scatter_small_chunk_swap_only(monkeypatch):
    _inject(monkeypatch, "reduce_scatter")


def test_canary_selects_cuda_on_hybrid_nccl_backend(monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 4)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(dist, "get_backend", lambda group: "cpu:gloo,cuda:nccl")

    # Fail closed if composite NCCL backend is configured without CUDA available.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        _verify()

    # Select CUDA device (never CPU gloo) on hybrid "cpu:gloo,cuda:nccl" backend.
    seen_devices = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)

    def capture_arange(*args, **kwargs):
        seen_devices.append(kwargs.get("device"))
        raise StopIteration("device-checked")

    monkeypatch.setattr(torch, "arange", capture_arange)
    with pytest.raises(StopIteration, match="device-checked"):
        _verify()
    assert seen_devices == [torch.device("cuda", 2)]


DISTRIBUTED = (
    Path(__file__).resolve().parents[4] / "skyrl/backends/skyrl_train/distributed"
)


def test_fsdp_strategy_setup_distributed_invokes_canary(monkeypatch):
    # Exercise the setup method independently of the optional model and optimizer imports.
    path = DISTRIBUTED / "fsdp_strategy.py"
    cls = next(
        n
        for n in ast.parse(path.read_text()).body
        if getattr(n, "name", "") == "FSDPStrategy"
    )
    setup = next(n for n in cls.body if getattr(n, "name", "") == "setup_distributed")
    groups = [Mock(), Mock()]
    mesh = Mock(ndim=2)
    mesh.get_all_groups.return_value = groups
    mesh.get_group.side_effect = groups.__getitem__
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setattr(
        dist, "get_world_size", lambda group=None: 4 if group is None else 2
    )
    verify = Mock()
    scope = dict(
        os=os,
        dist=dist,
        torch=torch,
        create_device_mesh=Mock(return_value=mesh),
        verify_collective_rank_order=verify,
    )
    exec(compile(ast.Module([setup], []), str(path), "exec"), scope)
    strategy = SimpleNamespace(
        seed=42, set_seed=Mock(), fsdp_config=SimpleNamespace(fsdp_size=2)
    )
    scope["setup_distributed"](strategy)
    assert [call.args[0] for call in verify.call_args_list] == [
        *groups,
        dist.group.WORLD,
    ]
