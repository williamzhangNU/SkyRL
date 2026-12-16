"""Unit tests for keeping FSDP2 module buffers on device under CPUOffloadPolicy."""

from __future__ import annotations

import socket
from contextlib import contextmanager

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint.state_dict as dcp_sd
from torch import nn
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule, fully_shard

from skyrl.backends.skyrl_train.distributed import fsdp_utils


def _make_tracking_model():
    visited_params: list[str] = []
    visited_buffers: list[str] = []

    class _TrackedModule(nn.Module):
        def __init__(self, tag: str) -> None:
            super().__init__()
            self._tag = tag

        def _apply(self, fn, recurse=True):
            for key, param in self._parameters.items():
                if param is not None:
                    visited_params.append(f"{self._tag}.{key}")
            for key, buf in self._buffers.items():
                if buf is not None:
                    visited_buffers.append(f"{self._tag}.{key}")
            return super()._apply(fn, recurse=recurse)

    class _VisionRotary(_TrackedModule):
        def __init__(self) -> None:
            super().__init__("visual.rotary")
            self.register_buffer("inv_freq", torch.arange(4, dtype=torch.float32), persistent=False)
            self.register_buffer("optional_cache", None, persistent=False)

    class _VisualTower(_TrackedModule):
        def __init__(self) -> None:
            super().__init__("visual")
            self.rotary = _VisionRotary()
            self.visual_scale = nn.Parameter(torch.ones(4))
            self.proj = nn.Linear(4, 4)
            self.register_buffer("persistent_mask", torch.ones(4, dtype=torch.float32), persistent=True)

    class _RootVLM(_TrackedModule):
        def __init__(self) -> None:
            super().__init__("root")
            self.visual = _VisualTower()
            self.root_scale = nn.Parameter(torch.ones(4))
            self.head = nn.Linear(4, 4)
            self.register_buffer("root_none_buf", None, persistent=True)

    return _RootVLM(), visited_params, visited_buffers


@contextmanager
def _single_rank_gloo():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=0,
        world_size=1,
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


def test_fsdp2_load_full_state_dict_cpu_offload_keeps_buffers_on_device(monkeypatch):
    model, visited_params, visited_buffers = _make_tracking_model()
    orig_inv_freq = model.visual.rotary.inv_freq
    orig_mask = model.visual.persistent_mask

    monkeypatch.setattr(dcp_sd, "set_model_state_dict", lambda *a, **kw: None)
    monkeypatch.setattr(fsdp_utils, "_sync_non_persistent_buffers", lambda *a, **kw: None)

    for offload_arg in (CPUOffloadPolicy(pin_memory=True), True):
        visited_params.clear()
        visited_buffers.clear()

        fsdp_utils.fsdp2_load_full_state_dict(model, {}, cpu_offload=offload_arg)

        assert set(visited_params) == {"visual.visual_scale", "root.root_scale"}
        assert visited_buffers == []
        assert model.visual.rotary.inv_freq is orig_inv_freq
        assert model.visual.persistent_mask is orig_mask
        assert model.visual.rotary.optional_cache is None
        assert model.root_none_buf is None


def test_fsdp2_load_full_state_dict_cpu_offload_false_skips_offload(monkeypatch):
    model, _, _ = _make_tracking_model()
    called = False

    def _fail(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(dcp_sd, "set_model_state_dict", lambda *a, **kw: None)
    monkeypatch.setattr(fsdp_utils, "_sync_non_persistent_buffers", lambda *a, **kw: None)
    monkeypatch.setattr(fsdp_utils, "offload_fsdp2_model_to_cpu", _fail)

    fsdp_utils.fsdp2_load_full_state_dict(model, {}, cpu_offload=None)
    fsdp_utils.fsdp2_load_full_state_dict(model, {}, cpu_offload=False)
    assert called is False


def test_manual_offload_still_moves_buffers_and_keep_buffers_handles_meta_and_errors(monkeypatch):
    model, _, visited_buffers = _make_tracking_model()

    fsdp_utils.offload_fsdp2_model_to_cpu(model, empty_cache=False)
    assert "visual.rotary.inv_freq" in visited_buffers
    assert "visual.persistent_mask" in visited_buffers

    model.visual.register_buffer("leftover_meta", torch.empty(3, dtype=torch.float32, device="meta"), persistent=False)
    requested_devices: list[torch.device] = []
    real_empty = torch.empty

    def _spy_empty(*size, **kwargs):
        if "device" in kwargs:
            requested_devices.append(torch.device(kwargs["device"]))
        return real_empty(*size, **{**kwargs, "device": "cpu"})

    monkeypatch.setattr(fsdp_utils, "_current_buffer_device", lambda: torch.device("cuda", 0))
    monkeypatch.setattr(torch, "empty", _spy_empty)
    visited_buffers.clear()

    fsdp_utils.offload_fsdp2_model_to_cpu(model, empty_cache=False, keep_buffers_on_device=True)
    assert requested_devices == [torch.device("cuda", 0)]
    assert model.visual.leftover_meta.device.type != "meta"
    assert visited_buffers == []

    monkeypatch.undo()
    orig_inv_freq = model.visual.rotary.inv_freq
    monkeypatch.setattr(model, "to", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        fsdp_utils.offload_fsdp2_model_to_cpu(model, empty_cache=False, keep_buffers_on_device=True)
    assert model.visual.rotary.inv_freq is orig_inv_freq


def test_real_nested_fsdp2_offload_runs_fsdp_apply_and_preserves_buffers():
    class _RotaryBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(4, 4)
            self.register_buffer("inv_freq", torch.linspace(0.5, 2.0, 4), persistent=False)
            self.register_buffer("scale", torch.ones(4), persistent=True)
            self.register_buffer("empty_buf", None, persistent=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x) * self.inv_freq * self.scale

    class _NestedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = _RotaryBlock()
            self.head = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.block(x))

    with _single_rank_gloo():
        model = _NestedModel()
        policy = CPUOffloadPolicy(pin_memory=False)
        fully_shard(model.block, offload_policy=policy)
        fully_shard(model, offload_policy=policy)

        orig_inv_freq = model.block.inv_freq
        orig_scale = model.block.scale
        apply_modules: list[nn.Module] = []
        orig_apply = FSDPModule._apply

        def _spy_apply(self, fn, recurse=True):
            apply_modules.append(self)
            return orig_apply(self, fn, recurse=recurse)

        FSDPModule._apply = _spy_apply
        try:
            fsdp_utils.offload_fsdp2_model_to_cpu(model, empty_cache=False, keep_buffers_on_device=True)
        finally:
            FSDPModule._apply = orig_apply

        assert model in apply_modules
        assert model.block in apply_modules
        assert model.block.inv_freq is orig_inv_freq
        assert model.block.scale is orig_scale
        assert model.block.empty_buf is None
        out = model(torch.ones(2, 4))
        assert out.shape == (2, 4) and torch.isfinite(out).all()
