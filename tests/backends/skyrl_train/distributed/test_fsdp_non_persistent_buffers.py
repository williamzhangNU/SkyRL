"""CPU unit tests for keeping broadcast non-persistent buffers on their compute device."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn

from skyrl.backends.skyrl_train.distributed import fsdp_utils


class _FakeCudaTensor:
    """Stand-in for a CUDA tensor so `_sync_non_persistent_buffers` runs on CPU-only hosts."""

    def __init__(self, data: torch.Tensor) -> None:
        self.data = data
        self.cpu_called = False

    def cpu(self) -> torch.Tensor:
        self.cpu_called = True
        return self.data.clone()


class _VisionRotaryModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("inv_freq", torch.tensor([1.0, 0.5, 0.25]), persistent=False)
        self.register_buffer("optional_cache", None, persistent=False)
        self.register_buffer("persistent_mask", torch.ones(3), persistent=True)


def test_sync_non_persistent_buffers_keeps_broadcast_tensor_on_device(monkeypatch):
    """`_sync_non_persistent_buffers` must store the broadcast CUDA tensor directly instead of
    moving it back to CPU via `.cpu()`, while leaving `None` and persistent buffers untouched."""
    real_empty = torch.empty

    def _fake_empty(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kw = {k: v for k, v in kwargs.items() if k != "device"}
            return _FakeCudaTensor(real_empty(*args, **kw))
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **kw: _FakeCudaTensor(self.clone()))
    monkeypatch.setattr(torch, "empty", _fake_empty)

    for rank in (0, 1):
        model = _VisionRotaryModel()
        orig_persistent = model.persistent_mask
        broadcast_calls: list[_FakeCudaTensor] = []

        monkeypatch.setattr(dist, "get_rank", lambda r=rank: r)
        monkeypatch.setattr(dist, "broadcast", lambda tensor, src=0, calls=broadcast_calls: calls.append(tensor))

        fsdp_utils._sync_non_persistent_buffers(model, {})

        assert len(broadcast_calls) == 1
        synced = broadcast_calls[0]
        assert model._buffers["inv_freq"] is synced
        assert synced.cpu_called is False
        assert model._buffers["optional_cache"] is None
        assert model._buffers["persistent_mask"] is orig_persistent
