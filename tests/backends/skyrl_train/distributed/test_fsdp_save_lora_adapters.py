"""Unit tests for FSDPStrategy._save_lora_adapters under PEFT >= 0.21."""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from peft.utils.save_and_load import get_peft_model_state_dict
from safetensors.torch import load_file
from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard

from skyrl.backends.skyrl_train.distributed import fsdp_utils


@pytest.fixture(scope="session", autouse=True)
def ray_init():
    # This test invokes _save_lora_adapters directly; no Ray actors are needed.
    yield


def _import_fsdp_strategy():
    if (
        "skyrl.backends.skyrl_train.distributed.fsdp_strategy" in sys.modules
        or importlib.util.find_spec("flash_attn") is not None
    ):
        from skyrl.backends.skyrl_train.distributed.fsdp_strategy import FSDPStrategy

        return FSDPStrategy

    fake_flash_attn = ModuleType("flash_attn")
    fake_bert_padding = ModuleType("flash_attn.bert_padding")
    fake_bert_padding.pad_input = lambda *args, **kwargs: None
    fake_bert_padding.unpad_input = lambda *args, **kwargs: None
    stubs = {"flash_attn": fake_flash_attn, "flash_attn.bert_padding": fake_bert_padding}
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        from skyrl.backends.skyrl_train.distributed.fsdp_strategy import FSDPStrategy
    finally:
        for key, prev in saved.items():
            if prev is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev

    return FSDPStrategy


class _TinyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(4, 4, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.self_attn.q_proj(x)


class _TinyTextBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_TinyLayer(), _TinyLayer()])


class _TinyVLMBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.language_model = _TinyTextBackbone()


class _TinyCausalLM(nn.Module):
    def __init__(self, vlm: bool) -> None:
        super().__init__()
        self.config = SimpleNamespace(use_return_dict=True, is_encoder_decoder=False)
        self.model = _TinyVLMBackbone() if vlm else _TinyTextBackbone()

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        layers = self.model.language_model.layers if hasattr(self.model, "language_model") else self.model.layers
        for layer in layers:
            x = layer(x)
        return x


def _make_peft_model(vlm: bool):
    torch.manual_seed(0)
    base = _TinyCausalLM(vlm=vlm)
    lora_cfg = LoraConfig(
        r=2,
        lora_alpha=4,
        target_modules=["q_proj"],
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )
    return get_peft_model(base, lora_cfg)


def _make_strategy(rank_0: bool = True):
    return SimpleNamespace(is_rank_0=lambda: rank_0, print=lambda msg: None)


@pytest.mark.parametrize("vlm", [False, True], ids=["text", "vlm"])
def test_save_lora_adapters_writes_non_empty_peft_state_dict(tmp_path, monkeypatch, vlm):
    FSDPStrategy = _import_fsdp_strategy()
    peft_model = _make_peft_model(vlm=vlm)
    expected = get_peft_model_state_dict(peft_model)
    assert len(expected) == 4

    barriers = 0

    def _barrier():
        nonlocal barriers
        barriers += 1

    monkeypatch.setattr(dist, "barrier", _barrier)
    FSDPStrategy._save_lora_adapters(_make_strategy(rank_0=True), peft_model, str(tmp_path))

    adapter_dir = tmp_path / "lora_adapter"
    weights_path = adapter_dir / "adapter_model.safetensors"
    config_path = adapter_dir / "adapter_config.json"

    assert weights_path.exists()
    assert weights_path.stat().st_size > 16
    saved = load_file(str(weights_path))
    assert saved.keys() == expected.keys()
    for key, tensor in expected.items():
        assert torch.equal(saved[key], tensor)

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    assert cfg["peft_type"] == "LORA"
    assert cfg["task_type"] == "CAUSAL_LM"
    assert barriers == 1


def test_save_lora_adapters_raises_on_empty_lora_params(tmp_path, monkeypatch):
    FSDPStrategy = _import_fsdp_strategy()
    peft_model = _make_peft_model(vlm=True)

    monkeypatch.setattr(fsdp_utils, "collect_lora_params", lambda module: {})
    barriers = 0

    def _barrier():
        nonlocal barriers
        barriers += 1

    monkeypatch.setattr(dist, "barrier", _barrier)
    with pytest.raises(RuntimeError, match="non-empty LoRA state_dict"):
        FSDPStrategy._save_lora_adapters(_make_strategy(rank_0=True), peft_model, str(tmp_path))

    adapter_dir = tmp_path / "lora_adapter"
    assert not adapter_dir.exists()
    assert barriers == 0


def test_save_lora_adapters_collects_on_non_rank_0_and_skips_write(tmp_path, monkeypatch):
    FSDPStrategy = _import_fsdp_strategy()
    peft_model = _make_peft_model(vlm=True)
    calls = 0
    real_collect = fsdp_utils.collect_lora_params

    def _spy_collect(module):
        nonlocal calls
        calls += 1
        return real_collect(module)

    barriers = 0

    def _barrier():
        nonlocal barriers
        barriers += 1

    monkeypatch.setattr(fsdp_utils, "collect_lora_params", _spy_collect)
    monkeypatch.setattr(dist, "barrier", _barrier)
    FSDPStrategy._save_lora_adapters(_make_strategy(rank_0=False), peft_model, str(tmp_path))

    assert calls == 1
    assert barriers == 1
    assert not (tmp_path / "lora_adapter").exists()

    monkeypatch.setattr(fsdp_utils, "collect_lora_params", lambda module: {})
    with pytest.raises(RuntimeError, match="non-empty LoRA state_dict"):
        FSDPStrategy._save_lora_adapters(_make_strategy(rank_0=False), peft_model, str(tmp_path))
    assert barriers == 1


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _fsdp2_save_worker(rank: int, world_size: int, port: int, ckpt_dir: str, cpu_offload: bool) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        FSDPStrategy = _import_fsdp_strategy()
        peft_model = _make_peft_model(vlm=True)
        offload_policy = CPUOffloadPolicy(pin_memory=False) if cpu_offload else None
        for layer in peft_model.base_model.model.model.language_model.layers:
            fully_shard(layer, offload_policy=offload_policy)
        fully_shard(peft_model, offload_policy=offload_policy)

        FSDPStrategy._save_lora_adapters(_make_strategy(rank_0=(rank == 0)), peft_model, ckpt_dir)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("cpu_offload", [False, True], ids=["no-offload", "cpu-offload"])
def test_save_lora_adapters_fsdp2_two_rank_gloo(tmp_path, cpu_offload):
    expected = get_peft_model_state_dict(_make_peft_model(vlm=True))
    assert len(expected) == 4
    port = _find_free_port()
    mp.spawn(_fsdp2_save_worker, args=(2, port, str(tmp_path), cpu_offload), nprocs=2, join=True)

    weights_path = tmp_path / "lora_adapter" / "adapter_model.safetensors"
    assert weights_path.exists()
    assert weights_path.stat().st_size > 16
    saved = load_file(str(weights_path))
    assert saved.keys() == expected.keys()
    for key, tensor in expected.items():
        assert torch.isfinite(saved[key]).all()
        assert torch.equal(saved[key], tensor)
        if "lora_A" in key:
            assert saved[key].abs().sum().item() > 0
