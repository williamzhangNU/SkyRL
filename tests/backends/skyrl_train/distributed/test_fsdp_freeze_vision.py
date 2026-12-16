"""CPU unit tests for `freeze_vision` config plumbing, strategy validation, FSDP vision-tower freezing,
and LoRA optimizer checkpoint compatibility."""

import logging
import sys
import types

import pytest
import torch
import torch.nn as nn

from skyrl.backends.skyrl_train.distributed.fsdp_strategy import FSDPStrategy
from skyrl.backends.skyrl_train.distributed.fsdp_utils import freeze_vision_modules
from skyrl.train.config import (
    FSDPConfig,
    OptimizerConfig,
    PolicyConfig,
    SFTConfig,
    TrainerConfig,
    build_skyrl_config_for_sft,
    validate_sft_cfg,
)


class _DummyQwen35VLM(nn.Module):
    """Mirrors Qwen3_5ForConditionalGeneration hierarchy: `model.visual` + `model.language_model` + `lm_head`."""

    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.visual = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
        self.model.language_model = nn.Linear(8, 8)
        self.lm_head = nn.Linear(8, 16)


class _DummyTopLevelVisualVLM(nn.Module):
    """Mirrors VLM checkpoints exposing `visual` directly on the root model."""

    def __init__(self) -> None:
        super().__init__()
        self.visual = nn.Linear(4, 4)
        self.language_model = nn.Linear(4, 4)


def test_sft_and_policy_config_freeze_vision_default_and_override():
    default_sft = SFTConfig()
    assert default_sft.freeze_vision is False
    assert PolicyConfig().freeze_vision is False
    assert build_skyrl_config_for_sft(default_sft).trainer.policy.freeze_vision is False

    enabled_sft = SFTConfig.from_cli_overrides(["freeze_vision=true", "strategy=fsdp", "model.path=test/vlm"])
    assert enabled_sft.freeze_vision is True
    assert build_skyrl_config_for_sft(enabled_sft).trainer.policy.freeze_vision is True


def test_freeze_vision_rejects_non_fsdp_strategy():
    megatron_sft = SFTConfig.from_cli_overrides(["freeze_vision=true", "strategy=megatron", "model.path=test/vlm"])
    with pytest.raises(ValueError, match="freeze_vision=True is only supported with strategy='fsdp'"):
        validate_sft_cfg(megatron_sft)
    with pytest.raises(ValueError, match="freeze_vision=True is only supported with strategy='fsdp'"):
        build_skyrl_config_for_sft(megatron_sft)

    with pytest.raises(ValueError, match="freeze_vision=True is only supported with strategy='fsdp'"):
        TrainerConfig(strategy="megatron", policy=PolicyConfig(freeze_vision=True))

    # FSDP strategy succeeds.
    fsdp_trainer = TrainerConfig(strategy="fsdp", policy=PolicyConfig(freeze_vision=True))
    assert fsdp_trainer.policy.freeze_vision is True


def test_freeze_vision_modules_freezes_model_visual_and_keeps_llm_trainable(caplog):
    vlm = _DummyQwen35VLM()
    # Negative baseline: before freezing, every visual and LLM parameter is trainable.
    assert all(p.requires_grad for p in vlm.model.visual.parameters())
    assert all(p.requires_grad for p in vlm.model.language_model.parameters())
    assert all(p.requires_grad for p in vlm.lm_head.parameters())

    expected_frozen = sum(p.numel() for p in vlm.model.visual.parameters())
    expected_trainable = sum(p.numel() for p in vlm.model.language_model.parameters()) + sum(
        p.numel() for p in vlm.lm_head.parameters()
    )

    with caplog.at_level(logging.INFO):
        frozen, trainable = freeze_vision_modules(vlm)

    assert frozen == expected_frozen
    assert trainable == expected_trainable
    assert all(not p.requires_grad for p in vlm.model.visual.parameters())
    assert all(p.requires_grad for p in vlm.model.language_model.parameters())
    assert all(p.requires_grad for p in vlm.lm_head.parameters())
    assert f"froze {expected_frozen} parameters" in caplog.text


def test_freeze_vision_modules_supports_top_level_visual_and_alias_dedup():
    vlm = _DummyTopLevelVisualVLM()
    expected_frozen = sum(p.numel() for p in vlm.visual.parameters())
    expected_trainable = sum(p.numel() for p in vlm.language_model.parameters())

    frozen, trainable = freeze_vision_modules(vlm)
    assert frozen == expected_frozen
    assert trainable == expected_trainable
    assert all(not p.requires_grad for p in vlm.visual.parameters())
    assert all(p.requires_grad for p in vlm.language_model.parameters())

    # Alias property (`vlm2.visual is vlm2.model.visual`) must not double-count frozen params.
    vlm2 = _DummyQwen35VLM()
    vlm2.visual = vlm2.model.visual
    expected_frozen_2 = sum(p.numel() for p in vlm2.model.visual.parameters())
    frozen2, _ = freeze_vision_modules(vlm2)
    assert frozen2 == expected_frozen_2


def test_freeze_vision_modules_raises_when_no_vision_module_found():
    text_only = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    with pytest.raises(ValueError, match="no vision encoder submodule"):
        freeze_vision_modules(text_only)

    empty_visual = nn.Module()
    empty_visual.visual = nn.Module()
    empty_visual.language_model = nn.Linear(4, 4)
    with pytest.raises(ValueError, match="no vision encoder submodule"):
        freeze_vision_modules(empty_visual)


def test_fsdp_strategy_optimizer_preserves_lora_checkpoint_load_state_dict(monkeypatch):
    """Existing LoRA checkpoints store all model parameters (including frozen base weights) in AdamW's
    param group. When freeze_vision=False (and even when frozen params exist), FSDPStrategy must keep
    the full parameter list so legacy LoRA optimizer checkpoints load without size mismatch, while
    AdamW naturally skips grad=None frozen parameters with zero state allocation."""

    class _DummyLoRAModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = nn.Linear(8, 8)
            self.lora_a = nn.Linear(8, 2, bias=False)
            self.lora_b = nn.Linear(2, 8, bias=False)
            for p in self.base.parameters():
                p.requires_grad_(False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base(x) + self.lora_b(self.lora_a(x))

    # Legacy checkpoint saved with all parameters in AdamW's param group.
    legacy_model = _DummyLoRAModel()
    legacy_opt = torch.optim.AdamW(legacy_model.parameters(), lr=1e-3, weight_decay=0.1)
    x = torch.randn(2, 8)
    legacy_model(x).sum().backward()
    legacy_opt.step()
    legacy_state_dict = legacy_opt.state_dict()

    # Build fresh optimizer via FSDPStrategy._fsdp_init_train_model.
    new_model = _DummyLoRAModel()
    strategy = FSDPStrategy(
        fsdp_config=FSDPConfig(),
        optimizer_config=OptimizerConfig(lr=1e-3, weight_decay=0.1),
        fsdp_strategy="fsdp",
        num_training_steps=10,
    )
    monkeypatch.setattr(strategy, "_fsdp_init_model", lambda model, is_train, is_wrapped: model)
    _, new_opt, _ = strategy._fsdp_init_train_model(new_model, None, None)

    assert new_opt is not None
    # Must load legacy LoRA optimizer checkpoint cleanly without param-group size mismatch.
    new_opt.load_state_dict(legacy_state_dict)

    # Frozen base weights must remain untouched and hold no optimizer state after a step.
    base_weight_before = new_model.base.weight.detach().clone()
    new_opt.zero_grad()
    new_model(x).sum().backward()
    new_opt.step()
    assert torch.equal(new_model.base.weight, base_weight_before)
    assert all(p not in new_opt.state for p in new_model.base.parameters())
    assert all(p in new_opt.state for p in new_model.lora_a.parameters())


def test_fsdp_worker_init_model_respects_freeze_vision_flag(monkeypatch):
    """Verify FSDPPolicyWorkerBase.init_model freezes visual before strategy.prepare when freeze_vision=True
    and leaves visual trainable when freeze_vision=False."""
    if "ray" not in sys.modules:
        monkeypatch.setitem(sys.modules, "ray", types.ModuleType("ray"))

    from skyrl.backends.skyrl_train.workers.fsdp import fsdp_worker

    for freeze_flag in (False, True):
        vlm = _DummyQwen35VLM()
        observed_visual_grads: list[bool] = []
        observed_llm_grads: list[bool] = []

        class _FakeStrategy:
            def __init__(self, **kwargs):
                self.device_mesh = None

            def setup_distributed(self):
                pass

            def prepare(self, pair):
                wrapped, _, _ = pair
                observed_visual_grads.extend(p.requires_grad for p in wrapped.model.model.visual.parameters())
                observed_llm_grads.extend(p.requires_grad for p in wrapped.model.model.language_model.parameters())
                return wrapped, object(), object()

        class _FakeWrapper:
            def __init__(self, *args, **kwargs):
                self.model = vlm

            def gradient_checkpointing_enable(self, **kwargs):
                pass

        monkeypatch.setattr(fsdp_worker, "FSDPStrategy", _FakeStrategy)
        monkeypatch.setattr(fsdp_worker, "HFModelWrapper", _FakeWrapper)
        monkeypatch.setattr(fsdp_worker, "should_use_meta_init", lambda **kwargs: False)
        monkeypatch.setattr(
            fsdp_worker.AutoConfig,
            "from_pretrained",
            staticmethod(lambda *a, **k: types.SimpleNamespace(vision_config=object(), tie_word_embeddings=False)),
        )
        monkeypatch.setattr(fsdp_worker, "build_profiler_from_policy_cfg", lambda cfg: None)

        worker = fsdp_worker.FSDPPolicyWorkerBase.__new__(fsdp_worker.FSDPPolicyWorkerBase)
        worker.cfg = types.SimpleNamespace(
            strategy="fsdp",
            seed=42,
            micro_train_batch_size_per_gpu=1,
            flash_attn=False,
            bf16=True,
            remove_microbatch_padding=False,
            logprobs_chunk_size=1024,
            gradient_checkpointing=False,
            gradient_checkpointing_use_reentrant=False,
            policy=PolicyConfig(freeze_vision=freeze_flag),
        )
        worker._seq_parallel_monkey_patch = lambda model: None
        worker._set_expandable_segments = lambda enabled: None

        worker.init_model("dummy/vlm", num_training_steps=10)

        assert observed_visual_grads, "expected visual parameters to be inspected"
        assert observed_llm_grads, "expected llm parameters to be inspected"
        if freeze_flag:
            assert all(not g for g in observed_visual_grads)
            assert all(g for g in observed_llm_grads)
        else:
            assert all(g for g in observed_visual_grads)
            assert all(g for g in observed_llm_grads)
