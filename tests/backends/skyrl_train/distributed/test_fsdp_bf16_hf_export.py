"""CPU unit tests for FSDPStrategy.save_hf_model() BF16 downcast and state_dict cleanup."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from skyrl.backends.skyrl_train.distributed import fsdp_strategy as fsdp_strategy_mod
from skyrl.backends.skyrl_train.distributed.fsdp_strategy import FSDPStrategy
from skyrl.train.config import FSDPConfig, ModelConfig


class _FakeHFModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            architectures=["Qwen3_5ForConditionalGeneration"],
            name_or_path="fake/model",
            save_pretrained=lambda work_dir: None,
        )
        self.saved_state_dict: dict[str, torch.Tensor] | None = None

    def save_pretrained(self, save_directory, *, state_dict=None, safe_serialization=True, **kwargs):
        assert safe_serialization is True
        # Snapshot dtypes and reference so we can inspect what save_pretrained received
        # and verify the caller cleared output_state_dict afterwards.
        self.saved_state_dict = {k: v.clone() for k, v in state_dict.items()}
        self.received_dict_ref = state_dict


def _make_sample_state_dict() -> dict[str, torch.Tensor]:
    return {
        "model.language_model.embed_tokens.weight": torch.randn(16, 8, dtype=torch.float32),
        "model.language_model.layers.0.mlp.weight": torch.randn(8, 8, dtype=torch.float32),
        "model.language_model.layers.0.input_layernorm.weight": torch.ones(8, dtype=torch.float32),
        "model.language_model.layers.0.self_attn.q_norm.weight": torch.ones(4, dtype=torch.float32),
        "model.language_model.layers.0.linear_attn.A_log": torch.linspace(1.1, 2.2, 4, dtype=torch.float32),
        "model.visual.patch_embed.weight": torch.randn(4, 3, 2, 2, dtype=torch.float32),
        "lm_head.weight": torch.randn(16, 8, dtype=torch.float32),
        "model.rotary_emb.step_idx": torch.tensor([1, 2], dtype=torch.int64),
    }


def test_save_hf_model_downcasts_to_bf16_preserving_fp32_modules_and_1d_norms(tmp_path, monkeypatch):
    sd = _make_sample_state_dict()
    a_log_orig = sd["model.language_model.layers.0.linear_attn.A_log"].clone()
    vis_orig = sd["model.visual.patch_embed.weight"].clone()
    norm_orig = sd["model.language_model.layers.0.input_layernorm.weight"].clone()

    monkeypatch.setattr(fsdp_strategy_mod, "fsdp2_get_full_state_dict", lambda *a, **k: sd)
    monkeypatch.setattr(fsdp_strategy_mod.dist, "barrier", lambda: None)
    monkeypatch.setattr(fsdp_strategy_mod, "check_is_vlm", lambda cfg: False)

    strategy = FSDPStrategy(
        fsdp_config=FSDPConfig(fp32_modules=["model.visual", "A_log"]),
        model_config=ModelConfig(path="fake/model"),
        bf16=True,
    )
    monkeypatch.setattr(strategy, "is_rank_0", lambda: True)

    model = _FakeHFModel()
    strategy.save_hf_model(model, str(tmp_path / "export"))

    saved = model.saved_state_dict
    assert saved is not None
    # Heavy 2D weights downcast to bfloat16.
    for bf16_key in (
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.mlp.weight",
        "lm_head.weight",
    ):
        assert saved[bf16_key].dtype == torch.bfloat16, bf16_key

    # fp32_modules matches and 1D norm params stay strictly float32 with zero drift.
    for fp32_key in (
        "model.language_model.layers.0.input_layernorm.weight",
        "model.language_model.layers.0.self_attn.q_norm.weight",
        "model.language_model.layers.0.linear_attn.A_log",
        "model.visual.patch_embed.weight",
    ):
        assert saved[fp32_key].dtype == torch.float32, fp32_key
    assert torch.equal(saved["model.language_model.layers.0.linear_attn.A_log"], a_log_orig)
    assert torch.equal(saved["model.visual.patch_embed.weight"], vis_orig)
    assert torch.equal(saved["model.language_model.layers.0.input_layernorm.weight"], norm_orig)

    # Non-floating buffers keep their original dtype.
    assert saved["model.rotary_emb.step_idx"].dtype == torch.int64

    # Temporary state_dict must be cleared after save_pretrained to release rank-0 host RAM.
    assert len(model.received_dict_ref) == 0


def test_save_hf_model_keeps_fp32_when_bf16_disabled(tmp_path, monkeypatch):
    sd = _make_sample_state_dict()
    monkeypatch.setattr(fsdp_strategy_mod, "fsdp2_get_full_state_dict", lambda *a, **k: sd)
    monkeypatch.setattr(fsdp_strategy_mod.dist, "barrier", lambda: None)
    monkeypatch.setattr(fsdp_strategy_mod, "check_is_vlm", lambda cfg: False)

    strategy = FSDPStrategy(
        fsdp_config=FSDPConfig(fp32_modules=["model.visual", "A_log"]),
        model_config=ModelConfig(path="fake/model"),
        bf16=False,
    )
    monkeypatch.setattr(strategy, "is_rank_0", lambda: True)

    model = _FakeHFModel()
    strategy.save_hf_model(model, str(tmp_path / "export"))

    saved = model.saved_state_dict
    assert saved is not None
    assert saved["model.language_model.layers.0.mlp.weight"].dtype == torch.float32
    assert saved["lm_head.weight"].dtype == torch.float32
    assert len(model.received_dict_ref) == 0


def test_downcast_memoizes_tied_weights():
    """Tied weights sharing storage keep identical storage after BF16 downcast."""
    shared = torch.randn(16, 8, dtype=torch.float32)
    sd = {
        "model.embed_tokens.weight": shared,
        "lm_head.weight": shared,
        "model.layers.0.mlp.weight": torch.randn(8, 8, dtype=torch.float32),
    }
    strategy = FSDPStrategy(
        fsdp_config=FSDPConfig(),
        model_config=ModelConfig(path="fake/model"),
        bf16=True,
    )
    strategy._downcast_state_dict_to_bf16_inplace(sd)

    assert sd["model.embed_tokens.weight"].dtype == torch.bfloat16
    assert sd["lm_head.weight"].dtype == torch.bfloat16
    assert sd["model.embed_tokens.weight"] is sd["lm_head.weight"]
    assert (
        sd["model.embed_tokens.weight"].untyped_storage().data_ptr()
        == sd["lm_head.weight"].untyped_storage().data_ptr()
    )


def test_save_hf_model_writes_bfloat16_config_json_for_pretrained_and_nested_text_config(tmp_path, monkeypatch):
    """Real PreTrainedModel.save_pretrained writes float32 from live FP32 FSDP master weights;
    save_hf_model must rewrite exported config.json (root and nested text_config) to bfloat16."""
    import json

    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3_5Config, Qwen3_5ForConditionalGeneration

    monkeypatch.setattr(fsdp_strategy_mod.dist, "barrier", lambda: None)
    monkeypatch.setattr(fsdp_strategy_mod, "check_is_vlm", lambda cfg: False)

    # 1. Plain causal LM (Llama) with tied embeddings.
    llama_cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        tie_word_embeddings=True,
    )
    llama = LlamaForCausalLM(llama_cfg)  # live FP32 parameters
    monkeypatch.setattr(
        fsdp_strategy_mod, "fsdp2_get_full_state_dict", lambda *a, **k: {k: v.detach().clone() for k, v in llama.state_dict().items()}
    )

    strategy_bf16 = FSDPStrategy(
        fsdp_config=FSDPConfig(),
        model_config=ModelConfig(path="fake/llama"),
        bf16=True,
    )
    monkeypatch.setattr(strategy_bf16, "is_rank_0", lambda: True)

    out_llama = tmp_path / "llama_bf16"
    strategy_bf16.save_hf_model(llama, str(out_llama))
    llama_disk_cfg = json.loads((out_llama / "config.json").read_text())
    assert llama_disk_cfg.get("dtype") == "bfloat16" or llama_disk_cfg.get("torch_dtype") == "bfloat16"
    assert llama_disk_cfg.get("dtype") != "float32"
    assert llama_disk_cfg.get("torch_dtype") != "float32"

    # 2. Nested VLM config (Qwen3.5) with explicit float32 on text_config.
    qwen_cfg = Qwen3_5Config(
        text_config=dict(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            layer_types=["full_attention"],
            dtype="float32",
        ),
        vision_config=dict(
            depth=1,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            out_hidden_size=16,
        ),
    )
    qwen = Qwen3_5ForConditionalGeneration(qwen_cfg)
    monkeypatch.setattr(
        fsdp_strategy_mod, "fsdp2_get_full_state_dict", lambda *a, **k: {k: v.detach().clone() for k, v in qwen.state_dict().items()}
    )

    out_qwen = tmp_path / "qwen_bf16"
    strategy_bf16.save_hf_model(qwen, str(out_qwen))
    qwen_disk_cfg = json.loads((out_qwen / "config.json").read_text())
    assert qwen_disk_cfg.get("dtype") == "bfloat16" or qwen_disk_cfg.get("torch_dtype") == "bfloat16"
    assert qwen_disk_cfg.get("dtype") != "float32"
    text_disk_cfg = qwen_disk_cfg.get("text_config", {})
    assert text_disk_cfg.get("dtype") != "float32"
    assert text_disk_cfg.get("torch_dtype") != "float32"
    assert text_disk_cfg.get("dtype") == "bfloat16" or text_disk_cfg.get("torch_dtype") == "bfloat16"

    # 3. bf16=False preserves float32 config.json.
    strategy_fp32 = FSDPStrategy(
        fsdp_config=FSDPConfig(),
        model_config=ModelConfig(path="fake/llama"),
        bf16=False,
    )
    monkeypatch.setattr(strategy_fp32, "is_rank_0", lambda: True)
    monkeypatch.setattr(
        fsdp_strategy_mod, "fsdp2_get_full_state_dict", lambda *a, **k: {k: v.detach().clone() for k, v in llama.state_dict().items()}
    )
    out_llama_fp32 = tmp_path / "llama_fp32"
    strategy_fp32.save_hf_model(llama, str(out_llama_fp32))
    fp32_disk_cfg = json.loads((out_llama_fp32 / "config.json").read_text())
    assert fp32_disk_cfg.get("dtype") == "float32" or fp32_disk_cfg.get("torch_dtype") == "float32"


def test_fsdp_workers_pass_bf16_to_fsdp_strategy():
    from skyrl.backends.skyrl_train.workers.fsdp.fsdp_worker import (
        FSDPCriticWorkerBase,
        FSDPPolicyWorkerBase,
        FSDPRefWorkerBase,
    )

    for cls in (FSDPPolicyWorkerBase, FSDPCriticWorkerBase, FSDPRefWorkerBase):
        src = inspect.getsource(cls.init_model)
        assert "bf16=self.cfg.bf16" in src, cls.__name__
