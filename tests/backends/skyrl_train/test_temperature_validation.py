"""Unit tests verifying positive finite temperature validation across config, workers, and model wrappers."""

from __future__ import annotations

import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from skyrl.backends.skyrl_train.distributed.fsdp_utils import Fp32HeadLogProbs
from skyrl.backends.skyrl_train.utils.sample_support_replay import (
    score_aligned_sample_support,
)
from skyrl.backends.skyrl_train.workers.worker import Worker
from skyrl.train.config.config import (
    AlgorithmConfig,
    GeneratorConfig,
    SamplingParams,
    SkyRLTrainConfig,
    validate_positive_temperature,
)
from tests.backends.skyrl_train.sample_support_helpers import ragged_support

BAD_TEMPERATURES = [
    pytest.param(0, id="int-zero"),
    pytest.param(0.0, id="float-zero"),
    pytest.param(-0.0, id="neg-zero"),
    pytest.param(-1.0, id="negative"),
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="pos-inf"),
    pytest.param(float("-inf"), id="neg-inf"),
    pytest.param(True, id="bool-true"),
    pytest.param(False, id="bool-false"),
    pytest.param(np.bool_(True), id="np-bool-true"),
    pytest.param(np.float32("nan"), id="np-nan"),
    pytest.param(10**400, id="int-overflow"),
    pytest.param("1.0", id="str"),
    pytest.param(torch.tensor(1.0), id="tensor"),
]


@pytest.fixture(scope="session", autouse=True)
def ray_init():
    # These tests exercise config, worker init, and wrapper validation directly without Ray actors.
    yield


def _import_with_stubs(module_name: str, stubs: dict[str, ModuleType]):
    if module_name in sys.modules:
        return sys.modules[module_name]
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        return importlib.import_module(module_name)
    finally:
        for key, prev in saved.items():
            if prev is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev


def _import_hf_model_wrapper():
    if importlib.util.find_spec("flash_attn") is not None:
        from skyrl.backends.skyrl_train.workers.model_wrapper import HFModelWrapper

        return HFModelWrapper

    fake_flash_attn = ModuleType("flash_attn")
    fake_bert_padding = ModuleType("flash_attn.bert_padding")
    fake_bert_padding.pad_input = lambda *args, **kwargs: None
    fake_bert_padding.unpad_input = lambda *args, **kwargs: None
    mod = _import_with_stubs(
        "skyrl.backends.skyrl_train.workers.model_wrapper",
        {"flash_attn": fake_flash_attn, "flash_attn.bert_padding": fake_bert_padding},
    )
    return mod.HFModelWrapper


def _import_megatron_modules():
    if importlib.util.find_spec("megatron") is not None and importlib.util.find_spec("flash_attn") is not None:
        from skyrl.backends.skyrl_train.distributed.megatron import model_utils
        from skyrl.backends.skyrl_train.workers.megatron import megatron_model_wrapper

        return megatron_model_wrapper, model_utils

    stubs: dict[str, ModuleType] = {}
    if importlib.util.find_spec("flash_attn") is None:
        fake_flash_attn = ModuleType("flash_attn")
        fake_bert_padding = ModuleType("flash_attn.bert_padding")
        fake_bert_padding.pad_input = lambda *args, **kwargs: None
        fake_bert_padding.unpad_input = lambda *args, **kwargs: None
        stubs.update({"flash_attn": fake_flash_attn, "flash_attn.bert_padding": fake_bert_padding})

    if importlib.util.find_spec("megatron") is None:
        megatron_pkg = ModuleType("megatron")
        megatron_core = ModuleType("megatron.core")
        megatron_mpu = ModuleType("megatron.core.parallel_state")
        megatron_dist = ModuleType("megatron.core.distributed")
        megatron_dist.DistributedDataParallel = type("DistributedDataParallel", (), {})
        megatron_opt = ModuleType("megatron.core.optimizer")
        megatron_opt.ChainedOptimizer = type("ChainedOptimizer", (), {})
        megatron_packed = ModuleType("megatron.core.packed_seq_params")
        megatron_packed.PackedSeqParams = type("PackedSeqParams", (), {})
        megatron_pp = ModuleType("megatron.core.pipeline_parallel")
        megatron_pp.get_forward_backward_func = lambda: None
        megatron_transformer = ModuleType("megatron.core.transformer")
        megatron_transformer_module = ModuleType("megatron.core.transformer.module")
        megatron_transformer_module.Float16Module = type("Float16Module", (), {})
        megatron_moe = ModuleType("megatron.core.transformer.moe")
        megatron_moe_utils = ModuleType("megatron.core.transformer.moe.moe_utils")
        megatron_moe_utils.clear_aux_losses_tracker = lambda *a, **kw: None
        megatron_moe_utils.get_moe_layer_wise_logging_tracker = lambda *a, **kw: {}
        megatron_moe_utils.reduce_aux_losses_tracker_across_ranks = lambda *a, **kw: None
        megatron_utils = ModuleType("megatron.core.utils")
        megatron_utils.get_attr_wrapped_model = lambda m, attr, **kw: getattr(m, attr)
        megatron_utils.unwrap_model = lambda m: m
        megatron_bridge = ModuleType("megatron.bridge")
        megatron_bridge_peft = ModuleType("megatron.bridge.peft")
        megatron_bridge_peft_utils = ModuleType("megatron.bridge.peft.utils")
        megatron_bridge_peft_utils.enable_expert_parallel_grad_sync_in_finalize = lambda *a, **kw: None
        megatron_bridge_peft_utils.finalize_model_grads_with_expert_adapter_sync = lambda *a, **kw: None
        stubs.update(
            {
                "megatron": megatron_pkg,
                "megatron.core": megatron_core,
                "megatron.core.parallel_state": megatron_mpu,
                "megatron.core.distributed": megatron_dist,
                "megatron.core.optimizer": megatron_opt,
                "megatron.core.packed_seq_params": megatron_packed,
                "megatron.core.pipeline_parallel": megatron_pp,
                "megatron.core.transformer": megatron_transformer,
                "megatron.core.transformer.module": megatron_transformer_module,
                "megatron.core.transformer.moe": megatron_moe,
                "megatron.core.transformer.moe.moe_utils": megatron_moe_utils,
                "megatron.core.utils": megatron_utils,
                "megatron.bridge": megatron_bridge,
                "megatron.bridge.peft": megatron_bridge_peft,
                "megatron.bridge.peft.utils": megatron_bridge_peft_utils,
            }
        )

    mmw = _import_with_stubs("skyrl.backends.skyrl_train.workers.megatron.megatron_model_wrapper", stubs)
    mu = _import_with_stubs("skyrl.backends.skyrl_train.distributed.megatron.model_utils", stubs)
    return mmw, mu


class _SpyLogitModel(nn.Module):
    def __init__(self, vocab_size: int = 8) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.calls = 0

    def forward(self, input_ids, attention_mask=None, position_ids=None, **kwargs):
        self.calls += 1
        batch, seqlen = input_ids.shape
        return {"logits": torch.randn(batch, seqlen, self.vocab_size, dtype=torch.float32)}


@pytest.mark.parametrize("bad_temp", BAD_TEMPERATURES)
def test_config_rejects_non_positive_or_non_finite_temperature(bad_temp):
    with pytest.raises(ValueError, match="temperature > 0"):
        SkyRLTrainConfig(generator=GeneratorConfig(sampling_params=SamplingParams(temperature=bad_temp)))

    with pytest.raises(ValueError, match="temperature > 0"):
        AlgorithmConfig(temperature=bad_temp)


def test_config_accepts_positive_temperature():
    cfg = SkyRLTrainConfig(generator=GeneratorConfig(sampling_params=SamplingParams(temperature=1)))
    assert cfg.trainer.algorithm.temperature == 1.0
    assert isinstance(cfg.trainer.algorithm.temperature, float)


def test_config_allows_greedy_eval_and_names_generator_fallback():
    cfg = SkyRLTrainConfig(
        generator=GeneratorConfig(
            sampling_params=SamplingParams(temperature=0.7),
            eval_sampling_params=SamplingParams(temperature=0.0),
        )
    )
    assert cfg.generator.eval_sampling_params.temperature == 0.0
    assert cfg.trainer.algorithm.temperature == 0.7

    with pytest.raises(ValueError, match="generator.sampling_params.temperature"):
        SkyRLTrainConfig(generator=GeneratorConfig(sampling_params=SamplingParams(temperature=0.0)))


@pytest.mark.parametrize("good_temp", [0.7, 1, np.float32(0.5)])
def test_valid_temperatures_pass_through_helper_and_wrappers(good_temp):
    value = validate_positive_temperature(good_temp)
    assert isinstance(value, float)
    assert value == pytest.approx(float(good_temp))

    hidden = torch.randn(2, 4)
    weight = torch.randn(8, 4)
    ids = torch.zeros(2, 1, dtype=torch.long)
    lp, ent = Fp32HeadLogProbs.apply(hidden, weight, None, ids, good_temp, 2, True)
    assert torch.isfinite(lp).all() and torch.isfinite(ent).all()

    HFModelWrapper = _import_hf_model_wrapper()
    wrapper = HFModelWrapper.__new__(HFModelWrapper)
    nn.Module.__init__(wrapper)
    wrapper.is_vlm = False
    wrapper.remove_microbatch_padding = False
    wrapper.sequence_parallel_size = 1
    wrapper.fp32_lm_head = False
    wrapper.logprobs_chunk_size = 16
    wrapper.model = _SpyLogitModel()
    sequences = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    attention_mask = torch.ones_like(sequences)
    logprobs = HFModelWrapper.forward(
        wrapper, sequences, num_actions=2, attention_mask=attention_mask, temperature=good_temp
    )
    assert wrapper.model.calls == 1
    assert torch.isfinite(logprobs).all()


@pytest.mark.parametrize("bad_temp", [pytest.param(None, id="none"), *BAD_TEMPERATURES])
def test_worker_init_rejects_invalid_temperature(bad_temp):
    worker = Worker.__new__(Worker)
    cfg = SimpleNamespace(algorithm=SimpleNamespace(temperature=bad_temp))
    with patch("skyrl.backends.skyrl_train.workers.worker.DistributedTorchRayActor.__init__", return_value=None):
        with pytest.raises(ValueError, match="temperature"):
            Worker.__init__(worker, cfg)


@pytest.mark.parametrize("bad_temp", BAD_TEMPERATURES)
def test_hf_model_wrapper_rejects_invalid_temperature(bad_temp):
    HFModelWrapper = _import_hf_model_wrapper()
    wrapper = HFModelWrapper.__new__(HFModelWrapper)
    nn.Module.__init__(wrapper)
    wrapper.is_vlm = False
    wrapper.remove_microbatch_padding = False
    wrapper.sequence_parallel_size = 1
    wrapper.fp32_lm_head = False
    wrapper.logprobs_chunk_size = 16
    wrapper.model = _SpyLogitModel()

    sequences = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    attention_mask = torch.ones_like(sequences)

    with pytest.raises(ValueError, match="temperature > 0"):
        HFModelWrapper.forward(wrapper, sequences, num_actions=2, attention_mask=attention_mask, temperature=bad_temp)

    assert wrapper.model.calls == 0


@pytest.mark.parametrize("bad_temp", BAD_TEMPERATURES)
def test_megatron_model_wrapper_rejects_invalid_temperature(bad_temp, monkeypatch):
    mmw, _ = _import_megatron_modules()
    wrapper = mmw.MegatronModelWrapper.__new__(mmw.MegatronModelWrapper)
    wrapper.is_vlm = False

    def _forbid_fb():
        raise AssertionError("get_forward_backward_func must not run for invalid temperature")

    monkeypatch.setattr(mmw, "get_forward_backward_func", _forbid_fb)

    with pytest.raises(ValueError, match="temperature > 0"):
        mmw.MegatronModelWrapper.forward(wrapper, micro_batches=[], seq_len=4, micro_batch_size=1, temperature=bad_temp)

    with pytest.raises(ValueError, match="temperature > 0"):
        mmw.MegatronModelWrapper.forward_backward_mini_batch(
            wrapper, micro_batches=[], seq_len=4, micro_batch_size=1, temperature=bad_temp
        )


@pytest.mark.parametrize("bad_temp", BAD_TEMPERATURES)
def test_fp32_head_and_sample_support_and_megatron_utils_reject_invalid_temperature(bad_temp):
    hidden = torch.randn(2, 4)
    weight = torch.randn(8, 4)
    ids = torch.zeros(2, 1, dtype=torch.long)
    with pytest.raises(ValueError, match="temperature > 0"):
        Fp32HeadLogProbs.apply(hidden, weight, None, ids, bad_temp, 2, True)

    support = ragged_support([[[0, 1]]])
    with pytest.raises(ValueError, match="temperature > 0"):
        score_aligned_sample_support(
            torch.randn(1, 2, 4),
            torch.zeros(1, 2, dtype=torch.long),
            torch.full((1, 2), -1, dtype=torch.long),
            torch.zeros(1, 2, dtype=torch.bool),
            support,
            vocab_start_index=0,
            vocab_end_index=8,
            tp_group=None,
            lm_head_weight=weight,
            temperature=bad_temp,
        )

    _, mu = _import_megatron_modules()
    with pytest.raises(ValueError, match="temperature > 0"):
        mu.from_parallel_hidden_to_logprobs(
            torch.randn(1, 2, 4), weight, torch.zeros(1, 2, dtype=torch.long), 0, 8, None, temperature=bad_temp
        )
    with pytest.raises(ValueError, match="temperature > 0"):
        mu.from_parallel_hidden_to_logprobs_packed_sequences(
            torch.randn(1, 2, 4),
            weight,
            torch.zeros(1, 2, dtype=torch.long),
            torch.tensor([0, 2]),
            2,
            0,
            8,
            None,
            temperature=bad_temp,
        )
