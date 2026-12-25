"""Tests for build_vllm_cli_args on GPU-less hosts."""

from argparse import Namespace
from types import SimpleNamespace

import pytest

from skyrl.backends.skyrl_train.inference_servers.utils import (
    _apply_serialized_fp8_weight_sync_defaults,
    build_frozen_vllm_cli_args,
    build_vllm_cli_args,
    get_pd_cli_args,
    get_pd_p2p_connector_name,
    resolve_policy_model_name,
)
from skyrl.train.config import SkyRLTrainConfig


def test_serialized_fp8_weight_sync_defaults_configure_vllm_checkpoint_fp8(monkeypatch):
    import skyrl.backends.skyrl_train.inference_servers.utils as inference_utils

    monkeypatch.setattr(inference_utils, "_serialized_fp8_engine_exclude_list", lambda *_args: [])
    cfg = SkyRLTrainConfig()
    ie_cfg = cfg.generator.inference_engine
    ie_cfg.fp8_weight_sync_mode = "blockwise"
    engine_kwargs = {"hf_overrides": {"rope_theta": 10000.0}}

    _apply_serialized_fp8_weight_sync_defaults(ie_cfg, engine_kwargs, model_path="qwen35-test")

    assert engine_kwargs["quantization"] == "fp8"
    assert engine_kwargs["load_format"] == "dummy"
    assert engine_kwargs["hf_overrides"]["rope_theta"] == 10000.0
    assert engine_kwargs["hf_overrides"]["quantization_config"] == {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
    }


@pytest.mark.parametrize(
    "engine_kwargs",
    [
        {"quantization": "awq"},
        {"load_format": "safetensors"},
    ],
)
def test_serialized_fp8_weight_sync_rejects_conflicting_vllm_settings(engine_kwargs, monkeypatch):
    import skyrl.backends.skyrl_train.inference_servers.utils as inference_utils

    monkeypatch.setattr(inference_utils, "_serialized_fp8_engine_exclude_list", lambda *_args: [])
    cfg = SkyRLTrainConfig()
    cfg.generator.inference_engine.fp8_weight_sync_mode = "blockwise"

    with pytest.raises(ValueError, match="FP8 weight sync"):
        _apply_serialized_fp8_weight_sync_defaults(
            cfg.generator.inference_engine,
            engine_kwargs,
            model_path="qwen35-test",
        )


def test_serialized_fp8_weight_sync_rejects_non_mapping_overrides():
    cfg = SkyRLTrainConfig()
    cfg.generator.inference_engine.fp8_weight_sync_mode = "blockwise"

    with pytest.raises(ValueError, match="must be a dict"):
        _apply_serialized_fp8_weight_sync_defaults(
            cfg.generator.inference_engine,
            {"hf_overrides": []},
            model_path="qwen35-test",
        )


@pytest.mark.parametrize("user_quantization_config", [{"weight_block_size": [64, 128]}, {"store_dtype": "mxfp4"}, []])
def test_serialized_fp8_rejects_a_user_quantization_config(user_quantization_config):
    """FP8 weight sync owns the engine's quantization config: it must describe exactly what the trainer sends."""
    cfg = SkyRLTrainConfig()
    cfg.generator.inference_engine.fp8_weight_sync_mode = "blockwise"
    engine_kwargs = {"hf_overrides": {"quantization_config": user_quantization_config}}

    with pytest.raises(ValueError, match="hf_overrides.quantization_config cannot be set"):
        _apply_serialized_fp8_weight_sync_defaults(
            cfg.generator.inference_engine, engine_kwargs, model_path="qwen35-test"
        )


def test_serialized_fp8_requires_model_path():
    cfg = SkyRLTrainConfig()
    cfg.generator.inference_engine.fp8_weight_sync_mode = "blockwise"

    with pytest.raises(ValueError, match="model path is required"):
        _apply_serialized_fp8_weight_sync_defaults(cfg.generator.inference_engine, {})


def test_serialized_fp8_fails_when_model_config_cannot_be_inspected(monkeypatch):
    import transformers

    cfg = SkyRLTrainConfig()
    cfg.generator.inference_engine.fp8_weight_sync_mode = "blockwise"

    def fail_config_load(*_args, **_kwargs):
        raise OSError("missing config")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", fail_config_load)
    with pytest.raises(RuntimeError, match="Could not inspect the model config"):
        _apply_serialized_fp8_weight_sync_defaults(
            cfg.generator.inference_engine,
            {},
            model_path="missing-model",
        )


def test_serialized_fp8_rejects_unsupported_model_layout(monkeypatch):
    import transformers

    cfg = SkyRLTrainConfig()
    cfg.generator.inference_engine.fp8_weight_sync_mode = "blockwise"
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *_args, **_kwargs: SimpleNamespace(model_type="llama"),
    )

    with pytest.raises(ValueError, match="no registered model spec"):
        _apply_serialized_fp8_weight_sync_defaults(
            cfg.generator.inference_engine,
            {},
            model_path="unsupported-model",
        )


@pytest.mark.vllm
def test_build_vllm_cli_args_succeeds_on_gpu_less_host(monkeypatch):
    import vllm.platforms
    from vllm.platforms.interface import UnspecifiedPlatform

    # Simulate the GPU-less Ray head-node case: vLLM resolves current_platform
    # to UnspecifiedPlatform (device_type == ""), so AsyncEngineArgs.add_cli_args
    # walks VllmConfig defaults, instantiates DeviceConfig() and its
    # __post_init__ raises "Failed to infer device type" during arg parsing.
    # With the fix in build_vllm_cli_args, current_platform.device_type is
    # pinned to "cuda" before add_cli_args runs.
    monkeypatch.setattr(vllm.platforms, "_current_platform", UnspecifiedPlatform())

    cfg = SkyRLTrainConfig()
    cfg.generator.inference_engine.served_model_name = "served-alias"
    cfg.generator.inference_engine.engine_init_kwargs = {
        "hf_overrides": {"rope_parameters": {"rope_type": "linear", "factor": 2.0, "rope_theta": 10000.0}}
    }
    args = build_vllm_cli_args(cfg)

    assert args is not None
    assert args.model == cfg.trainer.policy.model.path
    assert args.served_model_name == ["served-alias"]
    assert args.tensor_parallel_size == cfg.generator.inference_engine.tensor_parallel_size
    assert args.hf_overrides["rope_parameters"] == {"rope_type": "linear", "factor": 2.0, "rope_theta": 10000.0}
    assert vllm.platforms.current_platform.device_type == "cuda"

    # NOTE: the MTP speculative_config wiring test lives in
    # tests/backends/skyrl_train/mtp/test_build_vllm_cli_args_mtp.py


@pytest.mark.vllm
@pytest.mark.parametrize(
    "overrides, message",
    [
        (
            ["generator.inference_engine.engine_init_kwargs.logprobs_mode=raw_logprobs"],
            "generator.inference_engine.engine_init_kwargs.logprobs_mode must be 'processed_logprobs'",
        ),
        (
            ["generator.inference_engine.weight_sync_backend=sharded_rdt", "trainer.placement.colocate_all=true"],
            "weight_sync_backend='sharded_rdt' requires non-colocated",
        ),
        (
            [
                "trainer.strategy=megatron",
                "generator.inference_engine.fp8_weight_sync_mode=blockwise",
                "generator.inference_engine.engine_init_kwargs.quantization=awq",
            ],
            "quantization must be 'fp8' when FP8 weight sync is enabled",
        ),
    ],
)
def test_build_vllm_cli_args_rejects_invalid_settings(overrides, message, monkeypatch):
    import skyrl.backends.skyrl_train.inference_servers.utils as inference_utils

    monkeypatch.setattr(inference_utils, "_serialized_fp8_engine_exclude_list", lambda *_args: [])

    with pytest.raises(ValueError, match=message):
        build_vllm_cli_args(SkyRLTrainConfig.from_cli_overrides(overrides))


@pytest.mark.vllm
def test_default_logprobs_mode_is_processed_logprobs():
    args = build_vllm_cli_args(SkyRLTrainConfig())

    assert args.logprobs_mode == "processed_logprobs"


@pytest.mark.vllm
def test_sample_support_uses_processed_top_k_logprobs():
    cfg = SkyRLTrainConfig.from_cli_overrides(
        [
            "generator.inference_engine.enable_return_sample_support_set=true",
            "generator.sampling_params.top_k=8",
        ]
    )

    args = build_vllm_cli_args(cfg)

    assert args.max_logprobs == 8
    assert args.logprobs_mode == "processed_logprobs"


@pytest.mark.vllm
def test_build_frozen_vllm_cli_args_serves_a_model_that_is_only_read():
    cfg = SkyRLTrainConfig()
    cfg.generator.sampling_params.top_k = 8
    ie_cfg = cfg.generator.inference_engine
    ie_cfg.served_model_name = "teacher"
    ie_cfg.tensor_parallel_size = 4
    ie_cfg.enable_return_routed_experts = True  # policy-only settings the frozen role must not apply
    ie_cfg.enable_return_sample_support_set = True
    ie_cfg.engine_init_kwargs = {"max_model_len": 4096, "enforce_eager": True}

    args = build_frozen_vllm_cli_args("Qwen/Qwen3-32B", ie_cfg, seed=7)
    policy_args = build_vllm_cli_args(cfg)

    assert args.model == "Qwen/Qwen3-32B"
    assert args.served_model_name == ["teacher"]
    assert args.tensor_parallel_size == 4
    assert args.seed == 7
    assert args.enable_sleep_mode is False
    assert args.enable_lora is False
    assert args.weight_transfer_config is None
    assert args.enable_return_routed_experts is False
    assert args.logprobs_mode == "processed_logprobs"  # every SkyRL-launched engine, frozen ones included
    assert args.max_logprobs != 8  # sample-support capture is the policy's
    assert args.max_model_len == 4096
    assert args.enforce_eager is True  # engine_init_kwargs applies last, over the config field
    # the role-independent fields are the same ones the policy gets
    for name in ("worker_extension_cls", "generation_config", "gpu_memory_utilization", "max_num_seqs", "dtype"):
        assert getattr(args, name) == getattr(policy_args, name)
    assert policy_args.weight_transfer_config is not None
    assert policy_args.max_logprobs == 8


def test_build_frozen_vllm_cli_args_rejects_other_logprobs_modes(monkeypatch):
    import skyrl.backends.skyrl_train.inference_servers.utils as inference_utils

    monkeypatch.setattr(inference_utils, "_base_vllm_cli_args", lambda *_: Namespace())
    ie_cfg = SkyRLTrainConfig().generator.inference_engine
    ie_cfg.engine_init_kwargs = {"logprobs_mode": "raw_logits"}

    with pytest.raises(ValueError, match="logprobs_mode must be 'processed_logprobs'"):
        build_frozen_vllm_cli_args("Qwen/Qwen3-32B", ie_cfg, seed=7)


def _megatron_lora_cfg(*overrides):
    return SkyRLTrainConfig.from_cli_overrides(
        [
            "trainer.strategy=megatron",
            "trainer.policy.model.lora.rank=64",
            "trainer.policy.megatron_config.lora_config.merge_lora=false",
            *overrides,
        ]
    )


_SCALE = "generator.inference_engine.scale_moe_lora_rank=true"
_NORMALIZE = "trainer.policy.megatron_config.lora_config.normalize_moe_lora=true"


@pytest.mark.vllm
@pytest.mark.parametrize(
    "overrides,topk,expected",
    [
        # 64 // top-8.
        ([_SCALE, _NORMALIZE], 8, 8),
        # Rounded up to the expert tensor parallel size, which defaults to the TP size.
        ([_SCALE, _NORMALIZE, "trainer.policy.megatron_config.tensor_model_parallel_size=16"], 8, 16),
        ([_SCALE, _NORMALIZE, "trainer.policy.megatron_config.expert_tensor_parallel_size=64"], 8, None),
        # No top-k in the HF config: the experts keep max_lora_rank.
        ([_SCALE, _NORMALIZE], None, None),
        # Off by default.
        ([_NORMALIZE], 8, None),
    ],
)
def test_scale_moe_lora_rank_is_passed_through_additional_config(monkeypatch, overrides, topk, expected):
    import skyrl.backends.skyrl_train.inference_servers.utils as inference_utils

    monkeypatch.setattr(inference_utils, "_moe_router_topk", lambda _model_path: topk)
    args = build_vllm_cli_args(_megatron_lora_cfg(*overrides))

    assert args.enable_lora and args.max_lora_rank == 64
    assert (args.additional_config or {}).get("max_expert_lora_rank") == expected


@pytest.mark.vllm
def test_scale_moe_lora_rank_merges_with_engine_additional_config(monkeypatch):
    import skyrl.backends.skyrl_train.inference_servers.utils as inference_utils

    monkeypatch.setattr(inference_utils, "_moe_router_topk", lambda _model_path: 8)
    cfg = _megatron_lora_cfg(_SCALE, _NORMALIZE)
    cfg.generator.inference_engine.engine_init_kwargs = {"additional_config": {"other": 1}}
    args = build_vllm_cli_args(cfg)

    assert args.additional_config == {"other": 1, "max_expert_lora_rank": 8}


@pytest.mark.parametrize(
    "hf_config,expected",
    [
        ({"num_experts_per_tok": 8}, 8),
        ({"text_config": {"num_experts_per_tok": 4}}, 4),
        ({"moe_topk": [6]}, 6),
        ({"hidden_size": 16}, None),
    ],
)
def test_moe_router_topk_reads_hf_config(monkeypatch, hf_config, expected):
    import transformers

    import skyrl.backends.skyrl_train.inference_servers.utils as inference_utils

    def from_pretrained(*_args, **_kwargs):
        text_config = hf_config.get("text_config")
        fields = {k: v for k, v in hf_config.items() if k != "text_config"}
        return SimpleNamespace(**fields, text_config=SimpleNamespace(**text_config) if text_config else None)

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", from_pretrained)
    assert inference_utils._moe_router_topk("model") == expected


def test_resolve_policy_model_name_uses_served_model_name():
    cfg = SkyRLTrainConfig()
    cfg.trainer.policy.model.path = "base-model"
    cfg.generator.inference_engine.served_model_name = "served-alias"

    assert resolve_policy_model_name(cfg) == "served-alias"


def test_serialized_fp8_threads_the_wire_format_into_the_ignore_list(monkeypatch):
    """The engine ignore list is wire-specific, so the resolved wire must reach the spec.

    MXFP8 excludes more modules than blockwise (its kernels need a 32-aligned reduction dim
    and out_features >= 128), and the engine builds quantized modules for everything absent
    from this list, so a blockwise list under an MXFP8 wire builds modules the sync never
    feeds.
    """
    import skyrl.backends.skyrl_train.inference_servers.utils as inference_utils

    seen = []
    monkeypatch.setattr(
        inference_utils,
        "_serialized_fp8_engine_exclude_list",
        lambda _model_path, wire_format, _exclude_modules: seen.append(wire_format) or [],
    )
    cfg = SkyRLTrainConfig()
    ie_cfg = cfg.generator.inference_engine
    ie_cfg.fp8_weight_sync_mode = "mxfp8"
    engine_kwargs = {}

    _apply_serialized_fp8_weight_sync_defaults(ie_cfg, engine_kwargs, model_path="qwen35-test")

    assert seen == ["mxfp8"]
    assert engine_kwargs["quantization"] == "compressed-tensors"


def test_serialized_fp8_exclusions_reach_the_engine_ignore_list(monkeypatch):
    import transformers

    hf_config = SimpleNamespace(
        model_type="qwen3_5_moe",
        text_config=SimpleNamespace(
            model_type="qwen3_5_moe_text",
            layer_types=["linear_attention", "full_attention"],
            shared_expert_intermediate_size=512,
        ),
    )
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *_args, **_kwargs: hf_config)
    cfg = SkyRLTrainConfig()
    ie_cfg = cfg.generator.inference_engine
    ie_cfg.fp8_weight_sync_mode = "blockwise"
    ie_cfg.fp8_weight_sync_exclude_modules = ["*.layers.1.self_attn.*", "*.layers.0.mlp.experts.*"]
    engine_kwargs = {}

    _apply_serialized_fp8_weight_sync_defaults(ie_cfg, engine_kwargs, model_path="qwen35-test")

    ignored = engine_kwargs["hf_overrides"]["quantization_config"]["ignored_layers"]
    assert set(ignored[-7:]) == {
        "model.language_model.layers.0.mlp.experts.0.gate_proj",
        "model.language_model.layers.0.mlp.experts.0.up_proj",
        "model.language_model.layers.0.mlp.experts.0.down_proj",
        "model.language_model.layers.1.self_attn.q_proj",
        "model.language_model.layers.1.self_attn.k_proj",
        "model.language_model.layers.1.self_attn.v_proj",
        "model.language_model.layers.1.self_attn.o_proj",
    }


class TestGetPDP2PConnectorName:
    """Tests for get_pd_p2p_connector_name."""

    def test_bare_nixl(self):
        assert get_pd_p2p_connector_name({"kv_connector": "NixlConnector"}) == "NixlConnector"

    def test_bare_mooncake(self):
        assert get_pd_p2p_connector_name({"kv_connector": "MooncakeConnector"}) == "MooncakeConnector"

    def test_multiconnector_resolves_single_p2p(self):
        kv_config = {
            "kv_connector": "MultiConnector",
            "kv_connector_extra_config": {
                "connectors": [
                    {"kv_connector": "MooncakeConnector"},
                    {"kv_connector": "MooncakeStoreConnector"},
                ]
            },
        }
        assert get_pd_p2p_connector_name(kv_config) == "MooncakeConnector"

    def test_multiconnector_zero_p2p_raises(self):
        kv_config = {
            "kv_connector": "MultiConnector",
            "kv_connector_extra_config": {"connectors": [{"kv_connector": "MooncakeStoreConnector"}]},
        }
        with pytest.raises(ValueError, match="exactly one P2P transfer connector"):
            get_pd_p2p_connector_name(kv_config)

    def test_multiconnector_two_p2p_raises(self):
        kv_config = {
            "kv_connector": "MultiConnector",
            "kv_connector_extra_config": {
                "connectors": [
                    {"kv_connector": "NixlConnector"},
                    {"kv_connector": "MooncakeConnector"},
                ]
            },
        }
        with pytest.raises(ValueError, match="exactly one P2P transfer connector"):
            get_pd_p2p_connector_name(kv_config)

    def test_unsupported_bare_connector_raises(self):
        with pytest.raises(ValueError, match="Unsupported kv_connector for PD"):
            get_pd_p2p_connector_name({"kv_connector": "SharedStorageConnector"})


class TestGetPDCLIArgs:
    """Tests for get_pd_cli_args role kwargs handling."""

    def test_role_init_kwargs_applied(self):
        args = Namespace()
        role_kwargs = {
            "all2all_backend": "deepep_low_latency",
            "kv_transfer_config": {"kv_connector": "MooncakeConnector"},
        }
        out = get_pd_cli_args(args, role="prefill", role_init_kwargs=role_kwargs)
        assert out.all2all_backend == "deepep_low_latency"
        # Base args namespace is not mutated (deep-copied inside).
        assert not hasattr(args, "all2all_backend")

    def test_kv_role_defaults_to_kv_both(self):
        args = Namespace(kv_transfer_config={"kv_connector": "NixlConnector"})
        out = get_pd_cli_args(args, role="prefill")
        assert out.kv_transfer_config["kv_role"] == "kv_both"

    def test_kv_role_preserved_when_set(self):
        args = Namespace()
        role_kwargs = {"kv_transfer_config": {"kv_connector": "MooncakeConnector", "kv_role": "kv_producer"}}
        out = get_pd_cli_args(args, role="prefill", role_init_kwargs=role_kwargs)
        assert out.kv_transfer_config["kv_role"] == "kv_producer"

        role_kwargs = {"kv_transfer_config": {"kv_connector": "MooncakeConnector", "kv_role": "kv_consumer"}}
        out = get_pd_cli_args(args, role="decode", role_init_kwargs=role_kwargs)
        assert out.kv_transfer_config["kv_role"] == "kv_consumer"

    @pytest.mark.parametrize("role_additional_config", [{"other": 1}, '{"other": 1}'])
    def test_role_additional_config_merges_with_base(self, role_additional_config):
        # The base args carry the derived MoE expert LoRA slot rank; a role's own
        # additional_config must not drop it.
        args = Namespace(
            additional_config={"max_expert_lora_rank": 8},
            kv_transfer_config={"kv_connector": "NixlConnector"},
        )
        out = get_pd_cli_args(args, role="decode", role_init_kwargs={"additional_config": role_additional_config})
        assert out.additional_config == {"max_expert_lora_rank": 8, "other": 1}
        assert args.additional_config == {"max_expert_lora_rank": 8}

    def test_missing_kv_transfer_config_raises(self):
        args = Namespace()
        with pytest.raises(ValueError, match="kv_transfer_config must be set when enable_pd=True"):
            get_pd_cli_args(args, role="decode")


class TestMMDeviceDoNormalizeDefault:
    """Tests for disabling vLLM mm_device_do_normalize by default across all SkyRL server CLI args."""

    @staticmethod
    def _install_fake_vllm(monkeypatch, *, include_mm_flag: bool):
        import argparse
        import sys
        import types

        class FakeParser(argparse.ArgumentParser):
            pass

        class FakeFrontendArgs:
            @staticmethod
            def add_cli_args(parser):
                return parser

        class FakeAsyncEngineArgs:
            @staticmethod
            def add_cli_args(parser):
                parser.add_argument("--logprobs-mode", default=None)
                if include_mm_flag:
                    parser.add_argument(
                        "--mm-device-do-normalize", action=argparse.BooleanOptionalAction, default=None
                    )
                return parser

        class FakeWeightTransferConfig:
            def __init__(self, backend):
                self.backend = backend

        vllm_mod = types.ModuleType("vllm")
        vllm_mod.AsyncEngineArgs = FakeAsyncEngineArgs
        vllm_config = types.ModuleType("vllm.config")
        vllm_config.WeightTransferConfig = FakeWeightTransferConfig
        vllm_ep = types.ModuleType("vllm.entrypoints")
        vllm_ep_common = types.ModuleType("vllm.entrypoints.common")
        vllm_ep_cli = types.ModuleType("vllm.entrypoints.common.cli_args")
        vllm_ep_cli.FrontendArgs = FakeFrontendArgs
        vllm_plat = types.ModuleType("vllm.platforms")
        vllm_plat.current_platform = SimpleNamespace(device_type="cuda")
        vllm_utils = types.ModuleType("vllm.utils")
        vllm_argparse = types.ModuleType("vllm.utils.argparse_utils")
        vllm_argparse.FlexibleArgumentParser = FakeParser

        for name, mod in {
            "vllm": vllm_mod,
            "vllm.config": vllm_config,
            "vllm.entrypoints": vllm_ep,
            "vllm.entrypoints.common": vllm_ep_common,
            "vllm.entrypoints.common.cli_args": vllm_ep_cli,
            "vllm.platforms": vllm_plat,
            "vllm.utils": vllm_utils,
            "vllm.utils.argparse_utils": vllm_argparse,
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)

    def test_base_and_policy_and_frozen_disable_mm_device_do_normalize_and_allow_override(self, monkeypatch):
        import skyrl.backends.skyrl_train.inference_servers.utils as inference_utils

        self._install_fake_vllm(monkeypatch, include_mm_flag=True)
        monkeypatch.setattr(inference_utils, "register_receive_engines", lambda: None)

        cfg = SkyRLTrainConfig()
        policy_args = build_vllm_cli_args(cfg)
        assert policy_args.mm_device_do_normalize is False

        frozen_args = build_frozen_vllm_cli_args("Qwen/Qwen3.5-4B", cfg.generator.inference_engine, seed=7)
        assert frozen_args.mm_device_do_normalize is False

        cfg_override = SkyRLTrainConfig()
        cfg_override.generator.inference_engine.engine_init_kwargs = {"mm_device_do_normalize": True}
        overridden_policy = build_vllm_cli_args(cfg_override)
        assert overridden_policy.mm_device_do_normalize is True

        overridden_frozen = build_frozen_vllm_cli_args(
            "Qwen/Qwen3.5-4B", cfg_override.generator.inference_engine, seed=7
        )
        assert overridden_frozen.mm_device_do_normalize is True

    def test_base_skips_mm_device_do_normalize_when_vllm_parser_lacks_flag(self, monkeypatch):
        import skyrl.backends.skyrl_train.inference_servers.utils as inference_utils

        self._install_fake_vllm(monkeypatch, include_mm_flag=False)
        monkeypatch.setattr(inference_utils, "register_receive_engines", lambda: None)

        args = build_vllm_cli_args(SkyRLTrainConfig())
        assert not hasattr(args, "mm_device_do_normalize")

    def test_render_server_cli_args_disables_mm_device_do_normalize_when_supported(self):
        import argparse

        from skyrl.backends.skyrl_train.inference_servers.render_server import _parse_render_cli_args

        for include_flag in (True, False):
            parser = argparse.ArgumentParser()
            parser.add_argument("--model")
            parser.add_argument("--host")
            parser.add_argument("--port")
            parser.add_argument("--trust-remote-code", action="store_true")
            if include_flag:
                parser.add_argument("--mm-device-do-normalize", action=argparse.BooleanOptionalAction, default=None)
            args = _parse_render_cli_args(parser, "Qwen/Qwen3.5-4B", 8801)
            if include_flag:
                assert args.mm_device_do_normalize is False
            else:
                assert not hasattr(args, "mm_device_do_normalize")

    @pytest.mark.vllm
    def test_real_vllm_disables_mm_device_do_normalize_by_default_and_allows_override(self):
        from vllm.entrypoints.common.cli_args import make_arg_parser
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        from skyrl.backends.skyrl_train.inference_servers.render_server import _parse_render_cli_args
        from skyrl.backends.skyrl_train.inference_servers.vllm_server_actor import _build_standalone_cli_args

        cfg = SkyRLTrainConfig()
        policy_args = build_vllm_cli_args(cfg)
        frozen_args = build_frozen_vllm_cli_args("Qwen/Qwen3.5-4B", cfg.generator.inference_engine, seed=7)
        standalone_args = _build_standalone_cli_args([])
        render_args = _parse_render_cli_args(make_arg_parser(FlexibleArgumentParser()), "Qwen/Qwen3.5-4B", 8801)

        assert hasattr(policy_args, "mm_device_do_normalize")
        assert policy_args.mm_device_do_normalize is False
        assert frozen_args.mm_device_do_normalize is False
        assert standalone_args.mm_device_do_normalize is False
        assert render_args.mm_device_do_normalize is False

        cfg_override = SkyRLTrainConfig()
        cfg_override.generator.inference_engine.engine_init_kwargs = {"mm_device_do_normalize": True}
        assert build_vllm_cli_args(cfg_override).mm_device_do_normalize is True
        assert _build_standalone_cli_args(["--mm-device-do-normalize"]).mm_device_do_normalize is True
        assert _build_standalone_cli_args(["--no-mm-device-do-normalize"]).mm_device_do_normalize is False


def test_config_init_does_not_import_worker_wrap_or_vllm():
    """SkyRLTrainConfig() / build_skyrl_config_for_sft() must not import vllm or touch CUDA."""
    import os
    import subprocess
    import sys

    probe = """
import importlib.abc
import sys
import torch

vllm_attempts = []
class VllmSpy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "vllm" or fullname.startswith("vllm."):
            vllm_attempts.append(fullname)
        return None

sys.meta_path.insert(0, VllmSpy())

dc_calls = 0
def spy_dc():
    global dc_calls
    dc_calls += 1
    return 0

torch.cuda.device_count = spy_dc

from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.config.sft_config import SFTConfig, build_skyrl_config_for_sft
import skyrl.backends.skyrl_train.inference_servers.utils as inference_utils

SkyRLTrainConfig()
sft_cfg = SFTConfig()
sft_cfg.model.path = "dummy/model"
build_skyrl_config_for_sft(sft_cfg)

assert isinstance(inference_utils.VLLM_NEW_INFERENCE_WORKER_EXTENSION_CLS, str)
assert "skyrl.backends.skyrl_train.inference_servers.new_inference_worker_wrap" not in sys.modules, (
    "importing inference_servers.utils eagerly loaded new_inference_worker_wrap"
)
assert not vllm_attempts, f"unexpected vllm import attempts: {vllm_attempts}"
assert dc_calls == 0, f"unexpected torch.cuda.device_count() calls: {dc_calls}"
"""
    env = os.environ.copy()
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_worker_extension_cls_matches_worker_wrap():
    """Keep the dotted path in utils.py aligned with new_inference_worker_wrap.NewInferenceWorkerWrap."""
    import ast
    from pathlib import Path

    import skyrl.backends.skyrl_train.inference_servers.utils as inference_utils

    module_name, _, class_name = inference_utils.VLLM_NEW_INFERENCE_WORKER_EXTENSION_CLS.rpartition(".")
    wrap_path = Path(inference_utils.__file__).with_name("new_inference_worker_wrap.py")
    tree = ast.parse(wrap_path.read_text(encoding="utf-8"), filename=str(wrap_path))
    top_level_classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
    assert module_name == "skyrl.backends.skyrl_train.inference_servers.new_inference_worker_wrap"
    assert class_name in top_level_classes
    assert any(
        isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "VLLM_NEW_INFERENCE_WORKER_EXTENSION_CLS" for t in node.targets)
        for node in tree.body
    )
