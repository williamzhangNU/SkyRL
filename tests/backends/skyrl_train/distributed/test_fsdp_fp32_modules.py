"""CPU unit tests for FSDP2 `fp32_modules` mixed-precision whitelist, autocast isolation, and weight sync."""

from __future__ import annotations

import dataclasses
import socket
import sys
import types
from contextlib import contextmanager

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.distributed.fsdp import MixedPrecisionPolicy

from skyrl.backends.skyrl_train.distributed import fsdp_utils
from skyrl.train.config import FSDPConfig, PolicyConfig


class _VisionBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(8, 24)
        self.proj = nn.Linear(8, 8)
        self.last_sdpa_dtype: torch.dtype | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)).squeeze(1)
        self.last_sdpa_dtype = attn.dtype
        return self.proj(attn)


class _VisualTower(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = nn.Conv3d(3, 8, kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.blocks = nn.ModuleList([_VisionBlock()])
        self.merger = nn.Linear(8, 8)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        h = self.patch_embed(pixel_values).flatten(2).transpose(1, 2)
        for blk in self.blocks:
            h = blk(h)
        return self.merger(h)


class _GatedDeltaNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Non-BF16-exact FP32 values so any accidental BF16 round-trip produces a measurable delta.
        self.A_log = nn.Parameter(
            torch.tensor([1.123456, 2.345678, 3.111111, 0.777777, 1.54321, 2.65432, 0.13579, 1.98765], dtype=torch.float32)
        )
        self.in_proj = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        decay = torch.exp(self.A_log)
        return self.in_proj(x) * decay.to(x.dtype)


class _DecoderLayer(nn.Module):
    def __init__(self, has_gdn: bool) -> None:
        super().__init__()
        self.has_gdn = has_gdn
        if has_gdn:
            self.linear_attn = _GatedDeltaNet()
        else:
            self.self_attn = nn.Linear(8, 8)
        self.mlp = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.linear_attn(x) if self.has_gdn else self.self_attn(x)
        x = residual + h
        return x + self.mlp(x)


class _DummyPEAR27B(nn.Module):
    _no_split_modules = ["_VisionBlock", "_DecoderLayer"]

    def __init__(self) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(tie_word_embeddings=False)
        self.model = nn.Module()
        self.model.visual = _VisualTower()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(16, 8)
        self.model.language_model.layers = nn.ModuleList([_DecoderLayer(has_gdn=True), _DecoderLayer(has_gdn=False)])
        self.lm_head = nn.Linear(8, 16)

    def forward(self, input_ids: torch.Tensor, pixel_values: torch.Tensor) -> torch.Tensor:
        embeds = self.model.language_model.embed_tokens(input_ids)
        vis = self.model.visual(pixel_values).to(embeds.dtype)
        h = embeds + vis
        for layer in self.model.language_model.layers:
            h = layer(h)
        return self.lm_head(h)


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


def _install_vllm_weight_transfer_stub(monkeypatch) -> None:
    try:
        import vllm.distributed.weight_transfer.base  # noqa: F401

        return
    except ImportError:
        pass

    @dataclasses.dataclass(frozen=True)
    class _ParamMeta:
        name: str
        dtype: torch.dtype
        shape: tuple[int, ...]

    class _WeightSource:
        pass

    class _TrainerInitInfo:
        pass

    class _TrainerWeightTransferEngine:
        pass

    class _VLLMWeightSyncClient:
        pass

    def _materialize_full_tensor(t: torch.Tensor) -> torch.Tensor:
        return t.full_tensor() if hasattr(t, "full_tensor") else t

    for mod_name in ("vllm", "vllm.distributed", "vllm.distributed.weight_transfer"):
        m = types.ModuleType(mod_name)
        m.__path__ = []
        monkeypatch.setitem(sys.modules, mod_name, m)
    base_mod = types.ModuleType("vllm.distributed.weight_transfer.base")
    base_mod.ParamMeta = _ParamMeta
    base_mod.WeightSource = _WeightSource
    base_mod.TrainerInitInfo = _TrainerInitInfo
    base_mod.TrainerWeightTransferEngine = _TrainerWeightTransferEngine
    base_mod.VLLMWeightSyncClient = _VLLMWeightSyncClient
    base_mod.materialize_full_tensor = _materialize_full_tensor
    monkeypatch.setitem(sys.modules, "vllm.distributed.weight_transfer.base", base_mod)


def test_fsdp_config_fp32_modules_default_and_override():
    cfg = FSDPConfig()
    assert cfg.fp32_modules == []

    cfg2 = FSDPConfig.from_dict_config(OmegaConf.create({"fp32_modules": ["model.visual", "A_log"]}))
    assert list(cfg2.fp32_modules) == ["model.visual", "A_log"]


def test_apply_fsdp2_fp32_modules_applies_fp32_policy_to_visual_and_a_log_only(monkeypatch):
    vlm = _DummyPEAR27B()
    id_to_name = {id(mod): name for name, mod in vlm.named_modules()}
    calls: list[tuple[str, MixedPrecisionPolicy, set[nn.Parameter] | None]] = []

    def _fake_fully_shard(mod, **kwargs):
        calls.append((id_to_name[id(mod)], kwargs["mp_policy"], kwargs.get("ignored_params")))
        return mod

    monkeypatch.setattr(fsdp_utils, "fully_shard", _fake_fully_shard)

    bf16_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=True)
    fsdp_kwargs = {"mesh": None, "mp_policy": bf16_policy, "offload_policy": None, "reshard_after_forward": True}
    cfg = FSDPConfig(fp32_modules=["model.visual", "A_log"])

    fsdp_utils.apply_fsdp2(vlm, fsdp_kwargs, cfg)

    by_name = {name: pol for name, pol, _ in calls}
    ignored_by_name = {name: ign for name, _, ign in calls}
    order = [name for name, _, _ in calls]

    # Matched module subtrees receive FP32 param/reduce policy and disable outer autocast.
    for fp32_mod_name in ("model.visual.blocks.0", "model.visual"):
        assert fp32_mod_name in by_name, f"missing fully_shard call for {fp32_mod_name}"
        pol = by_name[fp32_mod_name]
        assert pol.param_dtype == torch.float32
        assert pol.reduce_dtype == torch.float32
        assert pol.output_dtype is None
    assert getattr(vlm.model.visual.forward, "_skyrl_fp32_autocast_disabled", False) is True
    assert getattr(vlm.model.visual.blocks[0].forward, "_skyrl_fp32_autocast_disabled", False) is True

    # Direct FP32 parameter (A_log) is excluded via ignored_params rather than wrapping all of linear_attn in FP32.
    assert "model.language_model.layers.0.linear_attn" not in by_name
    a_log_param = vlm.model.language_model.layers[0].linear_attn.A_log
    assert ignored_by_name["model.language_model.layers.0"] == {a_log_param}
    assert ignored_by_name[""] == {a_log_param}
    assert getattr(vlm.model.language_model.layers[0].linear_attn.forward, "_skyrl_fp32_autocast_disabled", False) is False

    # Unmatched LLM layers, embeddings, and root retain global BF16 param_dtype.
    for bf16_name in (
        "model.language_model.layers.0",
        "model.language_model.layers.1",
        "model.language_model.embed_tokens",
        "",
    ):
        assert bf16_name in by_name, f"missing fully_shard call for {bf16_name!r}"
        assert by_name[bf16_name].param_dtype == torch.bfloat16

    # Nested FP32 children must be sharded before their parents (bottom-up FSDP2 order).
    assert order.index("model.visual.blocks.0") < order.index("model.visual")
    assert order[-1] == ""


def test_apply_fsdp2_empty_fp32_modules_keeps_global_policy(monkeypatch):
    vlm = _DummyPEAR27B()
    id_to_name = {id(mod): name for name, mod in vlm.named_modules()}
    calls: list[tuple[str, MixedPrecisionPolicy]] = []

    def _fake_fully_shard(mod, **kwargs):
        calls.append((id_to_name[id(mod)], kwargs["mp_policy"]))
        return mod

    monkeypatch.setattr(fsdp_utils, "fully_shard", _fake_fully_shard)

    bf16_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=True)
    fsdp_kwargs = {"mesh": None, "mp_policy": bf16_policy, "offload_policy": None, "reshard_after_forward": True}

    fsdp_utils.apply_fsdp2(vlm, fsdp_kwargs, FSDPConfig())

    names = [name for name, _ in calls]
    assert "model.visual" not in names
    assert "model.language_model.layers.0.linear_attn" not in names
    assert all(pol.param_dtype == torch.bfloat16 for _, pol in calls)


def test_apply_fsdp2_raises_on_unmatched_or_empty_fp32_pattern(monkeypatch):
    for bad_patterns in (
        ["model.vision_tower", "A_Log"],
        ["model.visual", "A_Log"],
        [""],
    ):
        vlm = _DummyPEAR27B()
        called = False

        def _fail_if_called(mod, **kwargs):
            nonlocal called
            called = True
            return mod

        monkeypatch.setattr(fsdp_utils, "fully_shard", _fail_if_called)
        bf16_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=True
        )
        fsdp_kwargs = {"mesh": None, "mp_policy": bf16_policy, "offload_policy": None, "reshard_after_forward": True}

        with pytest.raises(ValueError, match="fp32_modules"):
            fsdp_utils.apply_fsdp2(vlm, fsdp_kwargs, FSDPConfig(fp32_modules=bad_patterns))
        assert called is False, "fully_shard must not be invoked when fp32_modules validation fails"


def test_real_fully_shard_fp32_modules_survives_autocast_bf16_and_matches_fp32_ref():
    """Real single-process FSDP2 (`fully_shard`) under `torch.autocast('cpu', dtype=torch.bfloat16)`:
    - visual Conv3d, Linear (qkv, proj, merger), and SDPA outputs must stay strictly torch.float32
      and match a pure FP32 reference (on BF16-rounded pixel_values) with 0 error.
    - linear_attn.A_log must stay torch.float32 with 0 error vs checkpoint.
    - Full multimodal forward + backward (including linear_attn -> BF16 MLP) must succeed both WITH
      and WITHOUT outer autocast(bf16)."""
    torch.manual_seed(7)
    ref = _DummyPEAR27B()
    vlm = _DummyPEAR27B()
    vlm.load_state_dict(ref.state_dict())
    a_log_ckpt = ref.model.language_model.layers[0].linear_attn.A_log.detach().clone()

    with _single_rank_gloo():
        bf16_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=True
        )
        fsdp_kwargs = {"mp_policy": bf16_policy, "reshard_after_forward": True}
        fsdp_utils.apply_fsdp2(vlm, fsdp_kwargs, FSDPConfig(fp32_modules=["model.visual", "A_log"]))

        seen_dtypes: dict[str, torch.dtype] = {}
        captured: dict[str, torch.Tensor] = {}

        def _hook(label: str):
            def _fn(mod, inp, out):
                seen_dtypes[label] = out.dtype
                captured[label] = out.detach().clone()

            return _fn

        vlm.model.visual.patch_embed.register_forward_hook(_hook("visual.patch_embed"))
        vlm.model.visual.blocks[0].qkv.register_forward_hook(_hook("visual.blocks.0.qkv"))
        vlm.model.visual.blocks[0].proj.register_forward_hook(_hook("visual.blocks.0.proj"))
        vlm.model.visual.merger.register_forward_hook(_hook("visual.merger"))
        vlm.model.visual.register_forward_hook(_hook("visual"))
        vlm.model.language_model.layers[0].linear_attn.register_forward_hook(_hook("layer0.linear_attn"))
        vlm.model.language_model.layers[0].mlp.register_forward_hook(_hook("layer0.mlp"))

        def _capture_a_log(mod, inp):
            captured["A_log"] = mod.A_log.detach().clone()
            seen_dtypes["layer0.linear_attn.in_proj.weight"] = mod.in_proj.weight.dtype

        vlm.model.language_model.layers[0].linear_attn.register_forward_pre_hook(_capture_a_log)

        input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        pixel_values = torch.randn(1, 3, 2, 4, 4, dtype=torch.float32)

        # 1) Production path: outer torch.autocast(bf16) active.
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            logits = vlm(input_ids, pixel_values)
            logits.float().sum().backward()

        assert seen_dtypes["visual.patch_embed"] == torch.float32
        assert seen_dtypes["visual.blocks.0.qkv"] == torch.float32
        assert vlm.model.visual.blocks[0].last_sdpa_dtype == torch.float32
        assert seen_dtypes["visual.blocks.0.proj"] == torch.float32
        assert seen_dtypes["visual.merger"] == torch.float32
        assert seen_dtypes["visual"] == torch.float32
        assert seen_dtypes["layer0.linear_attn"] == torch.bfloat16
        assert seen_dtypes["layer0.linear_attn.in_proj.weight"] == torch.bfloat16
        assert seen_dtypes["layer0.mlp"] == torch.bfloat16
        assert captured["A_log"].dtype == torch.float32
        assert (captured["A_log"] - a_log_ckpt).abs().max().item() == 0.0
        assert vlm.model.language_model.layers[0].linear_attn.A_log.grad is not None
        grad_norm = fsdp_utils.fsdp2_clip_grad_norm_(vlm.parameters(), max_norm=1.0)
        assert torch.isfinite(grad_norm)

        with torch.no_grad():
            ref_vis = ref.model.visual(pixel_values.to(torch.bfloat16).to(torch.float32))
        assert (captured["visual"] - ref_vis).abs().max().item() == 0.0

        # 2) Without outer autocast: linear_attn output_dtype=bf16 still prevents float != BFloat16 in MLP.
        vlm.zero_grad()
        logits_no_ac = vlm(input_ids, pixel_values)
        logits_no_ac.float().sum().backward()
        assert seen_dtypes["visual.patch_embed"] == torch.float32
        assert seen_dtypes["visual.merger"] == torch.float32
        assert seen_dtypes["layer0.linear_attn"] == torch.bfloat16
        assert seen_dtypes["layer0.mlp"] == torch.bfloat16


def test_fsdp_weight_source_and_rdt_source_preserve_fp32_modules_exact_parity(monkeypatch):
    """Verify FsdpWeightSource, RdtFsdpWeightSource, and FSDPPolicyWorkerBase._build_weight_source
    sync matched `fp32_modules` (model.visual.* and *.A_log) in torch.float32 with 0.0 error relative
    to what the FSDP2 trainer sees during forward, while unmatched LLM weights stay BF16."""
    _install_vllm_weight_transfer_stub(monkeypatch)
    if "ray" not in sys.modules:
        monkeypatch.setitem(sys.modules, "ray", types.ModuleType("ray"))

    # Reload sources/rdt_send cleanly against stubbed vllm if needed.
    for mod in (
        "skyrl.backends.skyrl_train.weight_sync.sources",
        "skyrl.backends.skyrl_train.weight_sync.sharded_rdt.sharded_rdt_base",
        "skyrl.backends.skyrl_train.weight_sync.sharded_rdt.rdt_send",
    ):
        monkeypatch.delitem(sys.modules, mod, raising=False)

    from skyrl.backends.skyrl_train.workers.fsdp import fsdp_worker

    torch.manual_seed(11)
    vlm = _DummyPEAR27B()

    with _single_rank_gloo():
        bf16_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=True
        )
        fsdp_kwargs = {"mp_policy": bf16_policy, "reshard_after_forward": True}
        fp32_patterns = ["model.visual", "A_log"]
        fsdp_utils.apply_fsdp2(vlm, fsdp_kwargs, FSDPConfig(fp32_modules=fp32_patterns))

        # Capture exact parameter values seen by trainer during forward.
        trainer_seen: dict[str, torch.Tensor] = {}

        def _cap_vis(mod, inp):
            trainer_seen["model.visual.merger.weight"] = mod.merger.weight.detach().clone()
            trainer_seen["model.visual.patch_embed.weight"] = mod.patch_embed.weight.detach().clone()

        def _cap_gdn(mod, inp):
            trainer_seen["model.language_model.layers.0.linear_attn.A_log"] = mod.A_log.detach().clone()

        vlm.model.visual.register_forward_pre_hook(_cap_vis)
        vlm.model.language_model.layers[0].linear_attn.register_forward_pre_hook(_cap_gdn)

        with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            vlm(torch.tensor([[1, 2, 3, 4]], dtype=torch.long), torch.randn(1, 3, 2, 4, 4))

        worker = fsdp_worker.FSDPPolicyWorkerBase.__new__(fsdp_worker.FSDPPolicyWorkerBase)
        worker._is_multimodal_lm_only = False
        worker.model = types.SimpleNamespace(model=vlm)
        worker.cfg = types.SimpleNamespace(policy=PolicyConfig(fsdp_config=FSDPConfig(fp32_modules=fp32_patterns)))

        for backend in ("nccl", "sharded_rdt"):
            source = worker._build_weight_source(torch.bfloat16, backend)
            meta_by_name = {m.name: m for m in source.metadata}
            sent_by_name = dict(source.iter_full())

            assert list(meta_by_name.keys()) == list(sent_by_name.keys())
            for name, meta in meta_by_name.items():
                assert sent_by_name[name].dtype == meta.dtype, f"{backend}: metadata/iter_full dtype mismatch on {name}"

            # Matched FP32 keys: strictly float32 and bitwise equal (diff == 0.0) to trainer forward values.
            for fp32_key, trainer_val in trainer_seen.items():
                assert meta_by_name[fp32_key].dtype == torch.float32, f"{backend}: {fp32_key} metadata not fp32"
                assert sent_by_name[fp32_key].dtype == torch.float32, f"{backend}: {fp32_key} tensor not fp32"
                assert trainer_val.dtype == torch.float32
                assert (sent_by_name[fp32_key] - trainer_val).abs().max().item() == 0.0, (
                    f"{backend}: {fp32_key} synced value drifted from trainer forward value"
                )

            # Every visual weight must be float32.
            visual_keys = [k for k in sent_by_name if k.startswith("model.visual.")]
            assert visual_keys
            assert all(sent_by_name[k].dtype == torch.float32 for k in visual_keys)

            # Unmatched LLM weights (including linear_attn.in_proj, mlp, lm_head) must stay bfloat16.
            for bf16_key in (
                "model.language_model.layers.0.linear_attn.in_proj.weight",
                "model.language_model.layers.0.mlp.weight",
                "model.language_model.layers.1.self_attn.weight",
                "lm_head.weight",
            ):
                assert meta_by_name[bf16_key].dtype == torch.bfloat16, f"{backend}: {bf16_key} metadata not bf16"
                assert sent_by_name[bf16_key].dtype == torch.bfloat16, f"{backend}: {bf16_key} tensor not bf16"


def test_real_fully_shard_fp32_modules_visual_fa2_fallback_to_sdpa_text_keeps_fa2(monkeypatch):
    """Real HF `Qwen3_5ForConditionalGeneration` attention dispatch under `_attn_implementation='flash_attention_2'`
    and `fp32_modules=['model.visual', 'A_log']`:
    - Only the FP32 vision subtree config is switched to `'sdpa'`; root and text configs stay `'flash_attention_2'`.
    - Multimodal forward+backward under `torch.autocast(bf16)` runs vision attention via SDPA in FP32
      (never passing FP32 tensors to FlashAttention) while text full-attention still uses FA2 in BF16."""
    from transformers import modeling_flash_attention_utils as mfa
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3_5 import (
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
    )

    fa_calls: list[tuple[str, torch.dtype, tuple[int, ...]]] = []
    sdpa_calls: list[tuple[str, torch.dtype]] = []

    def _assert_fa_dtype(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        for tensor in (q, k, v):
            if tensor.dtype not in (torch.float16, torch.bfloat16):
                raise RuntimeError("FlashAttention only support fp16 and bf16 data type")

    def _fake_flash_fn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kw) -> torch.Tensor:
        _assert_fa_dtype(q, k, v)
        fa_calls.append(("flash_fn", q.dtype, tuple(q.shape)))
        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            qt, kt, vt, is_causal=bool(kw.get("causal", False)), enable_gqa=(qt.shape[1] != kt.shape[1])
        )
        return out.transpose(1, 2)

    def _fake_flash_varlen_fn(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        **kw,
    ) -> torch.Tensor:
        _assert_fa_dtype(q, k, v)
        fa_calls.append(("flash_varlen_fn", q.dtype, tuple(q.shape)))
        qt = q.transpose(0, 1).unsqueeze(0)
        kt = k.transpose(0, 1).unsqueeze(0)
        vt = v.transpose(0, 1).unsqueeze(0)
        out = F.scaled_dot_product_attention(
            qt, kt, vt, is_causal=bool(kw.get("causal", False)), enable_gqa=(qt.shape[1] != kt.shape[1])
        )
        return out.squeeze(0).transpose(0, 1)

    class _KwargsAdapter(tuple):
        """Dual-compatible return value for `lazy_import_flash_attention`'s second element:
        directly callable for transformers <=5.16 (single `process_flash_kwargs_fn`) and
        unpackable as a 2-tuple for transformers >=5.23 (`(process_flash_kwargs_fn, process_paged_kwargs_fn)`)."""

        def __call__(self, *args, **k):
            return self[0](*args, **k)

    _kwargs_adapter = _KwargsAdapter((lambda *a, **k: {"causal": bool(k.get("is_causal", False))}, lambda *a, **k: {}))

    def _fake_lazy_import(attn_impl: str | None, **kw):
        return (
            (_fake_flash_fn, _fake_flash_varlen_fn, None, None, None),
            _kwargs_adapter,
        )

    orig_sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def _spy_sdpa(module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *args, **kwargs):
        sdpa_calls.append((module.__class__.__name__, query.dtype))
        return orig_sdpa(module, query, key, value, *args, **kwargs)

    monkeypatch.setattr(mfa, "lazy_import_flash_attention", _fake_lazy_import)
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "sdpa", _spy_sdpa)

    cfg = Qwen3_5Config(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "layer_types": ["linear_attention", "full_attention"],
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [1, 1, 0],
            },
        },
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
        },
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
        tie_word_embeddings=False,
    )
    torch.manual_seed(23)
    model = Qwen3_5ForConditionalGeneration(cfg)
    model.config._attn_implementation = "flash_attention_2"

    with _single_rank_gloo():
        bf16_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=True
        )
        fsdp_utils.apply_fsdp2(
            model,
            {"mp_policy": bf16_policy, "reshard_after_forward": True},
            FSDPConfig(fp32_modules=["model.visual", "A_log"]),
        )

        input_ids = torch.tensor([[1, 62, 60, 60, 60, 60, 63, 2]], dtype=torch.long)
        mm_token_type_ids = torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
        pixel_values = torch.randn(16, 3 * 2 * 4 * 4, dtype=torch.float32)
        image_grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long)

        gdn_weight_dtypes: dict[str, torch.dtype] = {}
        gdn = model.model.language_model.layers[0].linear_attn
        gdn.register_forward_pre_hook(
            lambda mod, inp: gdn_weight_dtypes.update(
                {
                    "A_log": mod.A_log.dtype,
                    "in_proj_qkv": mod.in_proj_qkv.weight.dtype,
                    "out_proj": mod.out_proj.weight.dtype,
                    "conv1d": mod.conv1d.weight.dtype,
                }
            )
        )

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = model(
                input_ids=input_ids,
                mm_token_type_ids=mm_token_type_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )
            out.logits.float().sum().backward()

        assert gdn_weight_dtypes == {
            "A_log": torch.float32,
            "in_proj_qkv": torch.bfloat16,
            "out_proj": torch.bfloat16,
            "conv1d": torch.bfloat16,
        }
        assert torch.isfinite(fsdp_utils.fsdp2_clip_grad_norm_(model.parameters(), max_norm=1.0))

        assert model.model.visual.config._attn_implementation == "sdpa"
        assert all(blk.attn.config._attn_implementation == "sdpa" for blk in model.model.visual.blocks)
        assert model.config._attn_implementation == "flash_attention_2"
        assert model.config.text_config._attn_implementation == "flash_attention_2"
        assert model.model.language_model.layers[1].self_attn.config._attn_implementation == "flash_attention_2"

    assert len(sdpa_calls) == 2
    assert all(mod_cls == "Qwen3_5VisionAttention" and dtype == torch.float32 for mod_cls, dtype in sdpa_calls)
    assert len(fa_calls) == 1
    assert fa_calls[0][0] == "flash_fn"
    assert fa_calls[0][1] == torch.bfloat16


def test_apply_fsdp2_fp32_flash_attn_fallback_isolates_shared_and_subtree_configs(monkeypatch):
    """Verify FA2/FA3 fallback updates exclusive FP32 subtree configs in place and clones shared configs
    so non-FP32 parent/sibling modules retain FlashAttention."""
    monkeypatch.setattr(fsdp_utils, "fully_shard", lambda mod, **kwargs: mod)
    bf16_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=True)
    fsdp_kwargs = {"mesh": None, "mp_policy": bf16_policy, "offload_policy": None, "reshard_after_forward": True}

    for fa_impl in ("flash_attention_2", "flash_attention_3"):
        # Case 1: exclusive vision config (mutated in place); root/text stay on fa_impl.
        vlm = _DummyPEAR27B()
        vlm.config._attn_implementation = fa_impl
        vlm.model.visual.config = types.SimpleNamespace(_attn_implementation=fa_impl)
        vlm.model.visual.blocks[0].config = vlm.model.visual.config
        vlm.model.language_model.config = types.SimpleNamespace(_attn_implementation=fa_impl)

        fsdp_utils.apply_fsdp2(vlm, fsdp_kwargs, FSDPConfig(fp32_modules=["model.visual", "A_log"]))
        assert vlm.model.visual.config._attn_implementation == "sdpa"
        assert vlm.model.visual.blocks[0].config._attn_implementation == "sdpa"
        assert vlm.config._attn_implementation == fa_impl
        assert vlm.model.language_model.config._attn_implementation == fa_impl

        # Case 2: shared config between an FP32 subtree and root/text (cloned for FP32 subtree only).
        shared_vlm = _DummyPEAR27B()
        shared_cfg = types.SimpleNamespace(tie_word_embeddings=False, _attn_implementation=fa_impl)
        shared_vlm.config = shared_cfg
        shared_vlm.model.visual.config = shared_cfg
        shared_vlm.model.language_model.config = shared_cfg

        fsdp_utils.apply_fsdp2(shared_vlm, fsdp_kwargs, FSDPConfig(fp32_modules=["model.visual", "A_log"]))
        assert shared_vlm.model.visual.config is not shared_cfg
        assert shared_vlm.model.visual.config._attn_implementation == "sdpa"
        assert shared_vlm.config._attn_implementation == fa_impl
        assert shared_vlm.model.language_model.config._attn_implementation == fa_impl


def _two_rank_ignored_fp32_worker(rank: int, world_size: int, port: int, result_queue) -> None:
    from skyrl.backends.skyrl_train.distributed.fsdp_strategy import FSDPStrategy
    from skyrl.train.config import OptimizerConfig

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(19)
        vlm = _DummyPEAR27B()
        full_sd = {k: v.detach().clone() for k, v in vlm.state_dict().items()} if rank == 0 else {}
        vlm.to(torch.device("meta"))
        bf16_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=True
        )
        fsdp_utils.apply_fsdp2(
            vlm, {"mp_policy": bf16_policy, "reshard_after_forward": True}, FSDPConfig(fp32_modules=["A_log"])
        )
        fsdp_utils.fsdp2_load_full_state_dict(vlm, full_sd, cpu_offload=None)

        groups = fsdp_utils.fsdp2_optimizer_param_groups(vlm)
        assert isinstance(groups, list) and len(groups) == 2
        opt = torch.optim.AdamW(groups, lr=1e-2, foreach=True)
        strategy = FSDPStrategy(
            fsdp_config=FSDPConfig(fp32_modules=["A_log"]),
            optimizer_config=OptimizerConfig(lr=1e-2, max_grad_norm=1.0),
        )

        # Accumulate 2 micro-batches per rank (no backward hook all-reduce; synced once in optimizer_step).
        for mb in range(2):
            g = torch.Generator().manual_seed(100 * rank + mb)
            input_ids = torch.randint(0, 16, (1, 4), generator=g)
            pixel_values = torch.randn(1, 3, 2, 4, 4, generator=g, dtype=torch.float32)
            vlm(input_ids, pixel_values).float().sum().backward()

        grad_norm = strategy.optimizer_step(opt, vlm, scheduler=None)
        assert grad_norm is not None and torch.isfinite(grad_norm)

        # Verify rank 0 and rank 1 have bit-identical A_log after step.
        a_log = vlm.model.language_model.layers[0].linear_attn.A_log.detach().clone()
        a_ref = a_log.clone()
        dist.broadcast(a_ref, src=0)
        assert torch.equal(a_log, a_ref), f"rank {rank} A_log diverged"

        # Verify partial-rank grad=None on an ignored param does not deadlock and averages safely.
        vlm.zero_grad(set_to_none=True)
        if rank == 0:
            vlm.model.language_model.layers[0].linear_attn.A_log.grad = torch.full_like(a_log, 4.0)
        else:
            vlm.model.language_model.layers[0].linear_attn.A_log.grad = None
        fsdp_utils.fsdp2_all_reduce_ignored_fp32_grads_(vlm)
        synced = vlm.model.language_model.layers[0].linear_attn.A_log.grad
        assert synced is not None and torch.allclose(synced, torch.full_like(a_log, 2.0))

        # Verify all-ranks grad=None leaves grad=None untouched.
        vlm.zero_grad(set_to_none=True)
        fsdp_utils.fsdp2_all_reduce_ignored_fp32_grads_(vlm)
        assert vlm.model.language_model.layers[0].linear_attn.A_log.grad is None

        if rank == 0:
            result_queue.put(a_log.tolist())
    finally:
        dist.destroy_process_group()


def test_ignored_fp32_param_foreach_adamw_device_selection_and_two_rank_sync():
    """Verify:
    1. Mixed DTensor + ignored plain Tensor splits into 2 optimizer param_groups so AdamW(foreach=True)
       succeeds and round-trips optimizer.state_dict() cleanly.
    2. _ignored_param_device prefers a DTensor's device over an earlier plain CPU parameter.
    3. Multi-rank gradient accumulation syncs ignored FP32 grads once in FSDPStrategy.optimizer_step
       (matching single-rank full-batch reference) without backward hooks or partial-rank deadlocks."""
    import torch.multiprocessing as mp
    from torch.distributed.tensor import DTensor

    torch.manual_seed(19)
    ref = _DummyPEAR27B()
    vlm = _DummyPEAR27B()
    vlm.load_state_dict(ref.state_dict())
    full_sd = {k: v.detach().clone() for k, v in vlm.state_dict().items()}
    a_log_ckpt = ref.model.language_model.layers[0].linear_attn.A_log.detach().clone()

    with _single_rank_gloo():
        vlm.to(torch.device("meta"))
        bf16_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=True
        )
        fsdp_utils.apply_fsdp2(
            vlm, {"mp_policy": bf16_policy, "reshard_after_forward": True}, FSDPConfig(fp32_modules=["A_log"])
        )
        fsdp_utils.fsdp2_load_full_state_dict(vlm, full_sd, cpu_offload=None)

        a_log = vlm.model.language_model.layers[0].linear_attn.A_log
        assert not a_log.is_meta and a_log.dtype == torch.float32
        assert (a_log.detach() - a_log_ckpt).abs().max().item() == 0.0
        assert not getattr(a_log, "_skyrl_grad_sync_hooked", False)

        # _ignored_param_device prefers DTensor device even when a plain tensor appears first.
        dt_first = next(p for p in vlm.parameters() if isinstance(p, DTensor))
        assert fsdp_utils._ignored_param_device(vlm) == dt_first.device

        # Compute single-rank 4-microbatch reference (equivalent to 2 ranks x 2 micro-batches, averaged by 2).
        for rank in range(2):
            for mb in range(2):
                g = torch.Generator().manual_seed(100 * rank + mb)
                input_ids = torch.randint(0, 16, (1, 4), generator=g)
                pixel_values = torch.randn(1, 3, 2, 4, 4, generator=g, dtype=torch.float32)
                (vlm(input_ids, pixel_values).float().sum() / 2.0).backward()

        # Single-group AdamW(foreach=True) fails on mixed DTensor + plain Tensor; split groups succeed.
        with pytest.raises(RuntimeError, match="mixed torch.Tensor and DTensor"):
            torch.optim.AdamW(vlm.parameters(), lr=1e-2, foreach=True).step()

        groups = fsdp_utils.fsdp2_optimizer_param_groups(vlm)
        assert len(groups) == 2
        opt = torch.optim.AdamW(groups, lr=1e-2, foreach=True)
        grad_norm = fsdp_utils.fsdp2_clip_grad_norm_(vlm.parameters(), max_norm=1.0)
        assert torch.isfinite(grad_norm)
        opt.step()
        # Optimizer state_dict / load_state_dict round-trip with split param groups.
        opt_sd = opt.state_dict()
        opt2 = torch.optim.AdamW(fsdp_utils.fsdp2_optimizer_param_groups(vlm), lr=1e-2, foreach=True)
        opt2.load_state_dict(opt_sd)
        ref_a_log_after = vlm.model.language_model.layers[0].linear_attn.A_log.detach().clone()

    # 2-rank gloo multiprocess test: 2 micro-batches per rank + FSDPStrategy.optimizer_step matches single-rank ref.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_two_rank_ignored_fp32_worker, args=(2, port, q), nprocs=2, join=True)
    two_rank_a_log = torch.tensor(q.get(), dtype=torch.float32)
    torch.testing.assert_close(two_rank_a_log, ref_a_log_after, rtol=1e-4, atol=1e-4)
