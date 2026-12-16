# This code is adapted from VERL
# https://github.com/volcengine/verl/blob/main/verl/utils/fsdp_utils.py
# The original copyright is reproduced below:
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextlib
import copy
import functools
import logging
from collections import OrderedDict
from typing import Union

import torch
import torch.distributed as dist
import torch.nn as nn
from omegaconf import DictConfig
from packaging import version
from peft.utils.save_and_load import get_peft_model_state_dict
from torch.distributed import DeviceMesh
from torch.distributed.device_mesh import init_device_mesh

from skyrl.train.config import FSDPConfig

if version.parse(torch.__version__) >= version.parse("2.6"):
    from torch.distributed.fsdp import (
        CPUOffloadPolicy,
        FSDPModule,
        MixedPrecisionPolicy,
        fully_shard,
    )
elif version.parse(torch.__version__) >= version.parse("2.4"):
    from torch.distributed._composable.fsdp import (
        CPUOffloadPolicy,
        FSDPModule,
        MixedPrecisionPolicy,
        fully_shard,
    )
else:
    fully_shard, MixedPrecisionPolicy, FSDPModule, CPUOffloadPolicy = None, None, None, None

logger = logging.getLogger(__name__)


def freeze_vision_modules(model: nn.Module) -> tuple[int, int]:
    """Freeze vision encoder parameters (``model.visual`` and compatible ``visual``) in place.

    Returns ``(frozen_params, trainable_params)`` measured in scalar elements and logs the counts.
    """
    roots = [model]
    if hasattr(model, "get_base_model"):
        try:
            base = model.get_base_model()
            if isinstance(base, nn.Module) and base is not model:
                roots.append(base)
        except Exception:
            pass

    vision_modules: list[tuple[str, nn.Module]] = []
    seen_mod_ids: set[int] = set()
    for root in roots:
        inner = getattr(root, "model", None)
        candidates = (
            ("model.visual", getattr(inner, "visual", None) if isinstance(inner, nn.Module) else None),
            ("visual", getattr(root, "visual", None)),
        )
        for label, mod in candidates:
            if isinstance(mod, nn.Module) and id(mod) not in seen_mod_ids:
                seen_mod_ids.add(id(mod))
                vision_modules.append((label, mod))

    frozen_params = 0
    seen_param_ids: set[int] = set()
    for _, mod in vision_modules:
        for param in mod.parameters():
            if id(param) not in seen_param_ids:
                seen_param_ids.add(id(param))
                param.requires_grad_(False)
                frozen_params += param.numel()

    if not vision_modules or frozen_params == 0:
        raise ValueError(
            "freeze_vision=True requested, but no vision encoder submodule (model.visual / visual) "
            "with trainable parameters was found."
        )

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    labels = ", ".join(label for label, _ in vision_modules)
    logger.info(
        "freeze_vision enabled: froze %d parameters across [%s]; %d trainable parameters remain.",
        frozen_params,
        labels,
        trainable_params,
    )
    return frozen_params, trainable_params


def init_fn(x: torch.nn.Module):
    if torch.distributed.get_rank() != 0:
        x = x.to_empty(device=torch.cuda.current_device(), recurse=False)
        torch.cuda.empty_cache()
    return x


def should_use_meta_init(use_meta_tensor=True, mesh: DeviceMesh = None) -> bool:
    """Return True when this rank should create an empty model on meta device."""
    if not use_meta_tensor:
        return False
    if mesh is None:
        return torch.distributed.get_rank() != 0
    return mesh.get_coordinate()[-1] != 0


def _current_buffer_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        acc = torch.accelerator.current_accelerator()
        if acc is not None:
            return torch.device(acc.type, torch.accelerator.current_device_index())
    return torch.device("cpu")


@torch.no_grad()
def offload_fsdp2_model_to_cpu(model, empty_cache: bool = True, keep_buffers_on_device: bool = False):
    # Materialize any leftover meta buffers (e.g. non-persistent inv_freq from
    # RotaryEmbedding created via from_config on meta device).  We must NOT call
    # model.to_empty() because that would wipe already-loaded FSDP parameters.
    meta_buf_device = _current_buffer_device() if keep_buffers_on_device else torch.device("cpu")
    for module in model.modules():
        for key in list(module._buffers.keys()):
            buf = module._buffers[key]
            if buf is not None and buf.device.type == "meta":
                module._buffers[key] = torch.empty(buf.shape, dtype=buf.dtype, device=meta_buf_device)
    if keep_buffers_on_device:
        # PyTorch FSDP2 CPUOffloadPolicy only offloads/prefetches FSDPParam
        # parameters and never manages module buffers.  Temporarily detach
        # _buffers around model.to("cpu") so parameters still go through
        # FSDPModule._apply / nn.Module._apply (reshard, swap_tensors,
        # reset_sharded_param) while persistent and non-persistent buffers stay
        # untouched on their compute device.
        saved_buffers = [(module, module._buffers) for module in model.modules()]
        try:
            for module, _ in saved_buffers:
                module._buffers = {}
            model.to("cpu", non_blocking=True)
        finally:
            for module, buffers in saved_buffers:
                module._buffers = buffers
    else:
        model.to("cpu", non_blocking=True)
    if empty_cache:
        torch.cuda.empty_cache()


@torch.no_grad()
def load_fsdp2_model_to_gpu(model):
    device = torch.cuda.current_device()
    model.to(device, non_blocking=True)


@torch.no_grad()
def offload_fsdp_optimizer(optimizer):
    if not optimizer.state:
        return
    for param_group in optimizer.param_groups:
        for param in param_group["params"]:
            state = optimizer.state[param]
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to("cpu", non_blocking=True)


@torch.no_grad()
def load_fsdp_optimizer(optimizer, device_id):
    if not optimizer.state:
        return
    for param_group in optimizer.param_groups:
        for param in param_group["params"]:
            state = optimizer.state[param]
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device_id, non_blocking=True)


def _sync_non_persistent_buffers(model: torch.nn.Module, loaded_sd: dict):
    """Broadcast non-persistent buffers (e.g. inv_freq) from rank 0 to all ranks.

    Non-persistent buffers are excluded from state_dict so they are never loaded
    by the parameter broadcast loop.  On non-rank-0 meta-init they remain on the
    meta device with no data; rank 0 has the correctly computed values.
    """
    for module in model.modules():
        non_persistent = getattr(module, "_non_persistent_buffers_set", set())
        for key in sorted(non_persistent):
            buf = module._buffers.get(key)
            if buf is None:
                continue
            if dist.get_rank() == 0:
                src = buf.detach().cuda()
            else:
                src = torch.empty(buf.shape, dtype=buf.dtype, device="cuda")
            dist.broadcast(src, src=0)
            module._buffers[key] = src


def fsdp2_load_full_state_dict(model: torch.nn.Module, full_sd: dict, cpu_offload=None):
    """
    Loads a full state dict (assumed populated on rank 0) into a sharded FSDP2
    model by broadcasting from rank 0 and distributing per-parameter shards.

    Uses PyTorch's `set_model_state_dict` with `full_state_dict=True` +
    `broadcast_from_rank0=True`, which internally does the per-parameter
    broadcast and DTensor distribution that we used to do manually. The
    utility also releases intermediate staging tensors as it goes, so the
    caching allocator can return memory to the device pool after init.

    Args:
        model (`torch.nn.Module`):
            The model to load the state dict into, expected to be on meta
            device on all ranks except rank 0 (or on meta on all ranks and
            full_sd populated on rank 0).
        full_sd (`dict`): The full state dict to load (only rank 0 needs
            real data; non-rank-0 ranks may pass an empty dict).
    """
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        set_model_state_dict,
    )

    set_model_state_dict(
        model,
        full_sd,
        options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
    )

    # Broadcast non-persistent buffers (e.g. inv_freq from RotaryEmbedding)
    # that are excluded from state_dict.  On non-rank-0 meta-init these are
    # still on the meta device with no data; rank 0 has the correct values.
    _sync_non_persistent_buffers(model, {})

    if cpu_offload:
        # Under FSDP2 CPUOffloadPolicy, PyTorch only offloads/prefetches
        # sharded parameters and FSDPStrategy.backload_to_gpu() is a no-op;
        # keep module buffers (including non-persistent rotary inv_freq) on the
        # compute device while offloading parameters to CPU.
        offload_fsdp2_model_to_cpu(model, keep_buffers_on_device=True)
    _materialize_ignored_fp32_params(
        model, target_device=_current_buffer_device() if cpu_offload else _ignored_param_device(model)
    )
    return model


def fsdp2_get_full_state_dict(model: torch.nn.Module, cpu_offload=True, rank0_only=True):
    """
    Get the full state dict from an FSDP2 model using proper PyTorch FSDP2 APIs.
    This function will gather the complete state dict on rank 0 only by default.

    Args:
        model (`torch.nn.Module`): The FSDP2 model to get state dict from
        cpu_offload (`bool`): Whether to offload to CPU
        rank0_only (`bool`): Whether to gather full state dict only on rank 0

    Returns:
        dict: The full state dict (only on rank 0 if rank0_only=True, empty dict on other ranks)
    """
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
    )

    # All ranks must participate in the collective operation
    options = StateDictOptions(
        full_state_dict=True, cpu_offload=cpu_offload, broadcast_from_rank0=False  # We want to get, not set
    )

    # This must be called on all ranks for the collective operation to work
    state_dict = get_model_state_dict(model, options=options)

    # If rank0_only is True, clear the state_dict on non-rank-0 processes
    if rank0_only and dist.get_rank() != 0:
        # Clear the state dict on non-rank-0 processes to save memory
        state_dict.clear()

    return state_dict


def _matches_fp32_name(name: str, pattern: str) -> bool:
    p = pattern.strip(".")
    if not p or not name:
        return False
    return name == p or name.endswith("." + p)


def _matches_fp32_subtree(name: str, pattern: str) -> bool:
    p = pattern.strip(".")
    if not p or not name:
        return False
    return name == p or name.startswith(p + ".") or name.endswith("." + p) or f".{p}." in name


def _matched_fp32_params(name: str, module: nn.Module, patterns: list[str]) -> tuple[set[str], list[tuple[str, nn.Parameter]]]:
    matched: set[str] = set()
    params: list[tuple[str, nn.Parameter]] = []
    for pname, param in module.named_parameters(recurse=False):
        full_pname = f"{name}.{pname}" if name else pname
        hit = False
        for pat in patterns:
            if _matches_fp32_name(full_pname, pat):
                matched.add(pat)
                hit = True
        if hit:
            params.append((pname, param))
    return matched, params


def _ignored_param_device(model: nn.Module, mesh: DeviceMesh | None = None) -> torch.device:
    if mesh is not None and getattr(mesh, "device_type", None) == "cuda":
        return torch.device("cuda", torch.cuda.current_device())
    if mesh is not None and getattr(mesh, "device_type", None) == "cpu":
        return torch.device("cpu")
    from torch.distributed.tensor import DTensor

    for p in model.parameters():
        if isinstance(p, DTensor) and not p.is_meta:
            return p.device
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    for p in model.parameters():
        if not p.is_meta:
            return p.device
    return torch.device("cpu")


def _materialize_ignored_fp32_params(model: nn.Module, target_device: torch.device | None = None) -> set[nn.Parameter]:
    """Ensure FSDP2-ignored FP32 parameters are materialized on ``target_device``."""
    ignored: set[nn.Parameter] = set()
    for mod in model.modules():
        pnames = getattr(mod, "_skyrl_ignored_fp32_params", None)
        if not pnames:
            continue
        for pname in sorted(pnames):
            p = mod._parameters.get(pname)
            if p is None:
                continue
            if target_device is not None and p.device != target_device:
                if p.is_meta:
                    p = nn.Parameter(
                        torch.empty(p.shape, dtype=p.dtype, device=target_device),
                        requires_grad=p.requires_grad,
                    )
                    mod._parameters[pname] = p
                else:
                    p.data = p.data.to(target_device)
            ignored.add(p)
    return ignored


def fsdp2_optimizer_param_groups(model: nn.Module):
    """Split DTensor and plain Tensor parameters into separate param groups when both are present.

    On CUDA, ``AdamW`` defaults to ``foreach=True``, which raises a mixed Tensor/DTensor error when
    FSDP2-sharded ``DTensor`` parameters share a param group with ``ignored_params`` plain tensors.
    """
    from torch.distributed.tensor import DTensor

    params = list(model.parameters())
    dt_params = [p for p in params if isinstance(p, DTensor)]
    loc_params = [p for p in params if not isinstance(p, DTensor)]
    if dt_params and loc_params:
        return [{"params": dt_params}, {"params": loc_params}]
    return params


def fsdp2_all_reduce_ignored_fp32_grads_(model: nn.Module) -> None:
    """All-reduce gradients of FSDP2-ignored FP32 parameters once per optimizer step.

    Runs outside backward in deterministic module/parameter order so it never races with FSDP2
    NCCL collectives, stays compatible with 2D HSDP gradient accumulation, and safely handles
    parameters whose gradient is ``None`` on a subset of ranks.
    """
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return
    with torch.no_grad():
        ignored: list[nn.Parameter] = []
        seen: set[int] = set()
        for _, mod in model.named_modules():
            pnames = getattr(mod, "_skyrl_ignored_fp32_params", None)
            if not pnames:
                continue
            for pname in sorted(pnames):
                p = mod._parameters.get(pname)
                if p is not None and p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    ignored.append(p)
        if not ignored:
            return

        world_size = dist.get_world_size()
        reduce_device = (
            torch.device("cuda", torch.cuda.current_device())
            if dist.get_backend() == "nccl"
            else ignored[0].device
        )
        flags = torch.tensor(
            [1 if p.grad is not None else 0 for p in ignored],
            dtype=torch.int32,
            device=reduce_device,
        )
        dist.all_reduce(flags, op=dist.ReduceOp.SUM)
        active = [p for p, count in zip(ignored, flags.tolist()) if count > 0]
        if not active:
            return

        buckets: dict[tuple[torch.device, torch.dtype], list[nn.Parameter]] = {}
        for p in active:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            buckets.setdefault((p.grad.device, p.grad.dtype), []).append(p)

        for (dev, _), group in sorted(buckets.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
            flat = torch.cat([p.grad.reshape(-1) for p in group])
            if dev != reduce_device:
                flat_dev = flat.to(reduce_device)
                dist.all_reduce(flat_dev, op=dist.ReduceOp.SUM)
                flat_dev.div_(world_size)
                flat = flat_dev.to(dev)
            else:
                dist.all_reduce(flat, op=dist.ReduceOp.SUM)
                flat.div_(world_size)
            offset = 0
            for p in group:
                numel = p.grad.numel()
                p.grad.copy_(flat[offset : offset + numel].view_as(p.grad))
                offset += numel


def _disable_autocast_forward(module: nn.Module) -> None:
    """Wrap ``module.forward`` so active CUDA/CPU autocast contexts are disabled inside FP32 subtrees."""
    orig_forward = module.forward
    if getattr(orig_forward, "_skyrl_fp32_autocast_disabled", False):
        return

    @functools.wraps(orig_forward)
    def _fp32_forward(*args, **kwargs):
        with contextlib.ExitStack() as stack:
            for dev_type in ("cuda", "cpu"):
                if torch.is_autocast_enabled(dev_type):
                    stack.enter_context(torch.autocast(device_type=dev_type, enabled=False))
            return orig_forward(*args, **kwargs)

    _fp32_forward._skyrl_fp32_autocast_disabled = True
    module.forward = _fp32_forward


def _fallback_fp32_flash_attn_to_sdpa(
    module: nn.Module,
    non_fp32_config_ids: set[int],
    cloned_configs: dict[int, object],
) -> int:
    """Switch FlashAttention configs inside an FP32 module subtree to ``sdpa``.

    FlashAttention kernels only accept fp16/bf16 tensors and fail when an FP32
    subtree runs with autocast disabled. Subtree-exclusive configs (such as a
    VLM ``vision_config``) are updated in place; configs shared with modules
    outside FP32 subtrees are shallow-copied first so parent/text layers keep
    FlashAttention.
    """
    switched = 0
    for sub in module.modules():
        cfg = getattr(sub, "config", None)
        if cfg is None:
            continue
        attn_impl = getattr(cfg, "_attn_implementation", None)
        if not (isinstance(attn_impl, str) and attn_impl.startswith("flash_attention")):
            continue
        cfg_id = id(cfg)
        shares_outside = cfg_id in non_fp32_config_ids or any(
            id(getattr(cfg, key, None)) in non_fp32_config_ids for key in getattr(cfg, "sub_configs", ())
        )
        if shares_outside:
            cloned = cloned_configs.get(cfg_id)
            if cloned is None:
                cloned = copy.copy(cfg)
                if hasattr(cloned, "_attn_implementation_internal"):
                    cloned._attn_implementation_internal = "sdpa"
                else:
                    cloned._attn_implementation = "sdpa"
                cloned_configs[cfg_id] = cloned
            sub.config = cloned
        else:
            cfg._attn_implementation = "sdpa"
        switched += 1
    return switched


def apply_fsdp2(model, fsdp_kwargs, config: Union[FSDPConfig, DictConfig]):
    """model: AutoModelForCausalLM"""
    assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
    default_transformer_cls_names_to_wrap = getattr(model, "_no_split_modules", None)
    fsdp_transformer_layer_cls_to_wrap = (
        config.wrap_policy.get("transformer_layer_cls_to_wrap", None)
        if getattr(config, "wrap_policy", {}).get("transformer_layer_cls_to_wrap", None)
        else default_transformer_cls_names_to_wrap
    )

    if isinstance(fsdp_transformer_layer_cls_to_wrap, str):
        fsdp_transformer_layer_cls_to_wrap = [fsdp_transformer_layer_cls_to_wrap]
    elif isinstance(fsdp_transformer_layer_cls_to_wrap, set):
        fsdp_transformer_layer_cls_to_wrap = list(fsdp_transformer_layer_cls_to_wrap)

    assert len(fsdp_transformer_layer_cls_to_wrap) > 0 and fsdp_transformer_layer_cls_to_wrap[0] is not None

    raw_fp32_patterns = list(getattr(config, "fp32_modules", None) or ())
    fp32_patterns: list[str] = []
    for raw_pat in raw_fp32_patterns:
        pat = str(raw_pat).strip(".")
        if not pat:
            raise ValueError(f"FSDP2 fp32_modules contains an empty pattern: {raw_fp32_patterns!r}")
        fp32_patterns.append(pat)

    fp32_module_kwargs = None
    if fp32_patterns:
        fp32_module_mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.float32,
            reduce_dtype=torch.float32,
        )
        fp32_module_kwargs = {**fsdp_kwargs, "mp_policy": fp32_module_mp_policy}

    matched_patterns: set[str] = set()
    named_targets: list[tuple[str, nn.Module, str | None]] = []
    ignored_param_owners: list[tuple[nn.Module, str]] = []
    for name, module in model.named_modules():
        if not name:
            continue
        is_default_wrap = module.__class__.__name__ in fsdp_transformer_layer_cls_to_wrap or (
            isinstance(module, nn.Embedding) and not model.config.tie_word_embeddings
        )
        mod_hits = [pat for pat in fp32_patterns if _matches_fp32_name(name, pat)] if fp32_patterns else []
        param_hits, matched_params = (
            _matched_fp32_params(name, module, fp32_patterns) if fp32_patterns else (set(), [])
        )
        matched_patterns.update(mod_hits)
        matched_patterns.update(param_hits)

        is_direct_mod_hit = bool(mod_hits)
        in_fp32_subtree = bool(fp32_patterns) and (
            is_direct_mod_hit or any(_matches_fp32_subtree(name, pat) for pat in fp32_patterns)
        )
        if matched_params and not in_fp32_subtree:
            for pname, _ in matched_params:
                ignored_param_owners.append((module, pname))
        if is_default_wrap or is_direct_mod_hit:
            named_targets.append((name, module, "module" if in_fp32_subtree else None))

    root_param_hits, root_matched_params = (
        _matched_fp32_params("", model, fp32_patterns) if fp32_patterns else (set(), [])
    )
    matched_patterns.update(root_param_hits)
    for pname, _ in root_matched_params:
        ignored_param_owners.append((model, pname))

    if fp32_patterns:
        unmatched = [pat for pat in fp32_patterns if pat not in matched_patterns]
        if unmatched:
            raise ValueError(
                f"FSDP2 fp32_modules pattern(s) {unmatched!r} matched 0 modules or parameters "
                f"(configured fp32_modules={fp32_patterns!r})."
            )
        # Wrap deepest modules first so nested FP32 units (e.g. visual blocks) are sharded before parents.
        named_targets.sort(key=lambda item: item[0].count("."), reverse=True)

    ignored_fp32_params: set[nn.Parameter] = set()
    if ignored_param_owners:
        for owner_mod, pname in ignored_param_owners:
            owner_set = getattr(owner_mod, "_skyrl_ignored_fp32_params", None)
            if owner_set is None:
                owner_set = set()
                owner_mod._skyrl_ignored_fp32_params = owner_set
            owner_set.add(pname)
        ignored_fp32_params = _materialize_ignored_fp32_params(
            model, target_device=_ignored_param_device(model, fsdp_kwargs.get("mesh"))
        )

    base_kwargs = {**fsdp_kwargs, "ignored_params": ignored_fp32_params} if ignored_fp32_params else fsdp_kwargs
    if fp32_module_kwargs is not None and ignored_fp32_params:
        fp32_module_kwargs = {**fp32_module_kwargs, "ignored_params": ignored_fp32_params}

    non_fp32_config_ids: set[int] = set()
    cloned_configs: dict[int, object] = {}
    if fp32_patterns:
        fp32_subtree_mod_ids = {
            id(sub)
            for _, mod, fp32_mode in named_targets
            if fp32_mode == "module"
            for sub in mod.modules()
        }
        for mod in model.modules():
            if id(mod) not in fp32_subtree_mod_ids:
                mod_cfg = getattr(mod, "config", None)
                if mod_cfg is not None:
                    non_fp32_config_ids.add(id(mod_cfg))

    fp32_module_count = 0
    fp32_fa_fallback_count = 0
    for _, module, fp32_mode in named_targets:
        if fp32_mode == "module" and fp32_module_kwargs is not None:
            fully_shard(module, **fp32_module_kwargs)
            _disable_autocast_forward(module)
            fp32_fa_fallback_count += _fallback_fp32_flash_attn_to_sdpa(
                module, non_fp32_config_ids, cloned_configs
            )
            fp32_module_count += 1
        else:
            fully_shard(module, **base_kwargs)

    fully_shard(model, **base_kwargs)  # fsdp2 will not reshard_after_forward for root module

    if fp32_patterns:
        logger.info(
            "FSDP2 fp32_modules=%s: wrapped %d module subtree(s) (autocast disabled, %d FlashAttention "
            "config(s) switched to sdpa) and kept %d direct parameter(s) in native FP32 via ignored_params.",
            fp32_patterns,
            fp32_module_count,
            fp32_fa_fallback_count,
            len(ignored_fp32_params),
        )


def fsdp2_clip_grad_norm_(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False, foreach=None):
    """torch.nn.utils.clip_grad_norm_ can't run on cpu parameter DTensor or mixed DTensor/Tensor grads"""
    from torch.distributed.tensor import DTensor
    from torch.nn.utils.clip_grad import _clip_grads_with_norm_, _get_total_norm

    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    else:
        # prevent generators from being exhausted
        parameters = list(parameters)
    dt_params = [p for p in parameters if p.grad is not None and isinstance(p.grad, DTensor)]
    loc_params = [p for p in parameters if p.grad is not None and not isinstance(p.grad, DTensor)]
    if dt_params and loc_params:
        dt_norm = _get_total_norm([p.grad for p in dt_params], norm_type, False, foreach)
        if hasattr(dt_norm, "full_tensor"):
            dt_norm = dt_norm.full_tensor()
        loc_norm = _get_total_norm([p.grad for p in loc_params], norm_type, False, foreach)
        total_norm = torch.linalg.vector_norm(
            torch.stack([dt_norm.float(), loc_norm.to(dt_norm.device).float()]), ord=norm_type
        )
        if error_if_nonfinite and torch.logical_or(total_norm.isnan(), total_norm.isinf()):
            raise RuntimeError(
                f"The total norm of order {norm_type} for gradients from `parameters` is non-finite, so it cannot be clipped."
            )
        if torch.cuda.is_available():
            total_norm = total_norm.to(torch.cuda.current_device(), non_blocking=True)
        _clip_grads_with_norm_(dt_params, max_norm, total_norm, foreach)
        _clip_grads_with_norm_(loc_params, max_norm, total_norm.to(loc_params[0].grad.device), foreach)
        return total_norm
    grads = [p.grad for p in parameters if p.grad is not None]
    total_norm = _get_total_norm(grads, norm_type, error_if_nonfinite, foreach)
    if torch.cuda.is_available():
        total_norm = total_norm.to(torch.cuda.current_device(), non_blocking=True)
    _clip_grads_with_norm_(parameters, max_norm, total_norm, foreach)
    return total_norm


def create_device_mesh(world_size, fsdp_size):
    if fsdp_size < 0 or fsdp_size >= world_size:
        device_mesh = init_device_mesh("cuda", mesh_shape=(world_size,), mesh_dim_names=["fsdp"])
    else:
        device_mesh = init_device_mesh(
            "cuda", mesh_shape=(world_size // fsdp_size, fsdp_size), mesh_dim_names=["ddp", "fsdp"]
        )
    return device_mesh


"""
Adapted from Cruise.
"""

HALF_LIST = [16, "16", "fp16", "float16", torch.float16]
FLOAT_LIST = [32, "32", "fp32", "float32", torch.float32]
BFLOAT_LIST = ["bf16", "bfloat16", torch.bfloat16]


class PrecisionType:
    """Type of precision used.

    >>> PrecisionType.HALF == 16
    True
    >>> PrecisionType.HALF in (16, "16")
    True
    """

    HALF = "16"
    FLOAT = "32"
    FULL = "64"
    BFLOAT = "bf16"
    MIXED = "mixed"

    @staticmethod
    def supported_type(precision: Union[str, int]) -> bool:
        return any(x == precision for x in PrecisionType)

    @staticmethod
    def supported_types() -> list[str]:
        return [x.value for x in PrecisionType]

    @staticmethod
    def is_fp16(precision):
        return precision in HALF_LIST

    @staticmethod
    def is_fp32(precision):
        return precision in FLOAT_LIST

    @staticmethod
    def is_bf16(precision):
        return precision in BFLOAT_LIST

    @staticmethod
    def to_dtype(precision):
        if precision in HALF_LIST:
            return torch.float16
        elif precision in FLOAT_LIST:
            return torch.float32
        elif precision in BFLOAT_LIST:
            return torch.bfloat16
        else:
            raise RuntimeError(f"unexpected precision: {precision}")

    @staticmethod
    def to_str(precision):
        if precision == torch.float16:
            return "fp16"
        elif precision == torch.float32:
            return "fp32"
        elif precision == torch.bfloat16:
            return "bf16"
        else:
            raise RuntimeError(f"unexpected precision: {precision}")


# Reference: https://github.com/volcengine/verl/blob/main/verl/utils/fsdp_utils.py
def layered_summon_lora_params(fsdp_module) -> OrderedDict:

    def __prefix_submodules(module, prefix):
        for name, submodule in module.named_modules():
            if name.startswith(prefix) and "." not in name[len(prefix) :]:
                yield name, submodule

    lora_params = OrderedDict()
    prefix_list = [
        "base_model.model.",
        "base_model.model.model.",
        "base_model.model.model.layers.",
        "base_model.model.model.language_model.layers.",
    ]
    for prefix in prefix_list:
        for name, submodule in __prefix_submodules(fsdp_module, prefix):
            if name.endswith(".model") or name.endswith(".layers"):
                continue
            sub_lora_params = get_peft_model_state_dict(fsdp_module, state_dict=submodule.state_dict())
            sub_lora_params = {
                f"{name}.{param_name}": (
                    param.full_tensor().detach().cpu() if hasattr(param, "full_tensor") else param.detach().cpu()
                )
                for param_name, param in sub_lora_params.items()
            }
            lora_params.update(sub_lora_params)
            torch.cuda.empty_cache()
    return lora_params


def collect_lora_params(module) -> OrderedDict:
    """
    collect lora params or full params if base model is not ready in vllm
    requires `module` to be a `PeftModel` (or an FSDP2-wrapped one).
    """
    lora_params = get_peft_model_state_dict(module)
    lora_params = {
        name: param.full_tensor().detach().cpu() if hasattr(param, "full_tensor") else param.detach().cpu()
        for name, param in lora_params.items()
    }
    torch.cuda.empty_cache()
    return lora_params
