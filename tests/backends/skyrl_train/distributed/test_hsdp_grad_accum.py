"""CPU unit tests for 2D HSDP micro-batch gradient accumulation all-reduce gating."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch
from skyrl.backends.skyrl_train.workers.worker import CriticWorkerBase, PolicyWorkerBase
from skyrl.train.config import TrainerConfig


class _RecordingFSDPModel:
    def __init__(self) -> None:
        self.all_reduce_calls: list[bool] = []
        self.grad_sync_calls: list[bool] = []

    def set_requires_all_reduce(self, flag: bool, *, recurse: bool = True) -> None:
        self.all_reduce_calls.append(bool(flag))

    def set_requires_gradient_sync(self, flag: bool, *, recurse: bool = True) -> None:
        self.grad_sync_calls.append(bool(flag))


def _make_batch(n_rows: int) -> TrainingInputBatch:
    batch = TrainingInputBatch(
        {
            "sequences": torch.ones((n_rows, 8), dtype=torch.long),
            "attention_mask": torch.ones((n_rows, 8), dtype=torch.long),
            "response_mask": torch.ones((n_rows, 4), dtype=torch.long),
            "loss_mask": torch.ones((n_rows, 4), dtype=torch.float32),
            "advantages": torch.ones((n_rows, 4), dtype=torch.float32),
            "action_log_probs": torch.zeros((n_rows, 4), dtype=torch.float32),
        }
    )
    batch.metadata = {"response_length": 4}
    return batch


def _make_policy_worker(mesh_ndim: int, *, fail_on_micro: int | None = None):
    worker = PolicyWorkerBase.__new__(PolicyWorkerBase)
    worker.cfg = TrainerConfig()
    worker.cfg.micro_train_batch_size_per_gpu = 1
    worker.cfg.max_tokens_per_microbatch = -1
    worker.cfg.trim_microbatch_padding = False
    fsdp_inner = _RecordingFSDPModel()
    worker.model = SimpleNamespace(model=fsdp_inner)
    worker.strategy = SimpleNamespace(
        device_mesh=SimpleNamespace(ndim=mesh_ndim),
        all_reduce=lambda metrics, **kw: metrics,
    )
    worker.device_mesh = SimpleNamespace(get_group=lambda name: None)

    step_calls: list[int] = []

    def _fake_micro(experience, microbatch_weight, **kw):
        idx = len(step_calls)
        step_calls.append(idx)
        if fail_on_micro is not None and idx == fail_on_micro:
            raise RuntimeError("boom")
        return {"loss": 1.0, "loss_fn_outputs": [{}]}

    worker._forward_backward_micro = _fake_micro
    return worker, fsdp_inner


def _make_critic_worker(mesh_ndim: int):
    worker = CriticWorkerBase.__new__(CriticWorkerBase)
    worker.cfg = TrainerConfig()
    worker.cfg.micro_train_batch_size_per_gpu = 1
    worker.cfg.max_tokens_per_microbatch = -1
    worker._micro_batches_accumulated = 0
    fsdp_inner = _RecordingFSDPModel()
    # Mirror real FSDPCriticWorkerBase: CriticModel itself is the root FSDPModule while
    # CriticModel.model is the unsharded HF backbone (without set_requires_all_reduce).
    fsdp_inner.model = SimpleNamespace()
    worker.model = fsdp_inner
    worker.strategy = SimpleNamespace(
        device_mesh=SimpleNamespace(ndim=mesh_ndim),
        all_reduce=lambda metrics, **kw: metrics,
    )
    worker._forward_backward_micro = lambda experience, microbatch_weight=None: {"critic_loss": 1.0}
    return worker, fsdp_inner


def test_2d_hsdp_policy_skips_all_reduce_on_non_final_microbatches():
    worker, fsdp_inner = _make_policy_worker(mesh_ndim=2)
    worker.forward_backward(_make_batch(3), loss_fn="cross_entropy", return_per_token_outputs=False)
    # 3 microbatches: False, False, True (+ idempotent True restore in finally).
    assert fsdp_inner.all_reduce_calls[:3] == [False, False, True]
    assert fsdp_inner.all_reduce_calls[-1] is True
    assert fsdp_inner.grad_sync_calls == []


def test_2d_hsdp_policy_restores_all_reduce_on_exception():
    worker, fsdp_inner = _make_policy_worker(mesh_ndim=2, fail_on_micro=1)
    with pytest.raises(RuntimeError, match="boom"):
        worker.forward_backward(_make_batch(3), loss_fn="cross_entropy", return_per_token_outputs=False)
    assert fsdp_inner.all_reduce_calls == [False, False, True]
    assert fsdp_inner.grad_sync_calls == []


def test_1d_zero3_fsdp_never_toggles_all_reduce_or_gradient_sync():
    worker, fsdp_inner = _make_policy_worker(mesh_ndim=1)
    worker.forward_backward(_make_batch(3), loss_fn="cross_entropy", return_per_token_outputs=False)
    assert fsdp_inner.all_reduce_calls == []
    assert fsdp_inner.grad_sync_calls == []


def test_2d_hsdp_single_microbatch_does_not_disable_all_reduce():
    worker, fsdp_inner = _make_policy_worker(mesh_ndim=2)
    worker.forward_backward(_make_batch(1), loss_fn="cross_entropy", return_per_token_outputs=False)
    assert False not in fsdp_inner.all_reduce_calls
    assert fsdp_inner.grad_sync_calls == []


def test_2d_hsdp_critic_skips_all_reduce_on_non_final_microbatches():
    worker_2d, inner_2d = _make_critic_worker(mesh_ndim=2)
    worker_2d.forward_backward(_make_batch(3))
    assert inner_2d.all_reduce_calls[:3] == [False, False, True]
    assert inner_2d.all_reduce_calls[-1] is True
    assert inner_2d.grad_sync_calls == []

    worker_1d, inner_1d = _make_critic_worker(mesh_ndim=1)
    worker_1d.forward_backward(_make_batch(3))
    assert inner_1d.all_reduce_calls == []
    assert inner_1d.grad_sync_calls == []
