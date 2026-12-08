"""CPU unit tests for default training steps fallback in Megatron's optimizer scheduler."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.megatron

try:
    from skyrl.backends.skyrl_train.distributed.megatron import optimizer as megatron_opt
except ModuleNotFoundError as e:
    if not e.name or (e.name != "megatron" and not e.name.startswith("megatron.")):
        raise
    pytest.skip(f"megatron unavailable: {e}", allow_module_level=True)


class _RecordingScheduler:
    """Mimics MCore OptimizerParamScheduler's positive-step assertions without needing a GPU."""

    def __init__(self, optimizer, **kwargs):
        assert kwargs["lr_decay_steps"] > 0
        assert kwargs["wd_incr_steps"] > 0
        self.optimizer = optimizer
        self.kwargs = kwargs


def test_megatron_scheduler_defaults_training_steps_when_none(monkeypatch):
    """Passing `num_training_steps=None` (as SFT does when using `num_epochs` without `num_steps`)
    must fall back to `int(1e9)` rather than forwarding `None` to `OptimizerParamScheduler`."""
    monkeypatch.setattr(megatron_opt, "OptimizerParamScheduler", _RecordingScheduler)

    cfg = SimpleNamespace(
        scheduler="constant_with_warmup",
        num_warmup_steps=10,
        lr_warmup_init=0.0,
        lr=1e-5,
        min_lr=0.0,
        weight_decay=0.01,
    )
    sched_none = megatron_opt.get_megatron_optimizer_param_scheduler(
        optimizer=object(), config=cfg, num_training_steps=None
    )
    assert sched_none.kwargs["lr_decay_steps"] == int(1e9)
    assert sched_none.kwargs["wd_incr_steps"] == int(1e9)
    assert sched_none.kwargs["lr_warmup_steps"] == 10

    cfg_ratio = SimpleNamespace(
        scheduler="constant_with_warmup",
        num_warmup_steps=0,
        lr_warmup_steps=0,
        lr_warmup_steps_ratio=0.1,
        lr_warmup_init=0.0,
        lr=1e-5,
        min_lr=0.0,
        weight_decay=0.0,
    )
    sched_ratio = megatron_opt.get_megatron_optimizer_param_scheduler(
        optimizer=object(), config=cfg_ratio, num_training_steps=None
    )
    assert sched_ratio.kwargs["lr_decay_steps"] == int(1e9)
    assert sched_ratio.kwargs["lr_warmup_steps"] == int(0.1 * int(1e9))

    sched_explicit = megatron_opt.get_megatron_optimizer_param_scheduler(
        optimizer=object(), config=cfg, num_training_steps=250
    )
    assert sched_explicit.kwargs["lr_decay_steps"] == 250
    assert sched_explicit.kwargs["wd_incr_steps"] == 250
