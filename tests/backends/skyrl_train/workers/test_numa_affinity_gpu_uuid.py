"""Unit tests verifying DistributedTorchRayActor._set_numa_affinity accepts GPU UUIDs."""

from __future__ import annotations

import pytest

from skyrl.backends.skyrl_train.workers import worker as worker_mod
from skyrl.backends.skyrl_train.workers.worker import DistributedTorchRayActor

UUID_ENV_CASES = [
    pytest.param("GPU-00000000-0000-0000-0000-000000000000", 0, id="single-uuid"),
    pytest.param(
        "GPU-00000000-0000-0000-0000-000000000000,GPU-11111111-1111-1111-1111-111111111111",
        0,
        id="multi-uuid-rank0",
    ),
    pytest.param(
        "GPU-00000000-0000-0000-0000-000000000000,GPU-11111111-1111-1111-1111-111111111111",
        1,
        id="multi-uuid-rank1",
    ),
    pytest.param("MIG-GPU-00000000-0000-0000-0000-000000000000/1/0", 0, id="mig-uuid"),
    pytest.param("", 0, id="empty-env"),
    pytest.param("GPU-00000000-0000-0000-0000-000000000000", 7, id="out-of-range-rank"),
]


@pytest.fixture(scope="session", autouse=True)
def ray_init():
    # These tests invoke _set_numa_affinity directly without Ray actors.
    yield


@pytest.mark.parametrize(("cuda_visible_devices", "rank"), UUID_ENV_CASES)
def test_set_numa_affinity_accepts_gpu_uuid_when_already_set(monkeypatch, cuda_visible_devices, rank):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", cuda_visible_devices)
    monkeypatch.setattr(worker_mod, "_SET_AFFINITY", True)

    actor = DistributedTorchRayActor.__new__(DistributedTorchRayActor)
    assert actor._set_numa_affinity(rank) is None


@pytest.mark.parametrize(("cuda_visible_devices", "rank"), UUID_ENV_CASES)
def test_set_numa_affinity_accepts_gpu_uuid_without_libnuma(monkeypatch, cuda_visible_devices, rank):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", cuda_visible_devices)
    monkeypatch.setattr(worker_mod, "_SET_AFFINITY", False)

    def _missing_libnuma(_name):
        raise OSError("libnuma unavailable in unit test")

    monkeypatch.setattr(worker_mod, "CDLL", _missing_libnuma)

    actor = DistributedTorchRayActor.__new__(DistributedTorchRayActor)
    actor._local_rank = rank
    assert actor._set_numa_affinity(rank) is None
    assert worker_mod._SET_AFFINITY is True
