"""
Tests for worker utility functions.

uv run --isolated --extra dev pytest tests/backends/skyrl_train/workers/test_worker_utils.py
"""

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List
from unittest.mock import MagicMock

import pytest
import torch

from skyrl.backends.skyrl_train.workers.worker_utils import (
    all_reduce_metrics,
    reduce_metrics,
)

NAN = float("nan")


class TestReduceMetrics:
    def test_reduce_metrics_max_suffix(self):
        """Keys ending in _max should use max reduction."""
        metrics = {"is_ratio_max": [1.0, 5.0, 3.0]}
        result = reduce_metrics(metrics)
        assert result["is_ratio_max"] == 5.0

    def test_reduce_metrics_min_suffix(self):
        """Keys ending in _min should use min reduction."""
        metrics = {"is_ratio_min": [1.0, 5.0, 3.0]}
        result = reduce_metrics(metrics)
        assert result["is_ratio_min"] == 1.0

    def test_reduce_metrics_mean_default(self):
        """Keys without _max/_min/_loss suffix should use mean reduction."""
        metrics = {"entropy": [1.0, 2.0, 3.0]}
        result = reduce_metrics(metrics)
        assert result["entropy"] == 2.0

    def test_reduce_metrics_loss_default_mean(self):
        """_loss keys default to mean when sum_loss_metrics=False."""
        metrics = {"policy_loss": [1.0, 2.0, 3.0]}
        result = reduce_metrics(metrics)
        assert result["policy_loss"] == 2.0

    def test_reduce_metrics_sum_loss_metrics(self):
        """_loss keys are summed when sum_loss_metrics=True."""
        metrics = {"policy_loss": [1.0, 2.0, 3.0]}
        result = reduce_metrics(metrics, sum_loss_metrics=True)
        assert result["policy_loss"] == 6.0

    def test_reduce_metrics_mixed(self):
        """Test mixed metric types are reduced correctly."""
        metrics = {
            "is_ratio_max": [1.0, 10.0],
            "is_ratio_min": [0.5, 2.0],
            "policy_loss": [1.0, 3.0],
            "entropy": [1.0, 3.0],
        }
        result = reduce_metrics(metrics, sum_loss_metrics=True)
        assert result["is_ratio_max"] == 10.0
        assert result["is_ratio_min"] == 0.5
        assert result["policy_loss"] == 4.0  # sum
        assert result["entropy"] == 2.0  # mean

    def test_reduce_metrics_mtp_loss_is_averaged_not_summed(self):
        """mtp_loss / draft_loss are per-token MEANS, not pre-scaled sums. They must be averaged
        across microbatches even when sum_loss_metrics=True, or a true ~0.5 reads as ~N*0.5."""
        metrics = {
            "policy_loss": [1.0, 3.0],  # pre-scaled -> sum
            "mtp_loss": [0.5, 0.5, 0.5, 0.5],  # mean -> stays 0.5, NOT 2.0
            "draft_loss": [0.6, 0.4],  # mean -> 0.5
        }
        result = reduce_metrics(metrics, sum_loss_metrics=True)
        assert result["policy_loss"] == 4.0  # still summed
        assert result["mtp_loss"] == 0.5  # averaged, not 2.0
        assert result["draft_loss"] == 0.5

    def test_reduce_metrics_single_value(self):
        """Test reduction with single value lists."""
        metrics = {
            "is_ratio_max": [5.0],
            "is_ratio_min": [0.5],
            "policy_loss": [1.5],
        }
        result = reduce_metrics(metrics)
        assert result["is_ratio_max"] == 5.0
        assert result["is_ratio_min"] == 0.5
        assert result["policy_loss"] == 1.5

    def test_reduce_metrics_is_ratio_skips_nan_micro_batches(self):
        """NaN marks a micro-batch without loss tokens: is_ratio_* reductions skip it."""
        result = reduce_metrics(
            {
                "is_ratio_mean": [1.0, float("nan"), 3.0],
                "is_ratio_max": [float("nan"), 2.0, 1.0],
                "is_ratio_min": [float("nan"), 2.0, 0.5],
            }
        )
        assert result == {"is_ratio_mean": 2.0, "is_ratio_max": 2.0, "is_ratio_min": 0.5}

    def test_reduce_metrics_namespaced_is_ratio_skips_nan(self):
        """Workers log loss metrics as `loss_metrics/<name>`; the NaN rule follows the last segment."""
        result = reduce_metrics(
            {
                "loss_metrics/is_ratio_mean": [1.0, NAN, 3.0],
                "loss_metrics/is_ratio_std": [NAN, 0.5],
                "loss_metrics/is_ratio_max": [NAN, 2.0],
                "loss_metrics/is_ratio_min": [0.5, NAN],
                "loss_metrics/policy_loss": [1.0, NAN],
                "policy_loss": [1.0, NAN],
                "grad_norm": [NAN, 1.0],
            },
            sum_loss_metrics=True,
        )
        assert result["loss_metrics/is_ratio_mean"] == 2.0
        assert result["loss_metrics/is_ratio_std"] == 0.5
        assert result["loss_metrics/is_ratio_max"] == 2.0
        assert result["loss_metrics/is_ratio_min"] == 0.5
        for key in ("loss_metrics/policy_loss", "policy_loss", "grad_norm"):
            assert math.isnan(result[key]), key

    def test_reduce_metrics_is_ratio_all_nan_is_nan(self):
        result = reduce_metrics({"is_ratio_mean": [float("nan")] * 2, "is_ratio_max": [float("nan")]})
        assert math.isnan(result["is_ratio_mean"]) and math.isnan(result["is_ratio_max"])

    @pytest.mark.parametrize("key", ["policy_loss", "final_loss", "grad_norm", "policy_entropy", "policy_kl"])
    def test_reduce_metrics_numerical_nan_propagates(self, key):
        """A NaN in any metric outside NAN_SKIP_PREFIXES is a numerical failure and must reach the logs."""
        for sum_loss_metrics in (False, True):
            result = reduce_metrics({key: [1.0, float("nan"), 3.0]}, sum_loss_metrics=sum_loss_metrics)
            assert math.isnan(result[key])

    def test_reduce_metrics_finite_values_unchanged(self):
        values = [0.1, 0.2, 0.7, 1e-8, 3.3]
        result = reduce_metrics({"is_ratio_mean": values, "entropy": values})
        assert result["is_ratio_mean"] == sum(values) / len(values)
        assert result["entropy"] == sum(values) / len(values)

    def test_reduce_metrics_empty_raises(self):
        """Test that empty list raises assertion error."""
        metrics = {"policy_loss": []}
        with pytest.raises(AssertionError, match="No metrics for key"):
            reduce_metrics(metrics)


class TestAllReduceMetrics:
    @pytest.mark.parametrize("sum_loss_metrics", [True, False])
    def test_all_reduce_metrics_separates_by_suffix(self, sum_loss_metrics):
        """Verify metrics are correctly separated by suffix and reduced with correct ops."""
        strategy = MagicMock()

        # Mock all_reduce to return the input dict unchanged but track calls
        def mock_all_reduce(d, op, group=None):
            return {k: v for k, v in d.items()}

        strategy.all_reduce.side_effect = mock_all_reduce

        metrics = {
            "is_ratio_max": 10.0,
            "is_ratio_min": 0.1,
            "policy_loss": 1.5,
            "entropy": 0.5,
        }

        _ = all_reduce_metrics(metrics, strategy, sum_loss_metrics=sum_loss_metrics)

        # Verify all_reduce was called 4 times
        assert strategy.all_reduce.call_count == 4

        # Check that the correct ops were used
        calls = strategy.all_reduce.call_args_list

        # Find which call used which op
        ops_and_keys = []
        for call in calls:
            args, kwargs = call
            data_dict = args[0]
            op = kwargs.get("op") if kwargs else args[1]
            ops_and_keys.append((op, set(data_dict.keys())))

        # Verify mean metrics (entropy)
        mean_call = [c for c in ops_and_keys if c[0] == "mean"][0]
        if sum_loss_metrics:
            assert mean_call[1] == {"entropy"}
        else:
            assert mean_call[1] == {"entropy", "policy_loss"}

        # Verify sum metrics (explicit sum_keys)
        sum_call = [c for c in ops_and_keys if c[0] == "sum"][0]
        if sum_loss_metrics:
            assert sum_call[1] == {"policy_loss"}
        else:
            assert sum_call[1] == set()

        # Verify min metrics
        min_call = [c for c in ops_and_keys if c[0] == "min"][0]
        assert min_call[1] == {"is_ratio_min"}

        # Verify max metrics
        max_call = [c for c in ops_and_keys if c[0] == "max"][0]
        assert max_call[1] == {"is_ratio_max"}

    def test_all_reduce_metrics_average_loss_metrics(self):
        """Verify _loss keys are averaged when sum_loss_metrics=False."""
        strategy = MagicMock()

        # Mock all_reduce to return the input dict unchanged but track calls
        def mock_all_reduce(d, op, group=None):
            return {k: v for k, v in d.items()}

        strategy.all_reduce.side_effect = mock_all_reduce

        metrics = {"critic_loss": 1.5, "entropy": 0.5}
        _ = all_reduce_metrics(metrics, strategy, sum_loss_metrics=False)

        # Both should be mean-reduced (critic_loss is NOT summed without the flag)
        ops_and_keys = []
        for args, kwargs in strategy.all_reduce.call_args_list:
            data_dict = args[0]
            op = kwargs["op"]
            if data_dict:
                ops_and_keys.append((op, set(data_dict.keys())))

        mean_call = [c for c in ops_and_keys if c[0] == "mean"][0]
        assert mean_call[1] == {"critic_loss", "entropy"}

    def test_all_reduce_metrics_returns_merged_results(self):
        """Verify results from all reductions are merged correctly."""
        strategy = MagicMock()

        # Mock all_reduce to modify values based on op
        def mock_all_reduce(d, op, group=None):
            if op == "mean":
                return {k: v * 2 for k, v in d.items()}  # Double for mean
            elif op == "sum":
                return {k: v * 4 for k, v in d.items()}  # Quadruple for sum
            elif op == "min":
                return {k: v / 2 for k, v in d.items()}  # Halve for min
            elif op == "max":
                return {k: v * 3 for k, v in d.items()}  # Triple for max
            return d

        strategy.all_reduce.side_effect = mock_all_reduce

        metrics = {
            "is_ratio_max": 10.0,
            "is_ratio_min": 0.1,
            "policy_loss": 1.5,
            "entropy": 0.5,
        }

        result = all_reduce_metrics(metrics, strategy, sum_loss_metrics=True)

        # Check all keys are present
        assert "is_ratio_max" in result
        assert "is_ratio_min" in result
        assert "policy_loss" in result
        assert "entropy" in result

        # Check values were transformed correctly
        assert result["is_ratio_max"] == 30.0  # 10.0 * 3 (max op)
        assert result["is_ratio_min"] == 0.05  # 0.1 / 2 (min op)
        assert result["policy_loss"] == 6.0  # sum op
        assert result["entropy"] == 1.0  # 0.5 * 2 (mean op)


class _ThreadRanks:
    """Simulates ``world_size`` DP ranks, one thread each, with the arithmetic of
    ``DistributedStrategy.all_reduce`` (float32; mean = divide by world size, then sum in rank order)."""

    def __init__(self, world_size: int):
        self.world_size = world_size
        self._barrier = threading.Barrier(world_size)
        self._slots: Dict[int, torch.Tensor] = {}

    def strategy(self, rank: int) -> "_RankStrategy":
        return _RankStrategy(self, rank)

    def all_reduce(self, data, op, rank):
        if isinstance(data, dict):
            return {k: self.all_reduce(v, op, rank) for k, v in data.items()}
        is_tensor = isinstance(data, torch.Tensor)
        local = data.clone() if is_tensor else torch.Tensor([data])
        if op == "mean":
            local /= self.world_size
        self._slots[rank] = local
        self._barrier.wait()
        stacked = torch.stack([self._slots[r] for r in range(self.world_size)])
        self._barrier.wait()
        if op in ("mean", "sum"):
            out = stacked[0].clone()
            for row in stacked[1:]:
                out += row
        elif op == "max":
            out = stacked.max(dim=0).values
        else:
            out = stacked.min(dim=0).values
        return out if is_tensor else out.item()


class _RankStrategy:
    def __init__(self, ranks: _ThreadRanks, rank: int):
        self.world_size = ranks.world_size
        self._ranks = ranks
        self._rank = rank

    def all_reduce(self, data, op="mean", group=None):
        return self._ranks.all_reduce(data, op, self._rank)


def _run_on_ranks(fn, per_rank: List) -> List:
    ranks = _ThreadRanks(len(per_rank))
    with ThreadPoolExecutor(len(per_rank)) as pool:
        futures = [pool.submit(fn, item, ranks.strategy(r)) for r, item in enumerate(per_rank)]
        return [f.result(timeout=30) for f in futures]


def _all_reduce_over_ranks(per_rank: List[Dict[str, float]], sum_loss_metrics: bool = False) -> List[Dict]:
    return _run_on_ranks(lambda m, s: all_reduce_metrics(m, s, sum_loss_metrics=sum_loss_metrics), per_rank)


class TestAllReduceMetricsNaN:
    def test_is_ratio_mean_skips_ranks_without_data(self):
        per_rank = [{"is_ratio_mean": 1.0}, {"is_ratio_mean": NAN}, {"is_ratio_mean": 4.0}]
        for r in _all_reduce_over_ranks(per_rank):
            assert r["is_ratio_mean"] == pytest.approx(2.5)

    def test_is_ratio_all_ranks_without_data_is_nan(self):
        per_rank = [{"is_ratio_mean": NAN, "is_ratio_max": NAN, "is_ratio_min": NAN}] * 2
        for r in _all_reduce_over_ranks(per_rank):
            assert math.isnan(r["is_ratio_mean"]) and math.isnan(r["is_ratio_max"]) and math.isnan(r["is_ratio_min"])

    def test_is_ratio_max_min_skip_ranks_without_data(self):
        per_rank = [
            {"is_ratio_max": NAN, "is_ratio_min": NAN},
            {"is_ratio_max": 3.0, "is_ratio_min": 0.25},
            {"is_ratio_max": 1.0, "is_ratio_min": 2.0},
        ]
        for r in _all_reduce_over_ranks(per_rank):
            assert r["is_ratio_max"] == 3.0 and r["is_ratio_min"] == 0.25

    def test_namespaced_is_ratio_skips_ranks_but_other_nan_propagates(self):
        keys = ["loss_metrics/is_ratio_" + s for s in ("mean", "std", "max", "min")]
        per_rank = [
            {**dict.fromkeys(keys, NAN), "loss_metrics/policy_loss": NAN, "policy_loss": 1.0, "grad_norm": 1.0},
            {**dict.fromkeys(keys, 2.0), "loss_metrics/policy_loss": 1.0, "policy_loss": NAN, "grad_norm": NAN},
            {**dict.fromkeys(keys, 4.0), "loss_metrics/policy_loss": 1.0, "policy_loss": 1.0, "grad_norm": 1.0},
        ]
        for r in _all_reduce_over_ranks(per_rank, sum_loss_metrics=True):
            assert r["loss_metrics/is_ratio_mean"] == pytest.approx(3.0)
            assert r["loss_metrics/is_ratio_std"] == pytest.approx(3.0)
            assert r["loss_metrics/is_ratio_max"] == 4.0
            assert r["loss_metrics/is_ratio_min"] == 2.0
            for key in ("loss_metrics/policy_loss", "policy_loss", "grad_norm"):
                assert math.isnan(r[key]), key

    @pytest.mark.parametrize("key", ["policy_loss", "grad_norm", "policy_entropy", "policy_kl", "x_max", "x_min"])
    def test_numerical_nan_on_one_rank_propagates(self, key):
        """A NaN on one rank in a metric outside NAN_SKIP_PREFIXES must not be averaged away."""
        per_rank = [{key: 1.0}, {key: NAN}, {key: 2.0}]
        for sum_loss_metrics in (False, True):
            for r in _all_reduce_over_ranks(per_rank, sum_loss_metrics=sum_loss_metrics):
                assert math.isnan(r[key])

    def test_finite_values_bit_identical_to_plain_all_reduce(self):
        """With every rank finite, each metric is exactly the strategy's plain all-reduce."""
        per_rank = [
            {"is_ratio_mean": 0.1, "entropy": 0.3, "policy_loss": 0.3, "is_ratio_max": 1.5, "is_ratio_min": -2.0},
            {"is_ratio_mean": 0.2, "entropy": 0.7, "policy_loss": 0.7, "is_ratio_max": 2.5, "is_ratio_min": -1.0},
            {"is_ratio_mean": 0.7, "entropy": 1e-3, "policy_loss": 1e-3, "is_ratio_max": 0.5, "is_ratio_min": 4.0},
        ]
        results = _all_reduce_over_ranks(per_rank, sum_loss_metrics=True)
        ops = {
            "is_ratio_mean": "mean",
            "entropy": "mean",
            "policy_loss": "sum",
            "is_ratio_max": "max",
            "is_ratio_min": "min",
        }
        for key, op in ops.items():
            plain = _run_on_ranks(lambda m, s, key=key, op=op: s.all_reduce(m[key], op=op), per_rank)
            assert [r[key] for r in results] == plain, key

    def test_world_size_is_read_only_with_nan_skipping_mean_metrics(self):
        strategy = MagicMock()
        strategy.all_reduce.side_effect = lambda d, op, group=None: dict(d)
        del strategy.world_size
        result = all_reduce_metrics({"entropy": 0.5, "is_ratio_max": 1.0}, strategy)
        assert result == {"entropy": 0.5, "is_ratio_max": 1.0}

        strategy = MagicMock()
        strategy.all_reduce.side_effect = lambda d, op, group=None: dict(d)
        strategy.world_size = 1
        assert all_reduce_metrics({"is_ratio_mean": 0.5}, strategy) == {"is_ratio_mean": 0.5}
