"""
Tests for prompt-based mini-batching.

uv run --isolated --extra dev pytest tests/train/test_prompt_mini_batch.py -v
"""

from typing import List, Tuple
from unittest.mock import patch

import pytest
import torch

from skyrl.backends.skyrl_train.distributed.dispatch import MeshDispatch
from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch
from skyrl.train.dataset.preprocess import (
    compute_prompt_boundaries,
    compute_prompt_mini_batch_boundaries,
    compute_trajectory_boundaries,
    slice_trajectory_boundaries,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_uids_stepwise(
    prompts: List[Tuple[str, int, List[int]]],
) -> List[str]:
    """Build uid list for a step-wise batch.

    Args:
        prompts: List of (instance_id, spp, turns_per_sample) tuples.
            ``turns_per_sample`` is a list of length ``spp`` giving
            the number of turns for each trajectory of that prompt.

    Returns:
        Flat uid list — same uid for all sequences of the same prompt.
    """
    uids: List[str] = []
    for instance_id, _, turns_list in prompts:
        for num_turns in turns_list:
            for _ in range(num_turns):
                uids.append(instance_id)
    return uids


def _make_uids_fixed(train_batch_size: int, spp: int) -> List[str]:
    """Build uid list for a non-step-wise batch (fixed spp per prompt).

    spp: samples per prompt.

    Example:
    train_batch_size = 4, spp = 2
    uids = ["p0", "p0", "p1", "p1", "p2", "p2", "p3", "p3"]
    """
    return [f"p{i}" for i in range(train_batch_size) for _ in range(spp)]


def _make_batch(num_sequences: int, seq_len: int = 8) -> TrainingInputBatch:
    """Create a minimal TrainingInputBatch with the given number of sequences."""
    batch = TrainingInputBatch(
        {
            "sequences": torch.randint(0, 100, (num_sequences, seq_len)),
            "attention_mask": torch.ones(num_sequences, seq_len, dtype=torch.long),
            "response_mask": torch.ones(num_sequences, seq_len, dtype=torch.long),
            "advantages": torch.randn(num_sequences, seq_len),
            "loss_mask": torch.ones(num_sequences, seq_len, dtype=torch.float),
        }
    )
    batch.metadata = {
        "is_last_step": [False] * num_sequences,
    }
    return batch


# ---------------------------------------------------------------------------
# Tests for compute_prompt_mini_batch_boundaries
# ---------------------------------------------------------------------------


class TestComputePromptBoundaries:
    def test_nonstepwise(self):
        uids = ["p0", "p0", "p1", "p1", "p2", "p2"]
        assert compute_prompt_boundaries(uids) == [(0, 2), (2, 4), (4, 6)]

    def test_variable_group_sizes(self):
        uids = ["p0", "p0", "p0", "p1", "p2", "p2"]
        assert compute_prompt_boundaries(uids) == [(0, 3), (3, 4), (4, 6)]

    def test_empty(self):
        assert compute_prompt_boundaries([]) == []

    def test_noncontiguous_uids_raise(self):
        uids = ["p0", "p0", "p1", "p0"]
        with pytest.raises(AssertionError, match="uid 'p0' appears in non-contiguous positions at index 3."):
            compute_prompt_boundaries(uids)


class TestComputeTrajectoryBoundaries:
    def test_stepwise(self):
        is_last_step = [False, False, True, True, False, True]
        assert compute_trajectory_boundaries(is_last_step, 6) == [(0, 3), (3, 4), (4, 6)]

    def test_none_is_one_row_per_trajectory(self):
        assert compute_trajectory_boundaries(None, 3) == [(0, 1), (1, 2), (2, 3)]

    def test_empty(self):
        assert compute_trajectory_boundaries([], 0) == []
        assert compute_trajectory_boundaries(None, 0) == []

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="is_last_step has 2 entries for a batch of 3 rows"):
            compute_trajectory_boundaries([False, True], 3)

    def test_unterminated_last_trajectory_raises(self):
        with pytest.raises(ValueError, match="last row must end a trajectory"):
            compute_trajectory_boundaries([True, False, False], 3)


class TestSliceTrajectoryBoundaries:
    def test_rebases_trajectories_of_each_mini_batch(self):
        boundaries = [(0, 3), (3, 4), (4, 6), (6, 9)]
        assert slice_trajectory_boundaries(boundaries, 0, 4) == [(0, 3), (3, 4)]
        assert slice_trajectory_boundaries(boundaries, 4, 9) == [(0, 2), (2, 5)]

    @pytest.mark.parametrize("start, end", [(0, 2), (2, 6), (1, 4), (4, 10)])
    def test_trajectory_crossing_mini_batch_edge_raises(self, start, end):
        boundaries = [(0, 3), (3, 4), (4, 6), (6, 9)]
        with pytest.raises(ValueError, match="must tile the mini-batch"):
            slice_trajectory_boundaries(boundaries, start, end)

    def test_empty_trajectory_raises(self):
        with pytest.raises(ValueError, match="must tile the mini-batch"):
            slice_trajectory_boundaries([(0, 0), (0, 2)], 0, 2)


class TestComputePromptMiniBatchBoundaries:
    def test_nonstepwise_training(self):
        """Test non-stepwise training with different mini batch sizes.

        For non-stepwise training, len(uids) % mini_batch_size should be 0.
        """
        train_batch_size = 4
        spp = 2
        is_stepwise = False
        uids = ["p0", "p0", "p1", "p1", "p2", "p2", "p3", "p3"]

        for mini_batch_size, expected_boundaries in [
            (1, [(0, 2), (2, 4), (4, 6), (6, 8)]),
            (2, [(0, 4), (4, 8)]),
            (4, [(0, 8)]),
        ]:
            boundaries = compute_prompt_mini_batch_boundaries(uids, mini_batch_size, train_batch_size, is_stepwise, spp)
            assert boundaries == expected_boundaries

    def test_noncontiguous_uids_raise(self):
        """Non-contiguous uids should raise an assertion error."""
        train_batch_size = 4
        spp = 2
        is_stepwise = False
        uids = ["p0", "p0", "p1", "p0", "p2", "p2", "p3"]
        with pytest.raises(AssertionError, match="uid 'p0' appears in non-contiguous positions at index 3."):
            compute_prompt_mini_batch_boundaries(uids, 2, train_batch_size, is_stepwise, spp)

    def test_train_batch_size_not_equal_unique_uids_raise(self):
        """When the number of prompts is not equal to the train batch size, raise an assertion error."""
        is_stepwise = False
        train_batch_size = 4
        spp = 2
        mini_batch_size = 2
        uids = ["p0", "p0", "p1", "p1", "p2", "p2"]
        with pytest.raises(AssertionError):
            compute_prompt_mini_batch_boundaries(uids, mini_batch_size, train_batch_size, is_stepwise, spp)

    def test_stepwise_training(self):
        """Step-wise: prompts have variable numbers of turns."""
        # Test 1: Each trajectory can have 1-4 turns, train_batch_size = 4, spp = 2.
        mini_batch_size = 2
        train_batch_size = 4
        spp = 2
        is_stepwise = True
        uids = _make_uids_stepwise(
            [
                ("p0", 2, [3, 2]),  # 5 seqs with a 3-turn trajectory and a 2-turn trajectory
                ("p1", 2, [1, 4]),  # 5 seqs
                ("p2", 2, [2, 1]),  # 3 seqs
                ("p3", 2, [1, 1]),  # 2 seqs
            ]
        )
        assert uids == ["p0", "p0", "p0", "p0", "p0", "p1", "p1", "p1", "p1", "p1", "p2", "p2", "p2", "p3", "p3"]
        assert len(uids) == 15
        assert [(0, 10), (10, 15)] == compute_prompt_mini_batch_boundaries(
            uids, mini_batch_size, train_batch_size, is_stepwise, spp
        )

        # Test 2: Each mini batch only has 1 prompt.
        mini_batch_size = 1
        train_batch_size = 2
        spp = 3
        is_stepwise = True
        uids = _make_uids_stepwise(
            [
                ("p0", 3, [2, 1, 3]),  # 6 seqs
                ("p1", 3, [1, 1, 1]),  # 3 seqs
            ]
        )
        assert [(0, 6), (6, 9)] == compute_prompt_mini_batch_boundaries(
            uids, mini_batch_size, train_batch_size, is_stepwise, spp
        )

    @pytest.mark.parametrize(
        "train_batch_size, spp, mini_batch_size",
        [
            (8, 4, 4),
            (256, 5, 128),
            (16, 1, 4),
            (32, 8, 32),
            (128, 5, 64),
        ],
    )
    def test_non_stepwise_boundaries_are_uniform(self, train_batch_size, spp, mini_batch_size):
        """
        For non-step-wise, every boundary must be [i*mb_size, (i+1)*mb_size). We run various
        parametrization to make sure the assertion in `compute_prompt_mini_batch_boundaries()` passes.
        """
        is_stepwise = False
        uids = _make_uids_fixed(train_batch_size, spp)
        compute_prompt_mini_batch_boundaries(uids, mini_batch_size, train_batch_size, is_stepwise, spp)

    def test_same_step_count_as_non_stepwise(self):
        """Step-wise and non-step-wise produce the same number of mini-batches."""
        train_batch_size = 256
        policy_mini_batch_size = 128
        n_samples = 5

        # Non-step-wise
        non_stepwise_uids = _make_uids_fixed(train_batch_size, n_samples)
        non_stepwise_bounds = compute_prompt_mini_batch_boundaries(
            non_stepwise_uids,
            mini_batch_size=policy_mini_batch_size,
            train_batch_size=train_batch_size,
            is_stepwise=False,
            n_samples_per_prompt=n_samples,
        )

        # Step-wise with variable turns
        prompts = []
        for i in range(train_batch_size):
            turns = [1 + (i * j) % 4 for j in range(n_samples)]
            prompts.append((f"p{i}", n_samples, turns))
        stepwise_uids = _make_uids_stepwise(prompts)
        stepwise_bounds = compute_prompt_mini_batch_boundaries(
            stepwise_uids,
            mini_batch_size=policy_mini_batch_size,
            train_batch_size=train_batch_size,
            is_stepwise=True,
            n_samples_per_prompt=n_samples,
        )

        assert len(stepwise_bounds) == len(non_stepwise_bounds) == 2

        # Non-step-wise boundaries should be uniform
        assert non_stepwise_bounds == [(0, 640), (640, 1280)]


# ---------------------------------------------------------------------------
# Tests for MeshDispatch.stage_chunks
# ---------------------------------------------------------------------------


class TestStageChunksVariable:
    def test_uniform_minibatches_dp1(self):
        """All mini-batches same size, dp_size=1 => no padding needed."""
        batch = _make_batch(10)
        boundaries = [(0, 5), (5, 10)]

        with patch("skyrl.backends.skyrl_train.distributed.dispatch.ray") as mock_ray:
            chunks_put = []
            mock_ray.put.side_effect = lambda x: (chunks_put.append(x), len(chunks_put) - 1)[1]
            all_chunk_refs = MeshDispatch.stage_chunks(dp_size=1, data=batch, mini_batch_boundaries=boundaries)

        # 2 mini batches, each with 1 chunk for the single DP rank
        assert len(all_chunk_refs) == 2
        assert len(all_chunk_refs[0]) == 1
        assert len(all_chunk_refs[1]) == 1

        # No padding — chunks should exactly match original batch slices.
        assert torch.equal(chunks_put[0]["sequences"], batch["sequences"][:5])
        assert torch.equal(chunks_put[1]["sequences"], batch["sequences"][5:10])

    def test_variable_minibatches_dp2_padding(self):
        """Variable sizes with dp_size=2 => odd-sized mini-batches get padded."""
        batch = _make_batch(7)
        boundaries = [(0, 3), (3, 7)]

        with patch("skyrl.backends.skyrl_train.distributed.dispatch.ray") as mock_ray:
            # chunks_put is the physical things being put. `all_chunk_refs` is the dummy references, here is just
            # a list of indices for each chunk.
            chunks_put = []
            mock_ray.put.side_effect = lambda x: (chunks_put.append(x), len(chunks_put) - 1)[1]
            all_chunk_refs = MeshDispatch.stage_chunks(dp_size=2, data=batch, mini_batch_boundaries=boundaries)

        # 2 mini batches, one size 3, one size 4. With dp_size=2, first mini batch pads to 4, gets 2 chunks. Second mini batch gets 2 chunks.
        assert len(all_chunk_refs) == 2
        assert len(all_chunk_refs[0]) == 2  # 3->4, split into 2
        assert len(all_chunk_refs[1]) == 2  # 4, split into 2
        assert len(chunks_put) == 4  # put got called 4 times.
        assert all(len(chunk) == 2 for chunk in chunks_put)  # each chunk is size 2

        # Reconstruct each mini-batch from its chunks and verify against original batch.
        # Mini-batch 0 chunk 1: batch[0:2]. Loss mask should be the same.
        assert torch.equal(chunks_put[0]["sequences"], batch["sequences"][:2])
        assert torch.equal(chunks_put[0]["loss_mask"], batch["loss_mask"][:2])

        # Mini-batch 0 chunk 2: batch[2:3] padded to 2 (row 0 cloned as padding). Loss mask second row should be zero.
        expected_mb0_chunk2 = torch.cat([batch["sequences"][2:3], batch["sequences"][0:1]], dim=0)
        assert torch.equal(chunks_put[1]["sequences"], expected_mb0_chunk2)
        assert torch.equal(chunks_put[1]["loss_mask"][0], batch["loss_mask"][2])
        assert torch.all(chunks_put[1]["loss_mask"][1] == 0)

        # Mini-batch 1 chunk 1 and 2: batch[3:7], no padding needed (already divisible by 2). Should be identical to original batch.
        assert torch.equal(chunks_put[2]["sequences"], batch["sequences"][3:5])
        assert torch.equal(chunks_put[3]["sequences"], batch["sequences"][5:7])
        assert torch.equal(chunks_put[2]["loss_mask"], batch["loss_mask"][3:5])
        assert torch.equal(chunks_put[3]["loss_mask"], batch["loss_mask"][5:7])

    def test_dp_size_4_heavy_padding(self):
        """dp_size=4, mini-batch of 5 => padded to 8."""
        batch = _make_batch(5)
        boundaries = [(0, 5)]

        with patch("skyrl.backends.skyrl_train.distributed.dispatch.ray") as mock_ray:
            chunks_put = []
            mock_ray.put.side_effect = lambda x: (chunks_put.append(x), len(chunks_put) - 1)[1]
            all_chunk_refs = MeshDispatch.stage_chunks(dp_size=4, data=batch, mini_batch_boundaries=boundaries)

        assert len(all_chunk_refs) == 1
        assert len(all_chunk_refs[0]) == 4
        for chunk in chunks_put:
            assert len(chunk) == 2

        # Reconstruct: batch[0:5] padded to 8 (3 padding rows, all clones of row 0).
        mb = torch.cat([c["sequences"] for c in chunks_put], dim=0)
        assert torch.equal(mb[:5], batch["sequences"])  # original rows preserved
        for i in range(5, 8):
            assert torch.equal(mb[i], batch["sequences"][0])  # padding is row 0

        # Loss mask: padding rows should be zero.
        mb_loss = torch.cat([c["loss_mask"] for c in chunks_put], dim=0)
        assert torch.equal(mb_loss[:5], batch["loss_mask"][:5])
        assert torch.all(mb_loss[5:] == 0)


class TestExecuteForwardPassMinibatchPadding:
    """Verify per-minibatch forward strips DP pad rows and preserves alignment."""

    @staticmethod
    def _make_trainer(dispatch):
        import types
        from skyrl.train.trainer import RayPPOTrainer

        trainer = object.__new__(RayPPOTrainer)
        trainer.cfg = types.SimpleNamespace(
            trainer=types.SimpleNamespace(recompute_old_logprobs_per_minibatch=True)
        )
        trainer.dispatch = dispatch
        return trainer

    @staticmethod
    def _make_real_worker_dispatch(dp_size: int, dp_balance_tokens: bool, stored_chunks: list, value_fn):
        """Build a real WorkerDispatch wired to MeshDispatch.stage_chunks and WorkerOutput.cat."""
        import types
        from skyrl.backends.skyrl_train.distributed.dispatch import ActorInfo, MeshRank, WorkerOutput
        from skyrl.backends.skyrl_train.workers.worker_dispatch import WorkerDispatch

        dispatch = object.__new__(WorkerDispatch)
        dispatch.cfg = types.SimpleNamespace(trainer=types.SimpleNamespace(balance_dp_tokens=dp_balance_tokens))
        actor_infos = [
            ActorInfo(handle=types.SimpleNamespace(dp=i), rank=MeshRank(dp=i, sp=0, tp=0, pp=0, world_size=dp_size, dp_size=dp_size, pp_size=1))
            for i in range(dp_size)
        ]
        dispatch._actor_groups = {"policy": types.SimpleNamespace(actor_infos=actor_infos), "critic": types.SimpleNamespace(actor_infos=actor_infos)}
        dispatch._ensure_on_gpu = lambda *a, **k: None
        dispatch.ensure_active_adapter = lambda *a, **k: None

        def _dispatch_from_staged(infos, method, chunk_refs, **kwargs):
            return [value_fn(stored_chunks[chunk_refs[ai.rank.dp]], ai.rank.dp) for ai in infos]

        return dispatch, _dispatch_from_staged, WorkerOutput

    @pytest.mark.parametrize("dp_balance_tokens", [False, True])
    def test_non_divisible_minibatches_stay_aligned_with_tail_pad(self, dp_balance_tokens):
        """Real WorkerDispatch.stage_data + forward_from_staged + WorkerOutput.cat stay aligned."""
        from skyrl.backends.skyrl_train.training_batch import pad_training_input_batch

        # 23 real step-wise samples split into 4 non-DP-divisible mini-batches [5, 6, 5, 7],
        # plus 1 batch-tail DP pad row (23 -> 24, matching convert_to_training_input).
        n_real, dp_size, resp_len = 23, 4, 3
        boundaries = [(0, 5), (5, 11), (11, 16), (16, 23)]
        real_lp = torch.arange(n_real * resp_len, dtype=torch.float32).reshape(n_real, resp_len)
        attn = torch.zeros((n_real, 8), dtype=torch.long)
        for i in range(n_real):
            attn[i, : (i % 6) + 2] = 1
        batch = TrainingInputBatch(
            {
                "sequences": torch.arange(n_real * 8, dtype=torch.long).reshape(n_real, 8),
                "attention_mask": attn,
                "rollout_logprobs": real_lp,
                "loss_mask": torch.ones((n_real, resp_len), dtype=torch.float32),
            }
        )
        batch = pad_training_input_batch(batch, (-n_real) % dp_size)
        assert len(batch) == 24
        assert batch.metadata["pad_size"] == 1

        stored_chunks = []
        dispatch, fake_dispatch_from_staged, WorkerOutput = self._make_real_worker_dispatch(
            dp_size=dp_size,
            dp_balance_tokens=dp_balance_tokens,
            stored_chunks=stored_chunks,
            value_fn=lambda chunk, _dp: WorkerOutput(
                loss_fn_outputs=[{"logprobs": row.tolist()} for row in chunk["rollout_logprobs"]],
                metrics={},
            ),
        )
        trainer = self._make_trainer(dispatch)

        with (
            patch("skyrl.backends.skyrl_train.distributed.dispatch.ray") as mock_ray,
            patch.object(MeshDispatch, "dispatch_from_staged", side_effect=fake_dispatch_from_staged),
            patch("skyrl.backends.skyrl_train.workers.worker_dispatch.deadline.ray_get", side_effect=lambda refs, *a, **k: refs),
        ):
            mock_ray.put.side_effect = lambda x: (stored_chunks.append(x), len(stored_chunks) - 1)[1]
            action_lp = trainer._execute_forward_pass("policy", batch, key="logprobs", mini_batch_boundaries=boundaries)

        assert action_lp.shape == (len(batch), resp_len)
        batch["action_log_probs"] = action_lp
        active = batch["loss_mask"] > 0
        assert torch.equal(batch["action_log_probs"][active], batch["rollout_logprobs"][active])
        # Tail DP pad row clones row 0, matching pad_training_input_batch and full-batch forward.
        assert torch.equal(action_lp[n_real:], action_lp[[0]])

    def test_non_divisible_minibatches_divisible_total_no_tail_pad(self):
        """Stripping still aligns when individual mini-batches are padded but total is DP-divisible."""
        n_real, dp_size, resp_len = 24, 4, 2
        boundaries = [(0, 5), (5, 11), (11, 16), (16, 24)]
        expected_vals = torch.arange(n_real * resp_len, dtype=torch.float32).reshape(n_real, resp_len)
        batch = TrainingInputBatch(
            {
                "sequences": torch.zeros((n_real, 4), dtype=torch.long),
                "rollout_logprobs": expected_vals,
                "loss_mask": torch.ones((n_real, resp_len), dtype=torch.float32),
            }
        )
        batch.metadata = {"pad_size": 0}

        stored_chunks = []
        dispatch, fake_dispatch_from_staged, WorkerOutput = self._make_real_worker_dispatch(
            dp_size=dp_size,
            dp_balance_tokens=False,
            stored_chunks=stored_chunks,
            value_fn=lambda chunk, _dp: WorkerOutput(
                loss_fn_outputs=[{"values": row.tolist()} for row in chunk["rollout_logprobs"]],
                metrics={},
            ),
        )
        trainer = self._make_trainer(dispatch)

        with (
            patch("skyrl.backends.skyrl_train.distributed.dispatch.ray") as mock_ray,
            patch.object(MeshDispatch, "dispatch_from_staged", side_effect=fake_dispatch_from_staged),
            patch("skyrl.backends.skyrl_train.workers.worker_dispatch.deadline.ray_get", side_effect=lambda refs, *a, **k: refs),
        ):
            mock_ray.put.side_effect = lambda x: (stored_chunks.append(x), len(stored_chunks) - 1)[1]
            values = trainer._execute_forward_pass("critic", batch, key="values", mini_batch_boundaries=boundaries)

        assert values.shape == (n_real, resp_len)
        assert torch.equal(values, expected_vals)

    def test_variable_length_outputs_across_minibatches_with_tail_pad(self):
        """Tail padding inherits the uniform max response width and clones row 0."""
        from skyrl.backends.skyrl_train.distributed.dispatch import WorkerOutput

        boundaries = [(0, 2), (2, 5)]
        rows_per_sample = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0], [13.0]]
        batch = TrainingInputBatch({"sequences": torch.zeros((8, 4), dtype=torch.long)})
        batch.metadata = {"pad_size": 3}

        class _Dispatch:
            def stage_data(self, model, data, mb_boundaries):
                # Simulate dp_size=4 (4 ObjectRef slots per mini-batch -> padded_expected=4)
                return [[f"r{i}" for i in range(4)] for _ in mb_boundaries]

            def forward_from_staged(self, model, chunk_refs):
                idx = 0 if len(self._calls) == 0 else 1
                self._calls.append(idx)
                s, e = boundaries[idx]
                rows = rows_per_sample[s:e] + [[-999.0, -999.0] for _ in range(4 - (e - s))]
                return WorkerOutput(loss_fn_outputs=[{"logprobs": r} for r in rows], metrics={})

            def __init__(self):
                self._calls = []

        trainer = self._make_trainer(_Dispatch())
        out = trainer._execute_forward_pass("policy", batch, key="logprobs", mini_batch_boundaries=boundaries)
        assert out.shape == (8, 4)
        assert out[0].tolist() == [1.0, 2.0, 0.0, 0.0]
        assert out[2].tolist() == [5.0, 6.0, 7.0, 8.0]
        assert out[4].tolist() == [13.0, 0.0, 0.0, 0.0]
        for tail_idx in range(5, 8):
            assert torch.equal(out[tail_idx], out[0])

    @pytest.mark.parametrize("returned_count", [3, 12])
    def test_wrong_worker_output_count_raises(self, returned_count):
        """Both short and oversized/duplicated worker outputs fail loudly instead of silently slicing."""
        from skyrl.backends.skyrl_train.distributed.dispatch import WorkerOutput

        batch = TrainingInputBatch({"sequences": torch.zeros((8, 4), dtype=torch.long)})
        batch.metadata = {"pad_size": 0}

        class _Dispatch:
            def stage_data(self, model, data, mb_boundaries):
                # dp_size=4; mini-batch of 5 pads to 8
                return [[0, 1, 2, 3] for _ in mb_boundaries]

            def forward_from_staged(self, model, chunk_refs):
                return WorkerOutput(loss_fn_outputs=[{"logprobs": [0.0]} for _ in range(returned_count)], metrics={})

        trainer = self._make_trainer(_Dispatch())
        with pytest.raises(RuntimeError, match="expected 8"):
            trainer._execute_forward_pass("policy", batch, key="logprobs", mini_batch_boundaries=[(0, 5), (5, 8)])

    @pytest.mark.parametrize(
        "bad_boundaries, pad_size",
        [
            ([(1, 4), (4, 8)], 0),   # does not start at 0
            ([(0, 3), (4, 8)], 0),   # gap
            ([(0, 4), (4, 4)], 0),   # empty slice
            ([(0, 4), (3, 8)], 0),   # overlap
            ([(0, 9)], 0),           # exceeds expected_real
            ([(0, 4)], 0),           # stops early (omits real rows 4..7)
            ([(0, 4)], 1),           # stops early (expected_real=7, ends at 4)
            ([(0, 8)], 1),           # includes tail pad row beyond expected_real=7
        ],
    )
    def test_invalid_boundaries_raise(self, bad_boundaries, pad_size):
        """Non-contiguous, empty, short, or out-of-bounds boundaries fail fast before dispatch."""
        batch = TrainingInputBatch({"sequences": torch.zeros((8, 4), dtype=torch.long)})
        batch.metadata = {"pad_size": pad_size}
        trainer = self._make_trainer(dispatch=None)
        with pytest.raises(ValueError, match="mini_batch_boundaries"):
            trainer._execute_forward_pass("policy", batch, key="logprobs", mini_batch_boundaries=bad_boundaries)


class TestTailPadIsolation:
    """Verify batch-tail DP padding (pad_size) cannot perturb advantages, KL metrics, or normalization."""

    @staticmethod
    def _make_trainer(*, step_wise: bool = True, adv_estimator: str = "grpo", batch_norm: bool = False):
        import types

        from skyrl.train.trainer import RayPPOTrainer

        trainer = object.__new__(RayPPOTrainer)
        trainer.cfg = types.SimpleNamespace(
            generator=types.SimpleNamespace(step_wise_trajectories=step_wise),
            trainer=types.SimpleNamespace(
                micro_train_batch_size_per_gpu=1,
                algorithm=types.SimpleNamespace(
                    advantage_estimator=adv_estimator,
                    gamma=1.0,
                    lambd=1.0,
                    grpo_norm_by_std=True,
                    advantage_batch_normalize=batch_norm,
                    loss_reduction="token_mean",
                    max_seq_len=None,
                    kl_estimator_type="k1",
                    kl_loss_coef=0.1,
                ),
            ),
        )
        trainer.reward_kl_controller = None
        trainer.all_metrics = {}
        return trainer

    @staticmethod
    def _make_gae_batch(pad_size: int):
        from skyrl.backends.skyrl_train.training_batch import pad_training_input_batch

        rewards = torch.tensor(
            [
                [0.0, 0.0, 0.0, 4.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, -2.0],
            ],
            dtype=torch.float32,
        )
        values = torch.tensor(
            [
                [0.5, 0.5, 0.5, 0.5],
                [0.2, 0.2, 0.2, 0.0],
                [-0.3, -0.3, -0.3, -0.3],
            ],
            dtype=torch.float32,
        )
        response_mask = torch.tensor(
            [
                [1, 1, 1, 1],
                [1, 1, 1, 0],
                [1, 1, 1, 1],
            ],
            dtype=torch.float32,
        )
        batch = TrainingInputBatch(
            {
                "sequences": torch.arange(3 * 6, dtype=torch.long).reshape(3, 6),
                "attention_mask": torch.ones((3, 6), dtype=torch.long),
                "rewards": rewards,
                "values": values,
                "response_mask": response_mask,
                "loss_mask": response_mask.clone(),
                "action_log_probs": torch.full((3, 4), -1.0),
                "base_action_log_probs": torch.full((3, 4), -1.2),
            }
        )
        batch.metadata = {
            "uids": ["p0", "p1", "p2"],
            "avg_response_length": 3.67,
        }
        return pad_training_input_batch(batch, pad_size)

    @staticmethod
    def _make_stepwise_batch(pad_size: int):
        from skyrl.backends.skyrl_train.training_batch import pad_training_input_batch

        rewards = torch.zeros((5, 4), dtype=torch.float32)
        rewards[1, 3] = 1.0
        rewards[4, 2] = 0.0
        response_mask = torch.tensor(
            [
                [1, 1, 0, 0],
                [1, 1, 1, 1],
                [1, 0, 0, 0],
                [1, 1, 0, 0],
                [1, 1, 1, 0],
            ],
            dtype=torch.float32,
        )
        batch = TrainingInputBatch(
            {
                "sequences": torch.arange(5 * 6, dtype=torch.long).reshape(5, 6),
                "attention_mask": torch.ones((5, 6), dtype=torch.long),
                "rewards": rewards,
                "response_mask": response_mask,
                "loss_mask": response_mask.clone(),
                "action_log_probs": torch.full((5, 4), -1.0),
                "base_action_log_probs": torch.full((5, 4), -1.2),
                "values": None,
            }
        )
        batch.metadata = {
            "uids": ["p0"] * 5,
            "is_last_step": [False, True, False, False, True],
            "avg_response_length": 2.4,
        }
        return pad_training_input_batch(batch, pad_size)

    def test_real_batch_size_validation(self):
        from skyrl.backends.skyrl_train.training_batch import real_batch_size

        batch = self._make_gae_batch(pad_size=2)
        assert real_batch_size(batch) == 3
        batch.metadata["pad_size"] = 0
        assert real_batch_size(batch) == 5
        batch.metadata["pad_size"] = -1
        with pytest.raises(ValueError, match="Invalid pad_size"):
            real_batch_size(batch)
        batch.metadata["pad_size"] = 5
        with pytest.raises(ValueError, match="Invalid pad_size"):
            real_batch_size(batch)
        empty = TrainingInputBatch({"sequences": torch.empty((0, 4), dtype=torch.long)})
        empty.metadata = {"pad_size": 0}
        with pytest.raises(ValueError, match="Invalid pad_size"):
            real_batch_size(empty)

    def test_non_stepwise_gae_advantages_and_batch_norm_invariant_to_tail_pad(self):
        """GAE with non-zero values cloned into tail pad rows must not leak into real advantages or batch norm."""
        unpadded = self._make_gae_batch(pad_size=0)
        padded = self._make_gae_batch(pad_size=3)

        t_unp = self._make_trainer(step_wise=False, adv_estimator="gae", batch_norm=True)
        t_pad = self._make_trainer(step_wise=False, adv_estimator="gae", batch_norm=True)

        t_unp.compute_advantages_and_returns(unpadded)
        t_pad.compute_advantages_and_returns(padded)
        assert torch.allclose(padded["advantages"][:3], unpadded["advantages"])
        assert torch.allclose(padded["returns"][:3], unpadded["returns"])
        assert torch.all(padded["advantages"][3:] == 0.0)
        assert torch.all(padded["returns"][3:] == 0.0)

        t_unp._normalize_advantages(unpadded, mini_batch_boundaries=[(0, 3)])
        t_pad._normalize_advantages(padded, mini_batch_boundaries=[(0, 3)])
        assert torch.allclose(padded["advantages"][:3], unpadded["advantages"], atol=1e-6)
        assert torch.all(padded["advantages"][3:] == 0.0)

    def test_stepwise_advantages_and_batch_norm_invariant_to_tail_pad(self):
        unpadded = self._make_stepwise_batch(pad_size=0)
        padded = self._make_stepwise_batch(pad_size=3)

        t_unp = self._make_trainer(step_wise=True, adv_estimator="grpo", batch_norm=True)
        t_pad = self._make_trainer(step_wise=True, adv_estimator="grpo", batch_norm=True)

        t_unp.compute_advantages_and_returns(unpadded)
        t_pad.compute_advantages_and_returns(padded)
        assert torch.allclose(padded["advantages"][:5], unpadded["advantages"])
        assert torch.allclose(padded["returns"][:5], unpadded["returns"])
        assert torch.all(padded["advantages"][5:] == 0.0)
        assert torch.all(padded["returns"][5:] == 0.0)

        t_unp._normalize_advantages(unpadded, mini_batch_boundaries=[(0, 5)])
        t_pad._normalize_advantages(padded, mini_batch_boundaries=[(0, 5)])
        assert torch.allclose(padded["advantages"][:5], unpadded["advantages"], atol=1e-6)
        assert torch.all(padded["advantages"][5:] == 0.0)

    @staticmethod
    def _make_reduction_batch(advantages: torch.Tensor, loss_mask: torch.Tensor) -> TrainingInputBatch:
        batch = TrainingInputBatch(
            {
                "advantages": advantages.clone(),
                "response_mask": torch.ones_like(loss_mask, dtype=torch.long),
                "loss_mask": loss_mask.clone(),
            }
        )
        batch.metadata = {"pad_size": 0}
        return batch

    @pytest.mark.parametrize("loss_reduction", ["sequence_mean", "seq_mean_token_sum_norm"])
    def test_normalize_advantages_weights_trajectories_per_mini_batch(self, loss_reduction):
        """Step-wise rows of one trajectory share its 1/T weight inside their own mini-batch."""
        # Mini-batch 0: trajectory (0, 3) with 3 steps, trajectory (3, 4) with 1 step.
        # Mini-batch 1: trajectories (4, 5) and (5, 7).
        advantages = torch.tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [2.0, 2.0], [4.0, 4.0], [6.0, 6.0], [6.0, 6.0]])
        loss_mask = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
        trainer = self._make_trainer()
        trainer.cfg.trainer.algorithm.loss_reduction = loss_reduction
        trainer.cfg.trainer.algorithm.max_seq_len = 4
        batch = self._make_reduction_batch(advantages, loss_mask)
        trainer._normalize_advantages(
            batch,
            mini_batch_boundaries=[(0, 4), (4, 7)],
            trajectory_boundaries=[(0, 3), (3, 4), (4, 5), (5, 7)],
        )
        losses = [(batch["advantages"][s:e] * loss_mask[s:e]).sum() for s, e in [(0, 4), (4, 7)]]
        if loss_reduction == "sequence_mean":
            # token mean per trajectory, mean over the T=2 trajectories of each mini-batch
            expected = [(1.0 + 2.0) / 2, (4.0 + 6.0) / 2]
        else:
            # token sum per trajectory / max_seq_len, mean over the T=2 trajectories
            expected = [(5.0 + 4.0) / (2 * 4), (8.0 + 12.0) / (2 * 4)]
        assert torch.allclose(torch.stack(losses), torch.tensor(expected))

    def test_normalize_advantages_rejects_trajectory_split_across_mini_batches(self):
        trainer = self._make_trainer()
        trainer.cfg.trainer.algorithm.loss_reduction = "sequence_mean"
        batch = self._make_reduction_batch(torch.ones(4, 2), torch.ones(4, 2))
        with pytest.raises(ValueError, match="must tile the mini-batch"):
            trainer._normalize_advantages(
                batch, mini_batch_boundaries=[(0, 2), (2, 4)], trajectory_boundaries=[(0, 3), (3, 4)]
            )

    def test_apply_reward_kl_penalty_excludes_tail_pad(self):
        unpadded = self._make_stepwise_batch(pad_size=0)
        padded = self._make_stepwise_batch(pad_size=3)
        padded["action_log_probs"][5:] = 50.0
        padded["base_action_log_probs"][5:] = -50.0

        seen_steps: list[int] = []

        class _Controller:
            value = 0.1

            def update(self, *, current, n_steps):
                seen_steps.append(n_steps)

        t_unp = self._make_trainer(step_wise=True)
        t_pad = self._make_trainer(step_wise=True)
        t_pad.reward_kl_controller = _Controller()
        t_unp.apply_reward_kl_penalty(unpadded)
        t_pad.apply_reward_kl_penalty(padded)

        assert t_pad.all_metrics["loss/avg_kl"] == pytest.approx(t_unp.all_metrics["loss/avg_kl"])
        assert t_pad.all_metrics["loss/avg_kl_max"] == pytest.approx(t_unp.all_metrics["loss/avg_kl_max"])
        assert seen_steps == [5]

    def test_batch_norm_handles_all_zero_response_mask(self):
        """All-zero response_mask on real rows must yield finite zeros without 1e4 amplification or NaN."""
        batch = self._make_gae_batch(pad_size=2)
        batch["response_mask"][:3] = 0.0
        batch["loss_mask"][:3] = 0.0
        batch["advantages"] = torch.ones((5, 4), dtype=torch.float32)

        trainer = self._make_trainer(step_wise=False, batch_norm=True)
        trainer._normalize_advantages(batch, mini_batch_boundaries=[(0, 3)])
        assert torch.isfinite(batch["advantages"]).all()
        assert torch.all(batch["advantages"] == 0.0)

    def test_batch_norm_with_multiturn_loss_mask_subset_of_response_mask(self):
        """In multi-turn trajectories, loss_mask is a subset of response_mask; normalization keeps all
        loss_mask=1 tokens normalized, keeps left-padded response_mask=0 slots at 0, and is invariant to pad_size."""
        unpadded = self._make_gae_batch(pad_size=0)
        padded = self._make_gae_batch(pad_size=2)
        # Simulate env observation tokens with response_mask=1, loss_mask=0 on column 0.
        for b in (unpadded, padded):
            b["loss_mask"][:3, 0] = 0.0

        t_unp = self._make_trainer(step_wise=False, adv_estimator="gae", batch_norm=True)
        t_pad = self._make_trainer(step_wise=False, adv_estimator="gae", batch_norm=True)
        t_unp.compute_advantages_and_returns(unpadded)
        t_pad.compute_advantages_and_returns(padded)
        t_unp._normalize_advantages(unpadded, mini_batch_boundaries=[(0, 3)])
        t_pad._normalize_advantages(padded, mini_batch_boundaries=[(0, 3)])

        assert torch.allclose(padded["advantages"][:3], unpadded["advantages"], atol=1e-6)
        assert torch.all(padded["advantages"][3:] == 0.0)
        # Non-response padded position (row 1, col 3 has response_mask=0) stays 0.
        assert padded["advantages"][1, 3].item() == 0.0
        # Active assistant token positions (loss_mask=1) are non-zero normalized values.
        assert padded["advantages"][:3][unpadded["loss_mask"].bool()].abs().sum().item() > 0.0

    def test_throughput_metric_excludes_tail_pad_and_skips_empty_stats(self, monkeypatch):
        """trainer/tokens_per_second_per_gpu uses seqlen_stats (excluding pad_size rows) and omits
        the metric instead of logging 0.0 when seqlen_stats returns None."""
        import asyncio
        from unittest.mock import AsyncMock, MagicMock

        from skyrl.train.trainer import RayPPOTrainer
        from skyrl.train.utils.mfu import seqlen_stats

        unpadded = self._make_gae_batch(pad_size=0)
        padded = self._make_gae_batch(pad_size=3)
        assert seqlen_stats(padded).seqlen_sum == seqlen_stats(unpadded).seqlen_sum == 18

        from tests.train.test_rl_callbacks import DummyDataset, _build_test_cfg

        def _run_one_step(batch_obj):
            cfg = _build_test_cfg()
            cfg.trainer.epochs = 1
            cfg.trainer.eval_interval = 0
            cfg.trainer.ckpt_interval = -1
            cfg.trainer.hf_save_interval = -1

            tokenizer = MagicMock()
            tokenizer.pad_token_id = 0
            tokenizer.eos_token_id = 2

            trainer = RayPPOTrainer(
                cfg=cfg,
                tracker=MagicMock(),
                tokenizer=tokenizer,
                train_dataset=DummyDataset(size=2),
                eval_dataset=DummyDataset(size=2),
                inference_engine_client=None,
                generator=MagicMock(),
            )
            dispatch_mock = MagicMock()
            dispatch_mock.save_weights_for_sampler = AsyncMock(return_value=None)
            dispatch_mock.get_lcm_dp_size = MagicMock(return_value=1)
            dispatch_mock.get_timing_metrics = MagicMock(return_value={})
            trainer.dispatch = dispatch_mock
            trainer._num_training_gpus = 2

            logged: list[dict] = []
            trainer.tracker.log = lambda payload, **_kw: logged.append(dict(payload))

            def _fake_train(batch):
                trainer.all_timings["train_critic_and_policy"] = 3.0
                return {"policy_loss": 0.1}

            monkeypatch.setattr(trainer, "init_weight_sync_state", lambda: None)
            monkeypatch.setattr(
                trainer,
                "generate",
                AsyncMock(return_value={"rollout_metrics": None, "response_ids": [[1]], "rewards": [0.0]}),
            )
            monkeypatch.setattr(trainer, "postprocess_generator_output", lambda gen_out, uids: (gen_out, uids))
            monkeypatch.setattr(trainer, "convert_to_training_input", lambda *_a, **_kw: batch_obj)
            monkeypatch.setattr(trainer, "fwd_logprobs_values_reward", lambda b: b)
            monkeypatch.setattr(trainer, "compute_advantages_and_returns", lambda b: b)
            monkeypatch.setattr(trainer, "train_critic_and_policy", _fake_train)
            monkeypatch.setattr(
                "skyrl.train.trainer.prepare_generator_input",
                lambda *_a, **_kw: ({"prompts": [[{"role": "user", "content": "q"}]]}, ["uid-0"]),
            )
            asyncio.run(trainer.train())
            return logged[-1]

        log_unp = _run_one_step(unpadded)
        log_pad = _run_one_step(padded)
        unp_tokens = log_unp["trainer/tokens_per_second_per_gpu"] * log_unp["timing/train_critic_and_policy"] * 2
        pad_tokens = log_pad["trainer/tokens_per_second_per_gpu"] * log_pad["timing/train_critic_and_policy"] * 2
        assert unp_tokens == pytest.approx(18.0)
        assert pad_tokens == pytest.approx(18.0)

        no_mask = TrainingInputBatch(
            {
                "sequences": torch.ones((2, 4), dtype=torch.long),
                "rewards": torch.zeros((2, 2), dtype=torch.float32),
            }
        )
        no_mask.metadata = {"uids": ["u0", "u1"], "pad_size": 0}
        log_empty = _run_one_step(no_mask)
        assert "trainer/tokens_per_second_per_gpu" not in log_empty
