"""Step-wise OPD validation and teacher row alignment."""

import pytest
import torch

from skyrl.train.generators.base import TrajectoryID
from skyrl.train.generators.utils import concatenate_generator_outputs
from skyrl.train.opd.config import OPDExpConfig, validate_opd_cfg
from skyrl.train.opd.utils import pad_teacher_logprobs


def _config(*overrides):
    return OPDExpConfig.from_cli_overrides(
        ["trainer.teacher.model=m", "generator.step_wise_trajectories=true", *overrides]
    )


def test_unmerged_steps_allowed():
    validate_opd_cfg(_config())


def test_merged_steps_rejected():
    with pytest.raises(ValueError, match="step_wise"):
        validate_opd_cfg(_config("generator.merge_stepwise_output=true"))


def test_stepwise_zero_variance_filter_rejected():
    with pytest.raises(ValueError, match="zero_variance_filter"):
        validate_opd_cfg(_config("trainer.algorithm.zero_variance_filter=true"))


def test_stepwise_teacher_row_alignment():
    def group(name, rows):
        return {
            "trajectory_ids": [TrajectoryID(instance_id=name, repetition_id=0)]
            * len(rows),
            "is_last_step": [False] * (len(rows) - 1) + [True],
            "prompt_token_ids": [[1]] * len(rows),
            "response_ids": rows,
            "loss_masks": [[1] * len(row) for row in rows],
            "rewards": [0.0] * len(rows),
            "teacher_logprobs": [[-float(token) for token in row] for row in rows],
        }

    output = concatenate_generator_outputs(
        [group("a", [[2], [3, 4]]), group("b", [[5]])], step_wise=True
    )
    assert output["response_ids"] == [[2], [3, 4], [5]]
    mask = torch.tensor([[0, 1], [1, 1], [0, 1]])
    padded = pad_teacher_logprobs(output["teacher_logprobs"], mask, pad_size=0)
    assert padded.tolist() == [[0, -2], [-3, -4], [0, -5]]
