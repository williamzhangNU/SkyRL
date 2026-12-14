"""The Megatron wrapper's vision inputs: checked on every pipeline stage, pixels for the first stage only, none for a
micro-batch whose rows hold no image."""

import pytest
import torch

from skyrl.backends.skyrl_train.training_batch import TensorList
from skyrl.backends.skyrl_train.workers.megatron import megatron_model_wrapper as mmw

IMAGE_TOKEN = 60


def _batch(pixel_rows, grids, seq=(1, 2, 3)):
    return {
        "pixel_values": TensorList([torch.zeros((pixel_rows, 8))]),
        "image_grid_thw": TensorList([torch.tensor(grids, dtype=torch.long).reshape(-1, 3)]),
        "sequences": torch.tensor([list(seq)]),
    }


def _on_stage(monkeypatch, stage):
    monkeypatch.setattr(mmw.mpu, "get_pipeline_model_parallel_rank", lambda: stage)


def test_pixels_go_to_the_first_stage_and_the_grid_to_every_stage(monkeypatch):
    b = _batch(4, [1, 2, 2], seq=(1, IMAGE_TOKEN, 3))
    _on_stage(monkeypatch, 0)
    assert set(mmw.vlm_model_inputs(b)) == {"pixel_values", "image_grid_thw"}
    _on_stage(monkeypatch, 1)
    assert set(mmw.vlm_model_inputs(b)) == {"image_grid_thw"}


def test_a_micro_batch_without_an_image_gives_no_vision_inputs(monkeypatch):
    for stage in (0, 1):
        _on_stage(monkeypatch, stage)
        assert mmw.vlm_model_inputs(_batch(0, [])) == {}
        assert mmw.vlm_model_inputs({"sequences": torch.tensor([[1, IMAGE_TOKEN]])}) == {}


def test_every_stage_refuses_inputs_that_disagree(monkeypatch):
    for stage in (0, 1):
        _on_stage(monkeypatch, stage)
        with pytest.raises(ValueError, match="pixel rows but 0 image grids"):
            mmw.vlm_model_inputs(_batch(4, []))
        with pytest.raises(ValueError, match="the image grids hold 4"):
            mmw.vlm_model_inputs(_batch(3, [1, 2, 2]))


def test_an_image_token_sampled_into_a_row_without_an_image_gives_no_vision_inputs(monkeypatch):
    for stage in (0, 1):
        _on_stage(monkeypatch, stage)
        assert mmw.vlm_model_inputs(_batch(0, [], seq=(1, IMAGE_TOKEN))) == {}
