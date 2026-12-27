"""Multimodal OPD scoring with a fake teacher transport."""

import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch

from skyrl.train.opd.teacher_client import SkyRLTeacherClient, VLLMTeacherClient
from skyrl.train.opd.trainer import OPDTrainer

URL = "http://teacher"
PARAMS = {"max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0}
PRIVATE = "reward answer ground_truth sample_id group suite meta env_extras trajectory_id".split()


def _images(n):
    return {
        "pixel_values": torch.arange(16 * n, dtype=torch.float32).reshape(-1, 2),
        "image_grid_thw": torch.tensor([[1, 2, 4]]).repeat(n, 1),
    }


def _client(requests):
    loop_thread = threading.get_ident()

    def build(cuts):
        assert threading.get_ident() != loop_thread
        return {
            "mm_hashes": {"image": [cut.content_hash for cut in cuts]},
            "mm_placeholders": {"image": [{"offset": cut.offset, "length": cut.length} for cut in cuts]},
            "kwargs_data": [cut.pixel_values.tolist() for cut in cuts],
        }

    async def post(body, *, url=None):
        ids = body.get("token_ids", body.get("prompt"))
        requests[ids[0]] = (url, body)
        scores = {"prompt_logprobs": [None] + [{str(t): -i} for i, t in enumerate(ids[1:], 1)]}
        return scores if url else {"choices": [scores]}

    client = VLLMTeacherClient("m", server_url=URL, mm_feature_builder=build, image_token_id=99, spatial_merge_size=2)
    client._post = post
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize("null_text_row", [False, True])
async def test_mixed_image_rows_and_response_placeholders(null_text_row):
    requests = {}
    images = [_images(n) for n in (1, 0, 3)]
    if null_text_row:
        images[1] = dict.fromkeys(images[1])
    prompts = [[1, 99, 99], [2, 99], [3, 99, 99]]
    responses = [[7], [8], [4, 99, 99, 5, 99, 99, 6]]
    output = {
        "prompt_token_ids": [row.copy() for row in prompts],
        "response_ids": responses,
        "loss_masks": [[1] * len(row) for row in responses],
        "rewards": [0.0] * 3,
        **{key: [row[key] for row in images] for key in images[0]},
        **dict.fromkeys(PRIVATE, "private"),
    }
    trainer = SimpleNamespace(
        cfg=SimpleNamespace(generator=SimpleNamespace(n_samples_per_prompt=3, step_wise_trajectories=False)),
        generator=SimpleNamespace(generate=AsyncMock(return_value=output)),
        teacher_client=_client(requests),
        _generate_kwargs={},
        all_metrics={},
    )
    result = await OPDTrainer.generate_on_input_batch(trainer, {"prompts": prompts})
    assert result["teacher_logprobs"] == [[-3], [-2], [-3, -4, -5, -6, -7, -8, -9]]
    assert output["prompt_token_ids"] == prompts
    assert all(type(row) is list and all(type(t) is int for t in row) for row in output["prompt_token_ids"])
    assert requests[2] == (None, {"model": "m", "prompt": [2, 99, 8], **PARAMS})
    for i, offsets in [(0, [1]), (2, [1, 4, 7])]:
        url, body = requests[i + 1]
        assert url == URL + "/inference/v1/generate"
        assert set(body) == {"model", "token_ids", "features", "sampling_params"}
        assert body["model"] == "m" and body["sampling_params"] == PARAMS
        assert body["token_ids"] == prompts[i] + responses[i]
        features = body["features"]
        assert set(features) == {"mm_hashes", "mm_placeholders", "kwargs_data"}
        assert features["mm_placeholders"]["image"] == [{"offset": o, "length": 2} for o in offsets]
        assert features["kwargs_data"] == images[i]["pixel_values"].reshape(-1, 8, 2).tolist()
        assert "private" not in str(body)


@pytest.mark.asyncio
async def test_response_tail_immediately_after_expanded_image():
    client = _client({})
    assert await client.compute_logprobs([1, 99, 99], [7, 7], mm_inputs=_images(1)) == [-3, -4]
    client._post = AsyncMock(return_value={"prompt_logprobs": [None, {"7": -1}]})
    with pytest.raises(RuntimeError, match="for 5 tokens"):
        await client.compute_logprobs([1, 99, 99], [7, 7], mm_inputs=_images(1))


@pytest.mark.asyncio
async def test_image_scoring_requires_builder():
    with pytest.raises(ValueError, match="mm_feature_builder"):
        await VLLMTeacherClient("m", server_url=URL).compute_logprobs([1, 99, 99], [2], mm_inputs=_images(1))


@pytest.mark.asyncio
async def test_launched_teacher_refuses_images():
    with pytest.raises(NotImplementedError):
        await SkyRLTeacherClient(MagicMock()).compute_logprobs([1, 99, 99], [2], mm_inputs=_images(1))


@pytest.mark.asyncio
async def test_empty_images_and_invalid_inputs():
    requests = {}
    client = _client(requests)
    for empty in (None, {}, _images(0)):
        await client.compute_logprobs([1, 99], [2], mm_inputs=empty)
        assert requests.pop(1) == (None, {"model": "m", "prompt": [1, 99, 2], **PARAMS})
    for key in PRIVATE:
        with pytest.raises(ValueError):
            await client.compute_logprobs([1, 99, 99], [2], mm_inputs={**_images(1), key: "private"})
    for n in (0, 2):
        with pytest.raises(ValueError):
            await client.compute_logprobs(
                [1, 99, 99], [2], mm_inputs={**_images(n), "pixel_values": _images(1)["pixel_values"]}
            )
    assert not requests


@pytest.mark.parametrize("ids,grid", [([99], [1, 2, 4]), ([99, 1, 99], [1, 2, 4]), ([], [1, 0, 4])])
def test_invalid_image_spans(ids, grid):
    from skyrl.train.opd.mm import cut_row_images

    with pytest.raises(ValueError):
        cut_row_images(ids, torch.zeros(grid[1] * 4, 2), torch.tensor([grid]), image_token_id=99, spatial_merge_size=2)


def test_image_hash_depends_on_content():
    from skyrl.train.opd.mm import cut_row_images

    def digest(images):
        (cut,) = cut_row_images([99, 99], **images, image_token_id=99, spatial_merge_size=2)
        return cut.content_hash

    images = _images(1)
    before = digest(images)
    assert len(bytes.fromhex(before)) == 32 and before == digest(_images(1))
    images["pixel_values"][0, 0] += 1
    assert before != digest(images)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [300, 307, 399])
async def test_teacher_redirect_not_retried(status):
    client = VLLMTeacherClient("m", server_url=URL)
    session = MagicMock()
    session.post.return_value.__aenter__.return_value.status = status
    client._get_session = AsyncMock(return_value=session)
    with pytest.raises(RuntimeError, match=f"redirect.*{status}"):
        await client.compute_logprobs([1], [2])
    session.post.assert_called_once_with(
        URL + "/v1/completions", json={"model": "m", "prompt": [1, 2], **PARAMS}, allow_redirects=False
    )
