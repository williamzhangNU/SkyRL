"""VLM micro-batches whose rows hold no image, on tiny Qwen3.5 and Qwen3-VL models on CPU (full-attention layers
only: the linear ones need CUDA kernels): no vision inputs reach the model, its text positions follow the attention
mask, inputs that disagree are refused, and under FSDP2 a rank without an image runs the vision tower with a peer
that has one (two gloo ranks; no deadlock, every vision parameter gets a gradient)."""

import datetime
import os
import tempfile
import types

import pytest
import torch
import torch.multiprocessing as mp

from skyrl.backends.skyrl_train.training_batch import TensorList
from skyrl.backends.skyrl_train.workers.model_wrapper import (
    HFModelWrapper,
    _zero_term,
    any_rank_has_images,
    stand_in_image,
    stand_in_image_size,
    vision_tower_is_sharded,
    vlm_vision_inputs,
)

IMAGE_TOKEN, VISION_START = 60, 62
MERGE, PATCH, TEMPORAL, CHANNELS = 2, 4, 2, 3
PIXEL_DIM = CHANNELS * TEMPORAL * PATCH * PATCH
VISION = {
    "depth": 2,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_heads": 2,
    "in_channels": CHANNELS,
    "patch_size": PATCH,
    "spatial_merge_size": MERGE,
    "temporal_patch_size": TEMPORAL,
    "out_hidden_size": 64,
    "num_position_embeddings": 16,
}
TOKENS = {
    "image_token_id": IMAGE_TOKEN,
    "video_token_id": 61,
    "vision_start_token_id": VISION_START,
    "vision_end_token_id": 63,
    "tie_word_embeddings": False,
}
TEXT = {
    "vocab_size": 64,
    "hidden_size": 64,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
}


def _model(arch="qwen3_5"):
    torch.manual_seed(0)
    if arch == "qwen3_5":
        from transformers import Qwen3_5Config as Config
        from transformers import Qwen3_5ForConditionalGeneration as Model

        text = dict(
            TEXT,
            layer_types=["full_attention", "full_attention"],
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
        )
        cfg = Config(text_config=text, vision_config=VISION, **TOKENS)
    else:  # Qwen3-VL: DeepStack features from vision blocks 0 and 1 join the language model's first layers
        from transformers import Qwen3VLConfig as Config
        from transformers import Qwen3VLForConditionalGeneration as Model

        text = dict(
            TEXT,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "mrope_section": [8, 4, 4],
                "mrope_interleaved": True,
            },
        )
        cfg = Config(text_config=text, vision_config=dict(VISION, deepstack_visual_indexes=[0, 1]), **TOKENS)
    cfg._attn_implementation = "sdpa"
    return Model(cfg).float().eval()


def _wrapper(model=None):
    w = HFModelWrapper(model or _model(), bf16=False, use_flash_attention_2=False, remove_microbatch_padding=False)
    w.is_vlm = True
    return w


def _no_image(n):
    return (
        TensorList([torch.zeros((0, PIXEL_DIM)) for _ in range(n)]),
        TensorList([torch.zeros((0, 3), dtype=torch.long) for _ in range(n)]),
    )


def _image_row():
    """One row with a 1x4x4 patch grid: 4 image tokens after the merge."""
    ids = torch.tensor([[5, 6, VISION_START] + [IMAGE_TOKEN] * 4 + [7, 8, 9, 10, 11]])
    return ids, TensorList([torch.randn(16, PIXEL_DIM)]), TensorList([torch.tensor([[1, 4, 4]])])


def test_rows_with_no_image_run_as_text():
    """Before: their zero-row pixels reached the model, whose vision tower failed (repeats.size(0) = 0)."""
    w = _wrapper()
    seq = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
    mask = torch.ones_like(seq)
    with torch.no_grad():
        got = w(seq, 3, attention_mask=mask, pixel_values=_no_image(2)[0], image_grid_thw=_no_image(2)[1])
        text = w(seq, 3, attention_mask=mask)
    torch.testing.assert_close(got, text)


def test_a_left_padded_row_without_image_scores_as_the_same_row_unpadded():
    """Without vision inputs the model gets the attention mask's positions instead of arange(seq_len), so a trimmed
    policy forward and an untrimmed reference one agree."""
    w = _wrapper()
    row = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10]])
    padded = torch.cat([torch.zeros((1, 5), dtype=torch.long), row], dim=1)
    mask = torch.cat([torch.zeros((1, 5), dtype=torch.long), torch.ones_like(row)], dim=1)
    for pv, thw in ((None, None), _no_image(1)):  # a text-only micro-batch, and image-free rows
        with torch.no_grad():
            short = w(row, 4, attention_mask=torch.ones_like(row), pixel_values=pv, image_grid_thw=thw)
            long = w(padded, 4, attention_mask=mask, pixel_values=pv, image_grid_thw=thw)
        torch.testing.assert_close(long, short, atol=1e-5, rtol=1e-5)


def test_inputs_that_disagree_are_refused():
    empty_pv, empty_thw = _no_image(1)
    _, pv, thw = _image_row()
    cases = [
        (TensorList([torch.ones((4, PIXEL_DIM))]), empty_thw, "row 0: 4 pixel rows but 0 image grids"),
        (empty_pv, TensorList([torch.tensor([[1, 2, 2]])]), "row 0: 0 pixel rows but 1 image grids"),
        (empty_pv, None, "come together or not at all"),
        # a row's grid without its pixels, hidden by another row's pixels once concatenated
        (TensorList(pv.tensors + empty_pv.tensors), TensorList(thw.tensors + [torch.tensor([[1, 2, 2]])]), "row 1"),
        (TensorList([torch.ones((12, PIXEL_DIM))]), thw, "12 pixel rows but the image grids hold 16"),
        (pv, TensorList(thw.tensors * 2), "1 rows of pixels but 2 rows of grids"),
    ]
    for pv_, thw_, why in cases:
        with pytest.raises(ValueError, match=why):
            vlm_vision_inputs(pv_, thw_)


def test_an_image_token_sampled_into_a_row_without_an_image_runs_as_text():
    """RL sampling may emit the image placeholder token; the model embeds it as text, as it does with no vision
    inputs at all, instead of failing the training step."""
    w = _wrapper()
    seq = torch.tensor([[1, 2, 3, IMAGE_TOKEN, 4]])
    mask = torch.ones_like(seq)
    with torch.no_grad():
        got = w(seq, 2, attention_mask=mask, pixel_values=_no_image(1)[0], image_grid_thw=_no_image(1)[1])
        text = w(seq, 2, attention_mask=mask)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, text)


def test_the_stand_in_term_is_zero_even_where_a_feature_is_inf():
    feats = torch.tensor([float("inf"), -float("inf"), 3.0], dtype=torch.float16, requires_grad=True)
    term = _zero_term((feats, {"deepstack": [feats * 2]}))
    assert term.item() == 0.0 and term.to(torch.float16).item() == 0.0
    term.backward()
    assert feats.grad is not None and (feats.grad == 0).all()


def test_float16_embeddings_with_a_large_gradient_give_the_vision_tower_zero_gradients():
    """The term's gradient is the embeddings' gradient summed; in float16 that overflows past 65504 to inf, and an
    ``inf * 0.0`` in backward would make every vision gradient NaN."""
    weight = torch.full((4,), 0.1, dtype=torch.float16, requires_grad=True)  # a vision parameter
    feats = weight * 2.0  # ordinary features, inside [-1, 1]
    embeds = torch.zeros((2, 64, 64), dtype=torch.float16, requires_grad=True)
    out = embeds + _zero_term((feats, [feats * 0.5])).to(embeds.dtype)
    grad = torch.full_like(out, 32.0)  # sums to 262144 > 65504
    out.backward(grad)
    assert torch.isinf(grad.sum()) and weight.grad is not None
    assert torch.isfinite(weight.grad).all() and (weight.grad == 0).all(), weight.grad
    assert (embeds.grad == 32.0).all()


def test_the_stand_in_runs_the_tower_once_and_refuses_embeddings_that_did_not_run_once():
    model = _model()
    seen = []
    model.model.visual.register_forward_hook(lambda m, a, o: seen.append(a[0].shape[0]))
    size = stand_in_image_size(model.config)
    ids = torch.tensor([[1, 2, 3]])
    embed = model.get_input_embeddings()
    with torch.no_grad(), stand_in_image(model, size):
        embed(ids)
    assert seen == [MERGE * MERGE]
    with torch.no_grad(), pytest.raises(RuntimeError, match="2 times"), stand_in_image(model, size):
        embed(ids)
        embed(ids)
    assert seen == [MERGE * MERGE] * 2  # the second call ran no tower
    with pytest.raises(RuntimeError, match="0 times"), stand_in_image(model, size):
        pass


def test_the_stand_in_size_is_found_once_and_one_process_runs_no_collective(monkeypatch):
    w = _wrapper()
    assert w.stand_in_size == (MERGE * MERGE, PIXEL_DIM, MERGE)

    def no_collective(*a, **k):
        raise AssertionError("all_reduce in a forward that shares no vision tower")

    monkeypatch.setattr(torch.distributed, "all_reduce", no_collective)
    ids, pv, thw = _image_row()
    with torch.no_grad():
        w(ids, 4, attention_mask=torch.ones_like(ids), pixel_values=pv, image_grid_thw=thw)
        w(ids, 4, attention_mask=torch.ones_like(ids), pixel_values=_no_image(1)[0], image_grid_thw=_no_image(1)[1])
    assert w._vision_sharded is False


def test_a_row_with_an_image_still_gives_the_model_its_pixels():
    w = _wrapper()
    seen = []
    w.model.model.visual.register_forward_hook(lambda m, a, o: seen.append(a[0].shape[0]))
    ids, pv, thw = _image_row()
    with torch.no_grad():
        out = w(ids, 4, attention_mask=torch.ones_like(ids), pixel_values=pv, image_grid_thw=thw)
    assert seen == [16] and torch.isfinite(out).all()


def test_the_stand_in_image_fits_only_qwen_style_towers():
    vc = lambda **kw: types.SimpleNamespace(vision_config=types.SimpleNamespace(**kw))
    qwen = {"patch_size": 14, "spatial_merge_size": 2, "temporal_patch_size": 2, "in_channels": 3}
    assert stand_in_image_size(vc(**qwen)) == (4, 3 * 2 * 14 * 14, 2)
    assert stand_in_image_size(vc(**dict(qwen, patch_size=(14, 14)))) == (4, 3 * 2 * 14 * 14, 2)
    assert stand_in_image_size(vc(**dict(qwen, patch_size=(14, 16)))) is None
    assert stand_in_image_size(vc(patch_size=14, num_channels=3)) is None  # SigLIP: no merge, no temporal patch
    assert stand_in_image_size(types.SimpleNamespace()) is None


def _spawn(fn, *args):
    with tempfile.TemporaryDirectory() as d, mp.Manager() as manager:
        results = manager.dict()
        mp.spawn(fn, args=(f"file://{os.path.join(d, 'init')}", results) + args, nprocs=2)
        return dict(results)


def _init(rank, init, seconds=120):
    torch.distributed.init_process_group(
        "gloo", init_method=init, rank=rank, world_size=2, timeout=datetime.timedelta(seconds=seconds)
    )


def _flags_rank(rank, init, results):
    _init(rank, init)
    try:
        any_rank_has_images(rank == 0, rank == 0, torch.device("cpu"))
        results[rank] = "no error"
    except ValueError as e:
        results[rank] = str(e)
    finally:
        torch.distributed.destroy_process_group()


def test_every_rank_refuses_when_a_rank_without_an_image_cannot_stand_in():
    r = _spawn(_flags_rank)
    assert all("no stand-in" in r[k] for k in (0, 1)), r


def _unsharded_rank(rank, init, results):
    """Two ranks, no FSDP: only rank 0 runs a forward (as a rank-0-only debug or eval forward does)."""
    _init(rank, init, seconds=20)
    try:
        w = _wrapper()
        results[rank] = vision_tower_is_sharded(w.model)
        if rank == 0:
            ids, pv, thw = _image_row()
            with torch.no_grad():
                w(ids, 4, attention_mask=torch.ones_like(ids), pixel_values=pv, image_grid_thw=thw)
            results[rank] = (results[rank], "done")
    finally:
        torch.distributed.destroy_process_group()


def test_a_forward_on_one_rank_of_an_unsharded_model_runs_no_collective():
    """Before: every VLM forward ran an all_reduce on the default group, so rank 0 waited for a rank 1 that ran no
    forward (gloo timeout)."""
    r = _spawn(_unsharded_rank)
    assert r == {0: (False, "done"), 1: False}, r


def _fsdp_rank(rank, init, results, arch, case, rank0_has_image):
    _init(rank, init)
    try:
        from torch.distributed.device_mesh import init_device_mesh

        from skyrl.backends.skyrl_train.distributed.fsdp_utils import apply_fsdp2

        model = _model(arch)
        if case == "lora":
            from peft import LoraConfig, get_peft_model

            model = get_peft_model(model, LoraConfig(r=32, lora_alpha=32, target_modules="all-linear"))
        mesh = init_device_mesh("cpu", (2,))
        apply_fsdp2(model, {"mesh": mesh}, types.SimpleNamespace(wrap_policy={}))
        w = _wrapper(model)
        visual = next(m for n, m in model.named_modules() if n.endswith("visual"))
        calls = []
        visual.register_forward_hook(lambda m, a, o: calls.append(a[0].shape[0]))
        if rank == 0 and rank0_has_image:
            ids, pv, thw = _image_row()
        else:
            ids = torch.tensor([[5, 6, 7, 8, 9, 10, 11, 12]])
            pv, thw = _no_image(1)
        mask = torch.ones_like(ids)
        if case == "ref":
            w.eval()
            with torch.no_grad():
                logp = w(ids, 4, attention_mask=mask, pixel_values=pv, image_grid_thw=thw)
            grads = None
        else:
            w.train()
            logp = w(ids, 4, attention_mask=mask, pixel_values=pv, image_grid_thw=thw)
            logp.sum().backward()
            trainable = [(n, q) for n, q in visual.named_parameters() if q.requires_grad]
            grads = sum(q.grad is not None for _, q in trainable), len(trainable)
        assert w._vision_sharded is True
        results[rank] = (calls, grads, bool(torch.isfinite(logp).all()))
    except Exception as e:  # the parent reports each rank's error
        results[rank] = f"{type(e).__name__}: {e}"
        raise
    finally:
        torch.distributed.destroy_process_group()


def test_under_fsdp2_a_rank_without_an_image_runs_the_vision_tower_with_its_peer():
    """FSDP2 shards the vision tower: each rank must run its forward and backward collectives in the same order, or
    they deadlock (the gloo timeout raises). The rank without an image runs a 4-patch stand-in image inside the model's
    forward; every trainable vision parameter (with DeepStack: the DeepStack mergers too) gets a gradient."""
    for arch, case in (("qwen3_5", "policy"), ("qwen3_5", "ref"), ("qwen3_5", "lora"), ("qwen3_vl", "policy")):
        r = _spawn(_fsdp_rank, arch, case, True)
        assert r[0][0] == [16] and r[1][0] == [MERGE * MERGE], (arch, case, r)
        assert r[0][2] and r[1][2], (arch, case, r)
        if case != "ref":
            for k in (0, 1):
                got, total = r[k][1]
                assert total > 0 and got == total, (arch, case, k, r)


def test_under_fsdp2_no_rank_runs_the_vision_tower_when_none_has_an_image():
    r = _spawn(_fsdp_rank, "qwen3_5", "policy", False)
    assert r[0][0] == [] and r[1][0] == [], r
