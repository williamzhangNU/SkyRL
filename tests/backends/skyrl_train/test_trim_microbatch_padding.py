"""trainer.trim_microbatch_padding: a left-padded micro-batch drops the columns that are padding in all its rows, and
the model gives its real tokens the same logprobs.

uv run --isolated --extra dev pytest tests/backends/skyrl_train/test_trim_microbatch_padding.py
"""

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from skyrl.backends.skyrl_train.training_batch import (
    TensorList,
    TrainingInputBatch,
    TrainingOutputBatch,
    left_pad_columns,
    trim_microbatch_padding,
)
from skyrl.backends.skyrl_train.workers.model_wrapper import HFModelWrapper
from skyrl.train.config import TrainerConfig
from skyrl.train.config.sft_config import SFTConfig, build_skyrl_config_for_sft


def _batch(seq_lens, resp_lens, seq_width, resp_width, *, seed=0):
    """Rows left-padded as the Tinker backend's ``_to_training_batch`` pads them: a row of ``n`` tokens and
    ``r`` actions takes the last ``n`` sequence columns and the last ``r`` action columns."""
    g = torch.Generator().manual_seed(seed)
    b = len(seq_lens)
    sequences = torch.zeros((b, seq_width), dtype=torch.long)
    attention_mask = torch.zeros((b, seq_width), dtype=torch.long)
    response_mask = torch.zeros((b, resp_width), dtype=torch.long)
    loss_mask = torch.zeros((b, resp_width))
    advantages = torch.zeros((b, resp_width))
    for i, (n, r) in enumerate(zip(seq_lens, resp_lens)):
        sequences[i, seq_width - n :] = torch.randint(1, 60, (n,), generator=g)
        attention_mask[i, seq_width - n :] = 1
        response_mask[i, resp_width - r :] = 1
        loss_mask[i, resp_width - r :] = 1.0
        advantages[i, resp_width - r :] = torch.randn(r, generator=g)
    batch = TrainingInputBatch(
        {
            "sequences": sequences,
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "loss_mask": loss_mask,
            "advantages": advantages,
            "action_log_probs": -advantages.abs(),
            "pixel_values": TensorList([torch.ones(2, 3) for _ in seq_lens]),
        }
    )
    batch.metadata = {"response_length": resp_width, "pad_size": 0}
    return batch


def test_the_option_is_off_by_default():
    assert TrainerConfig().trim_microbatch_padding is False
    assert SFTConfig().trim_microbatch_padding is False


def test_sft_config_accepts_and_forwards_trim_microbatch_padding():
    sft_cfg = SFTConfig.from_cli_overrides(["strategy=fsdp", "trim_microbatch_padding=true"])
    assert sft_cfg.trim_microbatch_padding is True
    skyrl_cfg = build_skyrl_config_for_sft(sft_cfg)
    assert skyrl_cfg.trainer.trim_microbatch_padding is True


def test_a_micro_batch_keeps_its_own_longest_row():
    batch = _batch([5, 9], [4, 8], seq_width=20, resp_width=19)
    out = trim_microbatch_padding(batch)
    assert out["sequences"].shape == (2, 9) and out["attention_mask"].shape == (2, 9)
    for key in ("response_mask", "loss_mask", "advantages", "action_log_probs"):
        assert out[key].shape == (2, 8)
        assert torch.equal(out[key], batch[key][:, -8:])
    assert torch.equal(out["sequences"], batch["sequences"][:, -9:])
    assert out["attention_mask"].sum() == batch["attention_mask"].sum()       # every real token is kept
    assert out["pixel_values"] is batch["pixel_values"]                       # per-row images stay as they are
    assert out.metadata["response_length"] == 8 and batch.metadata["response_length"] == 19
    assert out.metadata["untrimmed_response_length"] == 19                  # the width the worker reports
    assert out.metadata["pad_size"] == 0


def test_a_micro_batch_keeps_a_column_before_its_first_action():
    # a row whose actions start at its first token (the model reads an action's logit one column earlier)
    out = trim_microbatch_padding(_batch([6], [6], seq_width=12, resp_width=11))
    assert out["sequences"].shape == (1, 7) and out.metadata["response_length"] == 6


def test_a_micro_batch_it_cannot_trim_safely_is_unchanged():
    full = _batch([20, 9], [19, 8], seq_width=20, resp_width=19)
    assert trim_microbatch_padding(full) is full                              # its longest row: nothing to drop
    short = _batch([5, 9], [4, 8], seq_width=20, resp_width=19)
    packed = {"sub_seq_lengths": torch.ones((2, 1), dtype=torch.long)}
    unknown = {"values_2d": torch.zeros((2, 3))}                              # a width that is neither
    no_attn = {k: v for k, v in short.items() if k != "attention_mask"}
    for fields in ({**short, **packed}, {**short, **unknown}, no_attn):
        batch = TrainingInputBatch(fields)
        batch.metadata = short.metadata
        assert trim_microbatch_padding(batch) is batch


def test_sft_micro_batch_without_response_mask_trims_via_attention_and_loss_mask():
    # SFT DefaultCollator emits left-padded sequences/attention_mask/loss_mask with no response_mask.
    full = _batch([5, 9], [2, 4], seq_width=20, resp_width=19)
    sft_batch = TrainingInputBatch(
        {
            "sequences": full["sequences"],
            "attention_mask": full["attention_mask"],
            "loss_mask": full["loss_mask"],
            "pixel_values": full["pixel_values"],
        }
    )
    sft_batch.metadata = {"response_length": 19}
    out = trim_microbatch_padding(sft_batch)
    assert out["sequences"].shape == (2, 9) and out["attention_mask"].shape == (2, 9)
    assert out["loss_mask"].shape == (2, 4)
    assert torch.equal(out["sequences"], sft_batch["sequences"][:, -9:])
    assert torch.equal(out["attention_mask"], sft_batch["attention_mask"][:, -9:])
    assert torch.equal(out["loss_mask"], sft_batch["loss_mask"][:, -4:])
    assert out["pixel_values"] is sft_batch["pixel_values"]
    assert out.metadata["response_length"] == 4 and out.metadata["untrimmed_response_length"] == 19

    # Padded tail SFT micro-batch with all-zero loss_mask falls back to attention_mask tail.
    zero_loss = TrainingInputBatch(
        {
            "sequences": full["sequences"],
            "attention_mask": full["attention_mask"],
            "loss_mask": torch.zeros_like(full["loss_mask"]),
        }
    )
    zero_loss.metadata = {"response_length": 19}
    out_zero = trim_microbatch_padding(zero_loss)
    assert out_zero["sequences"].shape == (2, 10)
    assert out_zero["loss_mask"].shape == (2, 9)
    assert out_zero.metadata["response_length"] == 9 and out_zero.metadata["untrimmed_response_length"] == 19


def test_a_padding_micro_batch_keeps_its_one_attended_token():
    # TokenBasedBatchIterator's padding micro-batch: one attended token in column 0, every action in the mask
    batch = _batch([20], [19], seq_width=20, resp_width=19)
    batch["attention_mask"][:] = 0
    batch["attention_mask"][:, 0] = 1
    assert trim_microbatch_padding(batch) is batch


def test_outputs_go_back_to_the_batch_width():
    out = TrainingOutputBatch({"output": torch.tensor([[1.0, 2.0], [3.0, 4.0]])})
    out.metadata = {"response_length": 2}
    padded = left_pad_columns(out, 5)
    assert padded.metadata["response_length"] == 5 and out.metadata["response_length"] == 2
    assert torch.equal(padded["output"], torch.tensor([[0.0, 0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 0.0, 3.0, 4.0]]))
    assert left_pad_columns(padded, 5)["output"].shape == (2, 5)


def test_the_model_gives_real_tokens_the_same_logprobs():
    for attn in ("eager", "sdpa"):
        torch.manual_seed(0)
        config = LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=64, attn_implementation=attn,
        )
        wrapper = HFModelWrapper(LlamaForCausalLM(config).eval(), bf16=False, use_flash_attention_2=False)
        batch = _batch([5, 9, 3], [4, 8, 2], seq_width=24, resp_width=23, seed=1)
        trimmed = trim_microbatch_padding(batch)
        assert trimmed["sequences"].shape[1] == 9
        with torch.no_grad():
            full = wrapper(batch["sequences"], 23, attention_mask=batch["attention_mask"])
            short = wrapper(trimmed["sequences"], trimmed.metadata["response_length"], attention_mask=trimmed["attention_mask"])
        kept = trimmed.metadata["response_length"]
        back = left_pad_columns(TrainingOutputBatch({"output": short}), 23)["output"]
        mask = batch["response_mask"].bool()
        torch.testing.assert_close(back[mask], full[mask], rtol=1e-5, atol=1e-5)
        assert torch.all(back[:, : 23 - kept] == 0)                           # the restored columns only

        # SFT micro-batch (no response_mask): trimmed cross-entropy loss matches untrimmed.
        sft = TrainingInputBatch(
            {
                "sequences": batch["sequences"],
                "attention_mask": batch["attention_mask"],
                "loss_mask": batch["loss_mask"],
            }
        )
        sft.metadata = {"response_length": 23}
        sft_trimmed = trim_microbatch_padding(sft)
        assert sft_trimmed["sequences"].shape[1] == 9 and sft_trimmed["loss_mask"].shape[1] == 8
        with torch.no_grad():
            sft_short = wrapper(
                sft_trimmed["sequences"],
                sft_trimmed.metadata["response_length"],
                attention_mask=sft_trimmed["attention_mask"],
            )
        full_loss = -(full * sft["loss_mask"]).sum()
        short_loss = -(sft_short * sft_trimmed["loss_mask"]).sum()
        torch.testing.assert_close(short_loss, full_loss, rtol=1e-5, atol=1e-5)
