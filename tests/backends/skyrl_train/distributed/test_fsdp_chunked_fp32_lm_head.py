"""Unit tests for chunked FP32 LM-head log-probs (`Fp32HeadLogProbs` and `enable_fp32_lm_head`)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from skyrl.backends.skyrl_train.distributed.fsdp_utils import (
    Fp32HeadLogProbs,
    enable_fp32_lm_head,
    normalize_head_dtype,
)


def test_normalize_head_dtype():
    assert normalize_head_dtype(None) is None
    assert normalize_head_dtype("model") is None
    assert normalize_head_dtype("float32") == "float32"
    assert normalize_head_dtype("fp32") == "float32"
    for bad in ("bf16", "float16", "", 123):
        with pytest.raises(ValueError, match="head_dtype"):
            normalize_head_dtype(bad)  # type: ignore[arg-type]


def test_chunked_fp32_head_numerical_parity_and_chunk_bound(monkeypatch):
    torch.manual_seed(0)
    n, hidden_dim, vocab_size, k = 29, 16, 97, 3
    temperature = 1.15
    for use_bias in (False, True):
        x_ref = torch.randn(n, hidden_dim, dtype=torch.float32, requires_grad=True)
        w_ref = torch.randn(vocab_size, hidden_dim, dtype=torch.float32, requires_grad=True)
        b_ref = torch.randn(vocab_size, dtype=torch.float32, requires_grad=True) if use_bias else None

        x_chk = x_ref.detach().clone().requires_grad_(True)
        w_chk = w_ref.detach().clone().requires_grad_(True)
        b_chk = b_ref.detach().clone().requires_grad_(True) if use_bias else None

        ids = torch.randint(0, vocab_size, (n, k), dtype=torch.long)
        ids[:, 1] = ids[:, 0]

        logits_ref = F.linear(x_ref, w_ref, b_ref) / temperature
        log_p_ref = F.log_softmax(logits_ref, dim=-1)
        lp_ref = log_p_ref.gather(1, ids)
        ent_ref = -(log_p_ref.exp() * log_p_ref).sum(dim=-1)

        glp = torch.randn_like(lp_ref)
        gent = torch.randn_like(ent_ref)
        ((lp_ref * glp).sum() + (ent_ref * gent).sum()).backward()

        lp_chk, ent_chk = Fp32HeadLogProbs.apply(x_chk, w_chk, b_chk, ids, temperature, 8, True)
        ((lp_chk * glp).sum() + (ent_chk * gent).sum()).backward()

        assert (lp_chk.detach() - lp_ref.detach()).abs().max().item() < 1e-5
        assert (ent_chk.detach() - ent_ref.detach()).abs().max().item() < 1e-5
        assert (x_chk.grad - x_ref.grad).abs().max().item() < 1e-5
        assert (w_chk.grad - w_ref.grad).abs().max().item() < 1e-5
        if use_bias:
            assert (b_chk.grad - b_ref.grad).abs().max().item() < 1e-5

    # Memory bound: 16384 rows with chunk_rows=4096 processes at most 4096 rows per chunk.
    seen: list[int] = []
    orig = Fp32HeadLogProbs._chunk_logits

    def _spy(h_chunk, weight, bias, temp):
        out = orig(h_chunk, weight, bias, temp)
        seen.append(out.shape[0])
        return out

    monkeypatch.setattr(Fp32HeadLogProbs, "_chunk_logits", staticmethod(_spy))
    x = torch.randn(16384, 8, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(64, 8, dtype=torch.bfloat16, requires_grad=True)
    ids_big = torch.randint(0, 64, (16384, 1), dtype=torch.long)
    lp, _ = Fp32HeadLogProbs.apply(x, w, None, ids_big, 1.0, 4096, False)
    lp.sum().backward()
    assert seen == [4096] * 8


def test_enable_fp32_lm_head_rejects_non_plain_linear():
    class _Wrapped(nn.Module):
        def __init__(self):
            super().__init__()
            self.base_layer = nn.Linear(8, 16)
            self.lora_A = nn.ModuleDict()

    class _LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = _Wrapped()

    with pytest.raises(ValueError, match="nn.Linear"):
        enable_fp32_lm_head(_LM())


def test_fsdp2_reshard_after_forward_backward_parity():
    for reshard in (True, False):
        for ckpt in (False, True):
            _run_fsdp2_reshard_parity(reshard, ckpt)


def _run_fsdp2_reshard_parity(reshard, ckpt):
    """Regression: FSDP2 reshard_after_forward=True must register its pre-backward unshard hook on the packed
    module output so backward() unshards lm_head.weight cleanly and matches FP32 reference gradients."""
    import socket
    from types import SimpleNamespace

    import torch.distributed as dist
    from torch.distributed.fsdp import MixedPrecisionPolicy

    from skyrl.backends.skyrl_train.distributed.fsdp_utils import apply_fsdp2
    from skyrl.backends.skyrl_train.workers.model_wrapper import HFModelWrapper
    from skyrl.train.config import FSDPConfig

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(16, 16)

        def forward(self, x):
            return x + torch.tanh(self.l1(x))

    class _LM(nn.Module):
        _no_split_modules = ("_Layer",)

        def __init__(self, use_ckpt=False):
            super().__init__()
            self.config = SimpleNamespace(tie_word_embeddings=False)
            self.embed = nn.Embedding(64, 16)
            self.layers = nn.ModuleList([_Layer(), _Layer()])
            self.lm_head = nn.Linear(16, 64, bias=False)
            self.use_ckpt = use_ckpt

        def forward(self, ids, attention_mask=None, position_ids=None, **kw):
            h = self.embed(ids)
            for layer in self.layers:
                h = torch.utils.checkpoint.checkpoint(layer, h, use_reentrant=False) if self.use_ckpt else layer(h)
            return {"logits": self.lm_head(h)}

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    try:
        torch.manual_seed(0)
        ref = _LM()
        model = _LM(ckpt)
        model.load_state_dict(ref.state_dict())
        enable_fp32_lm_head(model)
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=True)
        apply_fsdp2(model, {"mp_policy": mp, "reshard_after_forward": reshard}, FSDPConfig())
        wrapper = HFModelWrapper(model, fp32_lm_head=True, fp32_head_chunk_rows=7)

        ids = torch.randint(0, 64, (2, 12))
        attn = torch.ones_like(ids)
        ref_lp = torch.log_softmax(ref(ids)["logits"], -1).gather(-1, torch.roll(ids, -1, 1)[..., None])[..., 0][:, -9:-1]
        (2 * ref_lp.sum()).backward()

        for _ in range(2):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                lp, out = wrapper(
                    ids, num_actions=8, attention_mask=attn, return_output=True, compute_entropy=True, entropy_requires_grad=False
                )
            assert out["logits"].shape == (2, 12, 2) and out["logits"].requires_grad
            lp.sum().backward()

        def _full(g):
            return g.full_tensor() if hasattr(g, "full_tensor") else g

        head_grad = _full(model.lm_head.weight.grad).float()
        layer0_grad = _full(model.layers[0].l1.weight.grad).float()
        assert ((head_grad - ref.lm_head.weight.grad).norm() / ref.lm_head.weight.grad.norm()).item() < 5e-2
        assert ((layer0_grad - ref.layers[0].l1.weight.grad).norm() / ref.layers[0].l1.weight.grad.norm()).item() < 5e-2
    finally:
        dist.destroy_process_group()


def test_backward_skips_zero_gradient_chunks_and_zeros_grad_h(monkeypatch):
    """Zero-gradient chunks (e.g. prompt/padding rows with loss_mask=0) must be skipped in backward without
    calling _chunk_logits, while still zero-filling grad_h and matching the full FP32 reference."""
    torch.manual_seed(42)
    n, hidden_dim, vocab_size = 32, 16, 64
    chunk_rows = 8  # 4 chunks: [0:8], [8:16], [16:24], [24:32]
    x_ref = torch.randn(n, hidden_dim, dtype=torch.float32, requires_grad=True)
    w_ref = torch.randn(vocab_size, hidden_dim, dtype=torch.float32, requires_grad=True)
    b_ref = torch.randn(vocab_size, dtype=torch.float32, requires_grad=True)
    ids = torch.randint(0, vocab_size, (n, 1), dtype=torch.long)

    # Only chunk 2 ([16:24]) has non-zero gradients; chunks 0, 1, 3 are all zeros.
    glp = torch.zeros(n, 1, dtype=torch.float32)
    glp[16:24] = torch.randn(8, 1)

    logits_ref = F.linear(x_ref, w_ref, b_ref)
    lp_ref = F.log_softmax(logits_ref, dim=-1).gather(1, ids)
    (lp_ref * glp).sum().backward()

    x_chk = x_ref.detach().clone().requires_grad_(True)
    w_chk = w_ref.detach().clone().requires_grad_(True)
    b_chk = b_ref.detach().clone().requires_grad_(True)

    calls: list[int] = []
    orig = Fp32HeadLogProbs._chunk_logits

    def _spy(h_chunk, weight, bias, temp):
        calls.append(h_chunk.shape[0])
        return orig(h_chunk, weight, bias, temp)

    monkeypatch.setattr(Fp32HeadLogProbs, "_chunk_logits", staticmethod(_spy))
    lp_chk, ent_chk = Fp32HeadLogProbs.apply(x_chk, w_chk, b_chk, ids, 1.0, chunk_rows, False)
    assert ent_chk is None
    assert len(calls) == 4  # 4 forward chunks
    calls.clear()
    (lp_chk * glp).sum().backward()
    assert len(calls) == 1  # only 1 nonzero backward chunk computed!
    assert torch.equal(x_chk.grad[:16], torch.zeros(16, hidden_dim))
    assert torch.equal(x_chk.grad[24:], torch.zeros(8, hidden_dim))
    torch.testing.assert_close(x_chk.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w_chk.grad, w_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(b_chk.grad, b_ref.grad, rtol=1e-5, atol=1e-5)


def test_fsdp_worker_forwards_logprobs_chunk_size_to_fp32_head_chunk_rows():
    """FSDPPolicyWorkerBase and FSDPRefWorkerBase forward cfg.logprobs_chunk_size to fp32_head_chunk_rows,
    and HFModelWrapper defaults None to Fp32HeadLogProbs.CHUNK_ROWS."""
    import inspect

    from skyrl.backends.skyrl_train.workers.fsdp.fsdp_worker import FSDPPolicyWorkerBase, FSDPRefWorkerBase
    from skyrl.backends.skyrl_train.workers.model_wrapper import HFModelWrapper

    for cls in (FSDPPolicyWorkerBase, FSDPRefWorkerBase):
        src = inspect.getsource(cls.init_model)
        assert "fp32_head_chunk_rows=self.cfg.logprobs_chunk_size" in src
        assert "enable_fp32_lm_head(wrapped_model.model, chunk_rows=self.cfg.logprobs_chunk_size)" in src

    dummy = nn.Linear(8, 16)
    w_default = HFModelWrapper(dummy, fp32_lm_head=True, fp32_head_chunk_rows=None)
    assert w_default.fp32_head_chunk_rows == Fp32HeadLogProbs.CHUNK_ROWS
    w_custom = HFModelWrapper(dummy, fp32_lm_head=True, fp32_head_chunk_rows=512)
    assert w_custom.fp32_head_chunk_rows == 512


def test_policy_worker_skips_entropy_for_cross_entropy_loss(monkeypatch):
    """PolicyWorkerBase._forward_backward_micro passes compute_entropy=False for CROSS_ENTROPY (SFT)
    and compute_entropy=True for RL losses."""
    from types import SimpleNamespace

    from skyrl.backends.skyrl_train.utils.ppo_utils import PolicyLossType
    from skyrl.backends.skyrl_train.workers.worker import PolicyWorkerBase
    from skyrl.train.config import TrainerConfig

    seen_flags: list[tuple[str, bool, bool]] = []

    for loss_name, use_ent in ((PolicyLossType.CROSS_ENTROPY, True), (PolicyLossType.REGULAR, False)):
        worker = PolicyWorkerBase.__new__(PolicyWorkerBase)
        worker.cfg = TrainerConfig()
        worker.cfg.algorithm.policy_loss_type = str(loss_name)
        worker.cfg.algorithm.use_entropy_loss = use_ent
        worker.cfg.algorithm.use_kl_loss = False
        worker.mesh_rank = SimpleNamespace(dp_size=1)
        worker.scheduler = SimpleNamespace(get_last_lr=lambda: [1e-5])
        worker.optimizer = object()
        worker.strategy = SimpleNamespace(backward=lambda loss, model, opt: None)

        class _FakeModel:
            def train(self):
                pass

            def __call__(self, sequences, num_actions, **kw):
                seen_flags.append((str(loss_name), bool(kw["compute_entropy"]), bool(kw["entropy_requires_grad"])))
                b, s = sequences.shape
                lp = torch.zeros((b, num_actions), dtype=torch.float32, requires_grad=True)
                out = {"entropy": torch.zeros((b, s), dtype=torch.float32)} if kw["compute_entropy"] else {}
                return lp, out

        worker.model = _FakeModel()
        worker.policy_loss_fn = lambda lp, *a, **kw: (lp.sum(), {})

        exp = SimpleNamespace(
            to_device=lambda dev: None,
            sequences=torch.ones((1, 6), dtype=torch.long),
            action_log_probs=torch.zeros((1, 3), dtype=torch.float32),
            base_action_log_probs=None,
            advantages=torch.ones((1, 3), dtype=torch.float32),
            num_actions=3,
            attention_mask=torch.ones((1, 6), dtype=torch.long),
            loss_mask=torch.ones((1, 3), dtype=torch.float32),
            response_mask=torch.ones((1, 3), dtype=torch.long),
            rollout_logprobs=None,
            pixel_values=None,
            image_grid_thw=None,
            rollout_sample_support=None,
            metadata={},
        )
        monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
        monkeypatch.setattr(
            torch,
            "autocast",
            lambda **kw: __import__("contextlib").nullcontext(),
        )
        worker._forward_backward_micro(exp, microbatch_weight=1.0, loss_fn=loss_name, return_per_token_outputs=False)

    assert seen_flags == [
        (str(PolicyLossType.CROSS_ENTROPY), False, False),
        (str(PolicyLossType.REGULAR), True, False),
    ]


def test_enable_fp32_lm_head_logs_configured_chunk_rows(caplog):
    import logging

    class _ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(8, 16)

    model = _ToyLM()
    with caplog.at_level(logging.INFO, logger="skyrl.backends.skyrl_train.distributed.fsdp_utils"):
        enable_fp32_lm_head(model, chunk_rows=1024)
    assert any("chunk_rows=1024" in rec.getMessage() for rec in caplog.records)


def test_backward_vectorized_zero_chunk_skip_nondivisible_with_entropy(monkeypatch):
    """Non-divisible sequence length skips all-zero chunks with a single vectorized check
    while keeping exact gradients for glp-only, entropy-only, and mixed chunks."""
    torch.manual_seed(17)
    n, d, v, chunk_rows = 19, 12, 23, 5  # 4 chunks: [0:5], [5:10], [10:15], [15:19]
    h = torch.randn(n, d, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(v, d, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.randint(0, v, (n, 1))

    # Chunk 0: all zero; Chunk 1: glp only; Chunk 2: entropy only; Chunk 3 (partial): both
    glp_mask = torch.zeros(n, 1)
    glp_mask[5:10] = 1.0
    glp_mask[15:19] = 1.0
    gent_mask = torch.zeros(n)
    gent_mask[10:15] = 0.5
    gent_mask[15:19] = 0.25

    called_chunks = 0
    orig_chunk_logits = Fp32HeadLogProbs._chunk_logits

    def _counting_chunk_logits(*args, **kwargs):
        nonlocal called_chunks
        called_chunks += 1
        return orig_chunk_logits(*args, **kwargs)

    lp, ent = Fp32HeadLogProbs.apply(h, w, None, ids, 1.0, chunk_rows, True)
    monkeypatch.setattr(Fp32HeadLogProbs, "_chunk_logits", staticmethod(_counting_chunk_logits))
    loss = (lp * glp_mask).sum() + (ent * gent_mask).sum()
    loss.backward()
    assert called_chunks == 3  # chunk 0 skipped
    assert torch.equal(h.grad[:5], torch.zeros_like(h.grad[:5]))

    # Compare against unchunked FP32 reference
    h_ref = h.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    logits = torch.mm(h_ref.float(), w_ref.float().t())
    log_p = logits.log_softmax(dim=-1)
    lp_ref = log_p.gather(1, ids)
    ent_ref = -(log_p.exp() * log_p).sum(dim=-1)
    ((lp_ref * glp_mask).sum() + (ent_ref * gent_mask).sum()).backward()

    torch.testing.assert_close(h.grad.float(), h_ref.grad.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(w.grad.float(), w_ref.grad.float(), rtol=2e-2, atol=2e-2)
