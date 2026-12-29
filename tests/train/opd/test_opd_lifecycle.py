"""Lifecycle, cancellation, drain, and connector tests for OPD."""

from __future__ import annotations

import asyncio
import gc
import threading
import time
import warnings
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
import torch
from aiohttp import web
from loguru import logger

import skyrl.train.opd.trainer as opd_trainer_mod
from skyrl.train.generators.base import (
    BatchMetadata,
    GeneratorInput,
    GeneratorInterface,
    GeneratorOutput,
    TrajectoryID,
)
from skyrl.train.opd.config import OPDExpConfig
from skyrl.train.opd.teacher_client import TeacherLogprobClient, VLLMTeacherClient
from skyrl.train.opd.trainer import OPDTrainer
from skyrl.train.trainer import RayPPOTrainer


class _DummyDataset:
    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return "dummy"

    def collate_fn(self, batch):
        return batch


def _make_batch(num_prompts: int, n: int) -> GeneratorInput:
    rows = [(p, r) for p in range(num_prompts) for r in range(n)]
    return {
        "prompts": [[{"role": "user", "content": f"q{p}"}] for p, _ in rows],
        "env_classes": ["gsm8k"] * len(rows),
        "env_extras": [{"answer": str(p)} for p, _ in rows],
        "sampling_params": {"temperature": 1.0},
        "trajectory_ids": [TrajectoryID(instance_id=str(p), repetition_id=r) for p, r in rows],
        "batch_metadata": BatchMetadata(global_step=1, training_phase="train"),
    }


def _make_trainer(generator: GeneratorInterface, teacher: TeacherLogprobClient, n: int = 2) -> OPDTrainer:
    cfg = OPDExpConfig()
    cfg.trainer.train_batch_size = 1
    cfg.trainer.eval_batch_size = 1
    cfg.trainer.policy_mini_batch_size = 1
    cfg.trainer.resume_mode = "none"
    cfg.trainer.epochs = 1
    cfg.generator.n_samples_per_prompt = n
    tok = MagicMock()
    tok.eos_token_id = 4
    tok.pad_token_id = 0
    trainer = OPDTrainer(
        cfg=cfg,
        tracker=None,
        tokenizer=tok,
        train_dataset=_DummyDataset(),
        eval_dataset=None,
        inference_engine_client=None,
        generator=generator,
        teacher_client=teacher,
    )
    trainer.dispatch = MagicMock()
    trainer.dispatch.get_lcm_dp_size.return_value = 1
    return trainer


class _InstantGenerator(GeneratorInterface):
    def __init__(self, *, with_images: bool = False):
        self.with_images = with_images

    async def generate(self, input_batch: GeneratorInput) -> GeneratorOutput:
        prompts = [int(p[0]["content"][1:]) for p in input_batch["prompts"]]
        reps = [tid.repetition_id for tid in input_batch["trajectory_ids"]]
        out: dict[str, Any] = {
            "prompt_token_ids": [[1, 99, 99] if self.with_images else [1, p] for p in prompts],
            "response_ids": [[10 * p + r + 1] for p, r in zip(prompts, reps)],
            "rewards": [0.0 for _ in prompts],
            "loss_masks": [[1] for _ in prompts],
            "stop_reasons": ["stop"] * len(prompts),
            "rollout_metrics": None,
            "rollout_logprobs": None,
            "trajectory_ids": input_batch["trajectory_ids"],
        }
        if self.with_images:
            out["pixel_values"] = [torch.ones(8, 2, dtype=torch.float32) for _ in prompts]
            out["image_grid_thw"] = [torch.tensor([[1, 2, 4]]) for _ in prompts]
        return out


class _CallbackTeacher(TeacherLogprobClient):
    def __init__(self, fn, *, aclose_fn=None, max_concurrency: int = 32):
        super().__init__(max_concurrency=max_concurrency)
        self._fn = fn
        self._aclose_fn = aclose_fn

    async def _compute_logprobs(self, prompt_ids, response_ids, *, mm_inputs=None):
        return await self._fn(prompt_ids, response_ids)

    async def aclose(self) -> None:
        if self._aclose_fn is not None:
            await self._aclose_fn()


@pytest.mark.asyncio
async def test_nested_failure_cancels_and_drains_siblings_before_aclose():
    """Immediate error + retry sleeper + slow sibling POST + semaphore waiter.

    All sibling tasks must cancel and drain BEFORE aclose() runs, preserving the
    single initiating exception and performing zero post-close session operations.
    """
    events: List[str] = []
    post_after_close: List[Any] = []
    sibling_entered = asyncio.Event()
    retry_entered = asyncio.Event()
    session_closed = False

    class _FakeResp:
        request_info = SimpleNamespace(real_url="http://127.0.0.1:1/v1/completions")
        history = ()

        def __init__(self, status: int, body: str = "err", delay: float = 0.0, tag: str = ""):
            self.status = status
            self._body = body
            self._delay = delay
            self._tag = tag

        async def __aenter__(self):
            if self._tag == "slow":
                sibling_entered.set()
            elif self._tag == "retry":
                retry_entered.set()
            if self._delay:
                try:
                    await asyncio.sleep(self._delay)
                except asyncio.CancelledError:
                    events.append(f"cancelled:{self._tag}")
                    raise
            return self

        async def __aexit__(self, *exc):
            return False

        async def text(self):
            return self._body

        async def json(self):
            return {}

    class _SpySession:
        def __init__(self):
            self.closed = False

        def post(self, url, json, **kwargs):
            if self.closed or session_closed:
                post_after_close.append(json)
                raise RuntimeError("Session is closed")
            token = json["prompt"][-1]
            if token == 1:
                return _FakeResp(400, body="immediate-bad-request", delay=0.05, tag="fail")
            if token == 2:
                return _FakeResp(503, body="retry-me", tag="retry")
            if token == 11:
                return _FakeResp(200, delay=5.0, tag="slow")
            return _FakeResp(200, delay=5.0, tag="queued")

        async def close(self):
            nonlocal session_closed
            events.append("aclose_start")
            session_closed = True
            self.closed = True

    client = VLLMTeacherClient("teacher", server_url="http://127.0.0.1:1", max_concurrency=3, max_retries=3)
    spy_session = _SpySession()
    loop = asyncio.get_running_loop()
    client._sessions[loop] = spy_session  # type: ignore[assignment]

    orig_sleep = asyncio.sleep
    retry_sleeping = False

    async def tracked_sleep(delay, *args, **kwargs):
        nonlocal retry_sleeping
        if 0.4 <= delay <= 10.0 and delay != 5.0:
            retry_sleeping = True
            try:
                return await orig_sleep(delay, *args, **kwargs)
            except asyncio.CancelledError:
                events.append("cancelled:retry_sleep")
                raise
        return await orig_sleep(delay, *args, **kwargs)

    trainer = _make_trainer(_InstantGenerator(), client, n=2)

    async def fake_base_train(self_trainer):
        await self_trainer.generate_on_input_batch(_make_batch(2, 2))

    with (
        patch.object(RayPPOTrainer, "train", fake_base_train),
        patch("skyrl.train.opd.teacher_client.asyncio.sleep", side_effect=tracked_sleep),
    ):
        with pytest.raises(RuntimeError, match="400") as exc_info:
            await trainer.train()

    await orig_sleep(0.05)

    assert not isinstance(exc_info.value, ExceptionGroup)
    assert spy_session.closed
    assert retry_sleeping, "retry sibling should have entered backoff sleep"
    assert sibling_entered.is_set(), "slow sibling should have entered POST"
    assert not post_after_close, f"post-close session ops occurred: {post_after_close}"
    assert "aclose_start" in events
    aclose_idx = events.index("aclose_start")
    assert "cancelled:slow" in events[:aclose_idx], f"slow sibling not drained before aclose: {events}"
    assert "cancelled:retry_sleep" in events[:aclose_idx], f"retry sleeper not drained before aclose: {events}"


@pytest.mark.asyncio
async def test_nested_failure_cancels_to_thread_feature_build_before_aclose():
    """A sibling blocked in asyncio.to_thread(mm_feature_builder) must not call _post or reopen a session after aclose()."""
    build_lock = threading.Lock()
    blocked_once = False
    build_started = threading.Event()
    release_build = threading.Event()
    build_done = threading.Event()
    post_after_close: List[Any] = []
    session_closed = False

    def builder(cuts):
        nonlocal blocked_once
        should_block = False
        with build_lock:
            if not blocked_once:
                blocked_once = True
                should_block = True
        if should_block:
            build_started.set()
            release_build.wait(timeout=2.0)
            build_done.set()
        return {
            "mm_hashes": {"image": [c.content_hash for c in cuts]},
            "mm_placeholders": {"image": [{"offset": c.offset, "length": c.length} for c in cuts]},
            "kwargs_data": [],
        }

    class _FakeResp:
        status = 400
        request_info = SimpleNamespace(real_url="http://127.0.0.1:1/inference/v1/generate")
        history = ()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def text(self):
            return "bad-mm-request"

    class _SpySession:
        closed = False

        def post(self, url, json, **kwargs):
            if self.closed or session_closed:
                post_after_close.append(url)
                raise RuntimeError("Session is closed")
            return _FakeResp()

        async def close(self):
            nonlocal session_closed
            session_closed = True
            self.closed = True

    loop = asyncio.get_running_loop()
    loop_errors: List[dict[str, Any]] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(ctx))

    client = VLLMTeacherClient(
        "teacher",
        server_url="http://127.0.0.1:1",
        max_concurrency=4,
        max_retries=0,
        mm_feature_builder=builder,
        image_token_id=99,
        spatial_merge_size=2,
    )
    spy_session = _SpySession()
    client._sessions[loop] = spy_session  # type: ignore[assignment]
    trainer = _make_trainer(_InstantGenerator(with_images=True), client, n=2)

    async def fake_base_train(self_trainer):
        await self_trainer.generate_on_input_batch(_make_batch(1, 2))

    try:
        with patch.object(RayPPOTrainer, "train", fake_base_train):
            with pytest.raises(RuntimeError, match="400"):
                await trainer.train()

        assert build_started.is_set()
        release_build.set()
        build_done.wait(timeout=2.0)
        await asyncio.sleep(0.05)

        assert spy_session.closed
        assert not post_after_close, f"to_thread sibling posted after aclose: {post_after_close}"
        assert client._sessions == {}, f"leaked sibling reopened session after aclose: {client._sessions}"
        assert not loop_errors, f"unhandled asyncio loop errors: {loop_errors}"
    finally:
        await client.aclose()
        loop.set_exception_handler(prev_handler)


@pytest.mark.asyncio
async def test_external_cancellation_drains_siblings_and_closes_session():
    """External CancelledError on train() cancels and drains all child tasks before aclose()."""
    events: List[str] = []
    started = asyncio.Event()
    post_after_close: List[Any] = []

    class _SlowResp:
        status = 200
        request_info = SimpleNamespace(real_url="http://127.0.0.1:1/v1/completions")
        history = ()

        async def __aenter__(self):
            started.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                events.append("child_cancelled")
                raise
            return self

        async def __aexit__(self, *exc):
            return False

    class _SpySession:
        closed = False

        def post(self, url, json, **kwargs):
            if self.closed:
                post_after_close.append(url)
                raise RuntimeError("Session is closed")
            return _SlowResp()

        async def close(self):
            events.append("aclose")
            self.closed = True

    client = VLLMTeacherClient("teacher", server_url="http://127.0.0.1:1", max_concurrency=4)
    spy_session = _SpySession()
    client._sessions[asyncio.get_running_loop()] = spy_session  # type: ignore[assignment]
    trainer = _make_trainer(_InstantGenerator(), client, n=2)

    async def fake_base_train(self_trainer):
        await self_trainer.generate_on_input_batch(_make_batch(2, 2))

    with patch.object(RayPPOTrainer, "train", fake_base_train):
        task = asyncio.create_task(trainer.train())
        await asyncio.wait_for(started.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    await asyncio.sleep(0.05)
    assert spy_session.closed
    assert not post_after_close
    assert "aclose" in events
    aclose_idx = events.index("aclose")
    assert events[:aclose_idx].count("child_cancelled") >= 1, f"children not drained before aclose: {events}"


@pytest.mark.asyncio
async def test_child_cancelled_error_with_blocked_sibling_terminates_without_hang():
    """A child raising CancelledError alongside a permanently blocked sibling must cancel it and exit promptly."""
    sibling_started = asyncio.Event()
    sibling_cancelled = asyncio.Event()
    never_set = asyncio.Event()

    async def score_fn(_prompt_ids, response_ids):
        token = response_ids[0]
        if token == 1:
            await sibling_started.wait()
            raise asyncio.CancelledError("child-0-cancelled")
        sibling_started.set()
        try:
            await never_set.wait()
        except asyncio.CancelledError:
            sibling_cancelled.set()
            raise
        return [-0.1]

    trainer = _make_trainer(_InstantGenerator(), _CallbackTeacher(score_fn), n=2)
    with pytest.raises(asyncio.CancelledError, match="child-0-cancelled"):
        await asyncio.wait_for(trainer.generate_on_input_batch(_make_batch(1, 2)), timeout=1.0)

    assert sibling_cancelled.is_set(), "permanently blocked sibling must be cancelled immediately"


@pytest.mark.asyncio
async def test_simultaneous_failures_select_earliest_submitted_deterministically():
    """When multiple children fail in the same loop turn, the earliest submitted task's exception wins."""
    loop = asyncio.get_running_loop()
    loop_errors: List[dict[str, Any]] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(ctx))

    try:
        for _ in range(10):
            gate = asyncio.Event()
            row2_waiting = asyncio.Event()

            async def score_fn(_prompt_ids, response_ids):
                token = response_ids[0]
                if token == 1:
                    return [-0.1]
                if token == 2:
                    await row2_waiting.wait()
                    # Release gate so row 3 (registered earlier on gate) and row 2 fail in the same turn.
                    gate.set()
                    raise ValueError("row-2-primary")
                row2_waiting.set()
                await gate.wait()
                raise RuntimeError("row-3-secondary")

            trainer = _make_trainer(_InstantGenerator(), _CallbackTeacher(score_fn), n=3)
            with pytest.raises(ValueError, match="row-2-primary"):
                await asyncio.wait_for(trainer.generate_on_input_batch(_make_batch(1, 3)), timeout=1.0)

        await asyncio.sleep(0.02)
        assert not loop_errors, f"unhandled asyncio loop errors: {loop_errors}"
    finally:
        loop.set_exception_handler(prev_handler)


@pytest.mark.asyncio
@pytest.mark.parametrize("groups, samples", [(1, 2), (2, 1)])
async def test_primary_exception_survives_cancellation_during_row_or_group_drain(monkeypatch, groups, samples):
    """External cancellation during drain and hung siblings past deadline must preserve the primary exception."""
    monkeypatch.setattr(opd_trainer_mod, "_TASK_DRAIN_TIMEOUT_S", 0.08, raising=False)
    monkeypatch.setattr(opd_trainer_mod, "_TASK_DRAIN_CANCEL_TIMEOUT_S", 0.05, raising=False)

    drain_entered = asyncio.Event()
    drain_finished = asyncio.Event()
    sibling_ready = asyncio.Event()

    async def score_cancel_during_drain(_prompt_ids, response_ids):
        token = response_ids[0]
        if token == 1:
            await sibling_ready.wait()
            raise RuntimeError("primary-scoring-failure")
        sibling_ready.set()
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            drain_entered.set()
            await asyncio.sleep(0.03)
            drain_finished.set()
            raise
        return [-0.1]

    trainer = _make_trainer(_InstantGenerator(), _CallbackTeacher(score_cancel_during_drain), n=samples)
    outer = asyncio.create_task(trainer.generate_on_input_batch(_make_batch(groups, samples)))
    await asyncio.wait_for(drain_entered.wait(), timeout=1.0)
    outer.cancel()
    with pytest.raises(RuntimeError, match="primary-scoring-failure"):
        await asyncio.wait_for(outer, timeout=1.0)
    assert drain_finished.is_set()


@pytest.mark.asyncio
async def test_primary_exception_survives_hung_sibling_deadline(monkeypatch):
    monkeypatch.setattr(opd_trainer_mod, "_TASK_DRAIN_TIMEOUT_S", 0.08)
    monkeypatch.setattr(opd_trainer_mod, "_TASK_DRAIN_CANCEL_TIMEOUT_S", 0.05)
    release_hung = asyncio.Event()
    hung_ready = asyncio.Event()
    loop = asyncio.get_running_loop()
    loop_errors: List[dict[str, Any]] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(ctx))

    async def score_hung_sibling(_prompt_ids, response_ids):
        token = response_ids[0]
        if token == 1:
            await hung_ready.wait()
            raise RuntimeError("primary-with-hung-sibling")
        hung_ready.set()
        while not release_hung.is_set():
            try:
                await release_hung.wait()
            except asyncio.CancelledError:
                continue
        return [-0.1]

    try:
        trainer = _make_trainer(_InstantGenerator(), _CallbackTeacher(score_hung_sibling), n=2)
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="primary-with-hung-sibling"):
            await asyncio.wait_for(trainer.generate_on_input_batch(_make_batch(1, 2)), timeout=1.0)
        assert time.monotonic() - t0 < 0.6, "bounded drain did not exit promptly"
        await asyncio.sleep(0.02)
        assert not loop_errors, f"unhandled asyncio loop errors: {loop_errors}"
    finally:
        release_hung.set()
        await asyncio.sleep(0)
        loop.set_exception_handler(prev_handler)


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [False, True])
async def test_external_cancellation_never_replaced_by_child_cleanup_exception(timeout):
    started = asyncio.Event()

    async def score(_prompt_ids, _response_ids):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            raise RuntimeError("secret-child-cleanup-boom")

    trainer = _make_trainer(_InstantGenerator(), _CallbackTeacher(score))
    warnings_logged = []
    handler_id = logger.add(warnings_logged.append, level="WARNING")
    try:
        task = asyncio.create_task(trainer.generate_on_input_batch(_make_batch(1, 2)))
        await asyncio.wait_for(started.wait(), timeout=1.0)
        if timeout:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(task, timeout=0.01)
        else:
            task.cancel("step cancelled")
            with pytest.raises(asyncio.CancelledError, match="step cancelled"):
                await task
        assert any("RuntimeError" in msg for msg in warnings_logged)
        assert all("secret-child-cleanup-boom" not in msg for msg in warnings_logged)
    finally:
        logger.remove(handler_id)


def test_asyncio_run_drains_slow_cooperative_cleanup_before_shutdown(monkeypatch):
    """Exercise real asyncio.run shutdown without releasing any outstanding tasks by hand."""
    monkeypatch.setattr(opd_trainer_mod, "_TASK_DRAIN_TIMEOUT_S", 0.05)
    monkeypatch.setattr(opd_trainer_mod, "_TASK_DRAIN_CANCEL_TIMEOUT_S", 0.1)
    monkeypatch.setattr(opd_trainer_mod, "_TEACHER_CLOSE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(opd_trainer_mod, "_TEACHER_CLOSE_CANCEL_TIMEOUT_S", 0.1)
    events = []
    sibling_ready = asyncio.Event()

    async def score(_prompt_ids, response_ids):
        if response_ids[0] == 1:
            await sibling_ready.wait()
            raise RuntimeError("primary-asyncio-run-failure")
        sibling_ready.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            events.append("cleanup started")
            try:
                await asyncio.sleep(60)
            finally:
                events.append("cleanup finished")

    async def slow_aclose():
        events.append("close started")
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            events.append("close cancelled")
            raise

    async def fake_base_train(trainer):
        await trainer.generate_on_input_batch(_make_batch(2, 1))

    async def train_and_finalize():
        trainer = _make_trainer(_InstantGenerator(), _CallbackTeacher(score, aclose_fn=slow_aclose), n=1)
        with patch.object(RayPPOTrainer, "train", fake_base_train):
            with pytest.raises(RuntimeError, match="primary-asyncio-run-failure"):
                await trainer.train()
        assert asyncio.all_tasks() == {asyncio.current_task()}

    t0 = time.monotonic()
    asyncio.run(train_and_finalize())
    assert time.monotonic() - t0 < 1.0
    assert events == ["cleanup started", "cleanup finished", "close started", "close cancelled"]


@pytest.mark.asyncio
async def test_train_primary_exception_survives_aclose_error_cancellation_and_hung_close(monkeypatch):
    """OPDTrainer.train() must never mask the primary training failure or hang on aclose()."""
    monkeypatch.setattr(opd_trainer_mod, "_TEACHER_CLOSE_TIMEOUT_S", 0.05, raising=False)
    monkeypatch.setattr(opd_trainer_mod, "_TEACHER_CLOSE_CANCEL_TIMEOUT_S", 0.05, raising=False)

    async def failing_base_train(_self):
        raise RuntimeError("primary-training-failure")

    # 1. aclose() raises an ordinary exception -> primary training failure survives, fixed warning logged.
    async def failing_aclose():
        raise RuntimeError("secret-aclose-internal-boom")

    trainer1 = _make_trainer(_InstantGenerator(), _CallbackTeacher(AsyncMock(), aclose_fn=failing_aclose), n=1)
    warnings_logged: List[str] = []
    handler_id = logger.add(warnings_logged.append, level="WARNING")
    try:
        with patch.object(RayPPOTrainer, "train", failing_base_train):
            with pytest.raises(RuntimeError, match="primary-training-failure"):
                await asyncio.wait_for(trainer1.train(), timeout=1.0)
        assert any("RuntimeError" in msg for msg in warnings_logged)
        assert all("secret-aclose-internal-boom" not in msg for msg in warnings_logged)
    finally:
        logger.remove(handler_id)

    # 2. External CancelledError arrives while aclose() is running -> aclose completes and primary failure survives.
    close_started = asyncio.Event()
    close_completed = asyncio.Event()

    async def slow_aclose():
        close_started.set()
        await asyncio.sleep(0.03)
        close_completed.set()

    trainer2 = _make_trainer(_InstantGenerator(), _CallbackTeacher(AsyncMock(), aclose_fn=slow_aclose), n=1)
    with patch.object(RayPPOTrainer, "train", failing_base_train):
        task = asyncio.create_task(trainer2.train())
        await asyncio.wait_for(close_started.wait(), timeout=1.0)
        task.cancel()
        with pytest.raises(RuntimeError, match="primary-training-failure"):
            await asyncio.wait_for(task, timeout=1.0)
    assert close_completed.is_set()

    # A teacher that ignores cancellation must not hold up train() indefinitely.
    release_hung = asyncio.Event()

    async def hung_aclose():
        while not release_hung.is_set():
            try:
                await release_hung.wait()
            except asyncio.CancelledError:
                continue

    trainer3 = _make_trainer(_InstantGenerator(), _CallbackTeacher(AsyncMock(), aclose_fn=hung_aclose), n=1)
    try:
        with patch.object(RayPPOTrainer, "train", failing_base_train):
            t0 = time.monotonic()
            with pytest.raises(RuntimeError, match="primary-training-failure"):
                await asyncio.wait_for(trainer3.train(), timeout=1.0)
            assert time.monotonic() - t0 < 0.6, "bounded aclose did not return promptly"
    finally:
        release_hung.set()
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_concurrent_retry_during_aclose_cannot_reuse_closing_or_closed_session():
    """A concurrent retry waking during or after aclose() must raise cleanly and never call post() on a closing session."""
    retry_sleeping = asyncio.Event()
    resume_retry = asyncio.Event()
    post_calls_while_closing: List[int] = []
    close_started = asyncio.Event()
    allow_close_finish = asyncio.Event()
    attempt_count = 0

    class _Retry503Resp:
        status = 503
        request_info = SimpleNamespace(real_url="http://127.0.0.1:1/v1/completions")
        history = ()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def text(self):
            return "busy"

    class _SpySession:
        def __init__(self):
            self.closed = False
            self.closing = False

        def post(self, url, json, **kwargs):
            nonlocal attempt_count
            attempt_count += 1
            if self.closing or self.closed:
                post_calls_while_closing.append(attempt_count)
                raise AssertionError("retry reused a closing/closed session")
            return _Retry503Resp()

        async def close(self):
            self.closing = True
            close_started.set()
            await allow_close_finish.wait()
            self.closed = True

    client = VLLMTeacherClient("teacher", server_url="http://127.0.0.1:1", max_concurrency=2, max_retries=3)
    spy_session = _SpySession()
    loop = asyncio.get_running_loop()
    client._sessions[loop] = spy_session  # type: ignore[assignment]

    async def gated_sleep(_delay):
        retry_sleeping.set()
        await resume_retry.wait()

    with patch("skyrl.train.opd.teacher_client.asyncio.sleep", side_effect=gated_sleep):
        req_task = asyncio.create_task(client.compute_logprobs([1], [2]))
        await asyncio.wait_for(retry_sleeping.wait(), timeout=1.0)

        # Start aclose() while the retry is asleep; hold session.close() open so closing is in flight.
        close_task = asyncio.create_task(client.aclose())
        await asyncio.wait_for(close_started.wait(), timeout=1.0)

        # Wake the retry BEFORE session.close() has finished; it must refuse to reuse the closing session.
        resume_retry.set()
        with pytest.raises(RuntimeError, match="closing"):
            await asyncio.wait_for(req_task, timeout=1.0)

        allow_close_finish.set()
        await asyncio.wait_for(close_task, timeout=1.0)

    assert attempt_count == 1
    assert not post_calls_while_closing
    assert spy_session.closed
    assert client._sessions == {}


@pytest.mark.asyncio
async def test_aclose_awaits_real_foreign_running_loop_completion():
    """aclose() must schedule and await foreign running-loop session closes before returning."""
    foreign_loop = asyncio.new_event_loop()
    loop_ready = threading.Event()

    def _run_foreign_loop():
        asyncio.set_event_loop(foreign_loop)
        foreign_loop.call_soon(loop_ready.set)
        foreign_loop.run_forever()

    thread = threading.Thread(target=_run_foreign_loop, daemon=True)
    thread.start()
    assert loop_ready.wait(timeout=2.0)

    client = VLLMTeacherClient("teacher", server_url="http://127.0.0.1:1", max_concurrency=2)
    close_finished_on_foreign = threading.Event()

    try:
        # 1. Create a real aiohttp ClientSession on the foreign loop and wrap close() with a small delay
        # so fire-and-forget scheduling would return before close finishes.
        foreign_session = await asyncio.wrap_future(
            asyncio.run_coroutine_threadsafe(client._get_session(), foreign_loop)
        )
        orig_close = foreign_session.close
        close_loop_seen: List[asyncio.AbstractEventLoop] = []

        async def delayed_close():
            close_loop_seen.append(asyncio.get_running_loop())
            await asyncio.sleep(0.05)
            await orig_close()
            close_finished_on_foreign.set()

        foreign_session.close = delayed_close  # type: ignore[method-assign]

        # Also create a real session on the current loop.
        local_session = await client._get_session()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            await asyncio.wait_for(client.aclose(), timeout=2.0)
            # Must ALREADY be closed on its owning foreign loop immediately when aclose() returns.
            assert close_loop_seen == [foreign_loop], f"foreign session closed on wrong loop: {close_loop_seen}"
            assert close_finished_on_foreign.is_set(), "aclose() returned before foreign-loop session finished closing"
            assert foreign_session.closed
            assert local_session.closed
            assert client._sessions == {}
            foreign_session = None
            local_session = None
            gc.collect()

        unclosed = [w for w in caught if "Unclosed" in str(w.message)]
        assert not unclosed, [str(w.message) for w in unclosed]
    finally:
        foreign_loop.call_soon_threadsafe(foreign_loop.stop)
        thread.join(timeout=2.0)
        foreign_loop.close()


@pytest.mark.asyncio
async def test_vllm_client_connector_trust_env_and_aclose_isolation(monkeypatch):
    """Pin connector options and isolate failed session closes for later retry."""
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")

    connector_calls: List[dict[str, Any]] = []
    real_tcp_connector = aiohttp.TCPConnector

    def spy_tcp_connector(*args, **kwargs):
        connector_calls.append(kwargs)
        return real_tcp_connector(*args, **kwargs)

    client = VLLMTeacherClient("teacher", server_url="http://127.0.0.1:1", max_concurrency=7)
    with patch("skyrl.train.opd.teacher_client.aiohttp.TCPConnector", side_effect=spy_tcp_connector):
        session = await client._get_session()
    try:
        assert len(connector_calls) == 1
        assert connector_calls[0]["limit"] == 7
        assert connector_calls[0]["enable_cleanup_closed"] is True
        assert isinstance(session.connector, real_tcp_connector)
        assert session.connector.limit == 7
        assert session.trust_env is False
    finally:
        await client.aclose()

    closed_loop = asyncio.new_event_loop()
    closed_loop.close()
    closed_loop_session = MagicMock(closed=False, close=AsyncMock())
    running_loop = asyncio.get_running_loop()
    failing_session = MagicMock(closed=False, close=AsyncMock(side_effect=RuntimeError("close boom")))
    client2 = VLLMTeacherClient("teacher", server_url="http://127.0.0.1:1")
    client2._sessions = {closed_loop: closed_loop_session, running_loop: failing_session}
    warnings_logged = []
    handler_id = logger.add(warnings_logged.append, level="WARNING")
    try:
        await client2.aclose()
        closed_loop_session.close.assert_not_awaited()
        failing_session.close.assert_awaited_once()
        assert any("already-closed" in msg for msg in warnings_logged)
        assert any("RuntimeError" in msg for msg in warnings_logged)
        assert client2._sessions[running_loop] is failing_session
    finally:
        logger.remove(handler_id)


@pytest.mark.asyncio
async def test_stopped_loop_with_pending_work_keeps_session_for_owner_retry():
    client = VLLMTeacherClient("teacher", server_url="http://127.0.0.1:1")
    owner = asyncio.new_event_loop()
    session = await asyncio.to_thread(owner.run_until_complete, client._get_session())
    pending = owner.create_task(asyncio.sleep(0))

    async def finish():
        await pending
        await client.aclose()

    try:
        await client.aclose()
        assert not pending.done()
        assert client._sessions[owner] is session
        assert not session.closed
    finally:
        await asyncio.to_thread(owner.run_until_complete, finish())
        owner.close()
    assert session.closed
    assert client._sessions == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_before_close", [False, True])
async def test_aclose_on_owner_loop_with_pooled_connection(stop_before_close):
    """Both normal and fallback cleanup finish on the owner loop before it is closed."""

    async def handle_completions(request: web.Request) -> web.Response:
        return web.json_response({"choices": [{"prompt_logprobs": [None, {"2": {"logprob": -0.25}}]}]})

    app = web.Application()
    app.router.add_post("/v1/completions", handle_completions)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    client = VLLMTeacherClient("teacher", server_url=f"http://127.0.0.1:{port}", max_retries=0)
    owner = asyncio.new_event_loop()
    warnings_logged = []
    handler_id = logger.add(warnings_logged.append, level="WARNING")
    close_loops = []

    async def score():
        assert await client.compute_logprobs([1], [2]) == [-0.25]
        session = client._sessions[owner]
        connector = session.connector
        orig_close = session.close

        async def tracked_close():
            close_loops.append(asyncio.get_running_loop())
            await orig_close()

        session.close = tracked_close
        if not stop_before_close:
            await client.aclose()
        return session, connector

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            session, connector = await asyncio.to_thread(owner.run_until_complete, score())
            if stop_before_close:
                assert not owner.is_running() and not session.closed
                await client.aclose()
                assert any("stopped" in msg for msg in warnings_logged)
            assert close_loops == [owner]
            assert session.closed and connector.closed
            assert client._sessions == {}
            owner.close()
            del session, connector
            gc.collect()
        assert not [w for w in caught if "unclosed" in str(w.message).lower()]
    finally:
        logger.remove(handler_id)
        if not owner.is_closed():
            await asyncio.to_thread(owner.run_until_complete, client.aclose())
            owner.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_real_loopback_aiohttp_failure_has_zero_unclosed_warnings():
    """End-to-end real aiohttp loopback test: 400 + 503 retry + slow sibling -> single error, zero warnings/loop errors."""
    slow_entered = asyncio.Event()
    retry_entered = asyncio.Event()

    async def handle_completions(request: web.Request) -> web.Response:
        body = await request.json()
        token = body["prompt"][-1]
        if token == 1:
            await asyncio.wait_for(asyncio.gather(slow_entered.wait(), retry_entered.wait()), timeout=2.0)
            return web.Response(status=400, text="bad prompt")
        if token == 2:
            retry_entered.set()
            return web.Response(status=503, text="overloaded")
        slow_entered.set()
        await asyncio.sleep(5.0)
        return web.json_response({"choices": [{"prompt_logprobs": [None, {str(token): {"logprob": -0.1}}]}]})

    app = web.Application()
    app.router.add_post("/v1/completions", handle_completions)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    loop = asyncio.get_running_loop()
    loop_errors: List[dict[str, Any]] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(ctx))
    orig_sleep = asyncio.sleep

    async def fast_retry_sleep(delay, *args, **kwargs):
        if 0.4 <= delay <= 10.0 and delay != 5.0:
            return await orig_sleep(0.05)
        return await orig_sleep(delay, *args, **kwargs)

    try:
        client = VLLMTeacherClient(
            "teacher",
            server_url=f"http://127.0.0.1:{port}",
            max_concurrency=3,
            max_retries=2,
            request_timeout_s=10.0,
        )
        trainer = _make_trainer(_InstantGenerator(), client, n=2)

        async def fake_base_train(self_trainer):
            await self_trainer.generate_on_input_batch(_make_batch(2, 2))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            with (
                patch.object(RayPPOTrainer, "train", fake_base_train),
                patch("skyrl.train.opd.teacher_client.asyncio.sleep", side_effect=fast_retry_sleep),
            ):
                with pytest.raises(RuntimeError, match="400"):
                    await trainer.train()
            await orig_sleep(0.1)
            gc.collect()

        unclosed = [w for w in caught if "Unclosed" in str(w.message)]
        assert not unclosed, [str(w.message) for w in unclosed]
        assert not loop_errors, f"unhandled asyncio loop errors: {loop_errors}"
        assert slow_entered.is_set()
    finally:
        loop.set_exception_handler(prev_handler)
        await runner.cleanup()
