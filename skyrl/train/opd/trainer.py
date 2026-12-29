"""The OPD trainer: ``RayPPOTrainer`` plus teacher scoring. Works with any ``GeneratorInterface``.

- ``generate_on_input_batch`` runs one ``generator.generate`` call per prompt group concurrently and scores
  each group under the teacher as soon as its rollouts are back, so only the last groups to finish wait on the
  teacher. The base ``generate`` then logs the rollout metrics and validates the output, as for any trainer.
- ``postprocess_generator_output`` zeroes the rewards in pure mode, after their metrics are logged.
- ``convert_to_training_input`` pads the teacher logprobs into the batch, right-aligned like ``rollout_logprobs``.
- ``compute_advantages_and_returns`` subtracts ``kl_coef * (action_log_probs - teacher_logprobs)`` on trainable
  tokens, after the configured advantage estimator.
"""

import asyncio
import inspect
import time
from typing import Any, List, Optional, Tuple

import torch
from loguru import logger
from tqdm.asyncio import tqdm

from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch
from skyrl.train.generators.base import GeneratorInput, GeneratorOutput
from skyrl.train.generators.utils import concatenate_generator_outputs
from skyrl.train.opd.teacher_client import TeacherLogprobClient
from skyrl.train.opd.utils import (
    TEACHER_LOGPROBS_KEY,
    apply_opd_to_advantages,
    pad_teacher_logprobs,
    split_generator_input,
)
from skyrl.train.trainer import RayPPOTrainer

_TASK_DRAIN_TIMEOUT_S: float = 10.0
_TASK_DRAIN_CANCEL_TIMEOUT_S: float = 1.0
_TEACHER_CLOSE_TIMEOUT_S: float = 10.0
_TEACHER_CLOSE_CANCEL_TIMEOUT_S: float = 2.0


def _consume_task_exception(task: asyncio.Task) -> None:
    if not task.cancelled():
        exc = task.exception()
        if exc is not None:
            logger.warning(f"cancelled OPD task raised after drain timeout: {type(exc).__name__}")


def _task_failure(task: asyncio.Task) -> Optional[BaseException]:
    """Return the task's exception or exact ``CancelledError``, or ``None`` if it succeeded."""
    if task.cancelled():
        try:
            task.result()
        except asyncio.CancelledError as exc:
            return exc
    return task.exception()


async def _wait_bounded(tasks: List[asyncio.Task], timeout: float) -> Optional[asyncio.CancelledError]:
    """Wait through caller cancellation without resetting the deadline or cancelling the children."""
    deadline = time.monotonic() + timeout
    cancelled = None
    while any(not task.done() for task in tasks):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            await asyncio.wait(tasks, timeout=remaining)
            break
        except asyncio.CancelledError as exc:
            if cancelled is None:
                cancelled = exc
    return cancelled


async def _cancel_and_drain(tasks: List[asyncio.Task], primary_task: Optional[asyncio.Task]) -> None:
    """Give siblings a bounded cleanup window, then interrupt slow cooperative cleanup."""
    for timeout in (_TASK_DRAIN_TIMEOUT_S, _TASK_DRAIN_CANCEL_TIMEOUT_S):
        pending = [task for task in tasks if not task.done()]
        if not pending:
            break
        for task in pending:
            task.cancel()
        await _wait_bounded(pending, timeout)

    for task in tasks:
        if not task.done():
            task.add_done_callback(_consume_task_exception)
            logger.warning("timed out draining a cancelled OPD task")
        elif not task.cancelled():
            exc = task.exception()
            if exc is not None and task is not primary_task:
                logger.warning(f"cancelled OPD task raised during cleanup: {type(exc).__name__}")


async def _gather_or_cancel(
    coros,
    *,
    failures: Optional[dict[asyncio.Task, BaseException]] = None,
    tqdm_kwargs: Optional[dict] = None,
) -> List[Any]:
    """Cancel and drain siblings on the first failure, including caller or child cancellation."""
    coro_list = list(coros)
    if not coro_list:
        return []
    pbar = tqdm(total=len(coro_list), **tqdm_kwargs) if tqdm_kwargs is not None else None
    tasks: List[asyncio.Task] = []
    primary_task = None
    try:
        for coro in coro_list:
            tasks.append(asyncio.create_task(coro))

        task_index = {task: idx for idx, task in enumerate(tasks)}
        pending = set(tasks)
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in sorted(done, key=task_index.__getitem__):
                failure = _task_failure(task)
                if failure is not None:
                    primary_task = task
                    if failures is not None:
                        failures[asyncio.current_task()] = failure
                    raise failure
            if pbar is not None:
                pbar.update(len(done))
        return [task.result() for task in tasks]
    except BaseException as exc:
        # A group may already be draining a failed row. Only failures selected before
        # we initiate cancellation count, never exceptions raised by child cleanup.
        earlier_failure = None
        if isinstance(exc, asyncio.CancelledError) and primary_task is None and failures:
            for task in tasks:
                if task in failures:
                    primary_task = task
                    earlier_failure = failures[task]
                    break
        await _cancel_and_drain(tasks, primary_task)
        if earlier_failure is not None:
            raise earlier_failure from None
        raise
    finally:
        for coro in coro_list[len(tasks) :]:
            coro.close()
        if pbar is not None:
            pbar.close()


class OPDTrainer(RayPPOTrainer):
    """``RayPPOTrainer`` for on-policy distillation. Works with any ``GeneratorInterface``."""

    def __init__(self, *args, teacher_client: Optional[TeacherLogprobClient], **kwargs):
        super().__init__(*args, **kwargs)
        assert teacher_client is not None
        self.teacher_client: TeacherLogprobClient = teacher_client
        # One progress bar per group would flood the console. SkyRLGymGenerator.generate takes
        # `disable_tqdm` for exactly this; other generators may not (same check as the fully-async trainer).
        self._generate_kwargs = (
            {"disable_tqdm": True} if "disable_tqdm" in inspect.signature(self.generator.generate).parameters else {}
        )

    async def _close_teacher_client(self) -> Optional[asyncio.CancelledError]:
        try:
            close_task = asyncio.ensure_future(self.teacher_client.aclose())
        except Exception as exc:
            logger.warning(f"teacher client close failed: {type(exc).__name__}")
            return None
        cancelled = await _wait_bounded([close_task], _TEACHER_CLOSE_TIMEOUT_S)
        if not close_task.done():
            logger.warning("teacher client close timed out")
            close_task.cancel()
            during_cancel = await _wait_bounded([close_task], _TEACHER_CLOSE_CANCEL_TIMEOUT_S)
            cancelled = cancelled or during_cancel

        if not close_task.done():
            close_task.cancel()
            close_task.add_done_callback(_consume_task_exception)
            logger.warning("timed out waiting for teacher client close after cancellation")
        elif close_task.cancelled():
            logger.warning("teacher client close was cancelled")
        elif (exc := close_task.exception()) is not None:
            logger.warning(f"teacher client close failed: {type(exc).__name__}")
        return cancelled

    async def train(self):
        """Close the teacher client's network sessions after the training loop terminates."""
        primary_exc: Optional[BaseException] = None
        try:
            await super().train()
        except BaseException as exc:
            primary_exc = exc
            raise
        finally:
            cancelled_exc = await self._close_teacher_client()
            if cancelled_exc is not None and primary_exc is None:
                raise cancelled_exc

    async def generate_on_input_batch(self, input_batch: GeneratorInput) -> GeneratorOutput:
        """Generate every prompt's group concurrently; score each group under the teacher as it finishes.

        Eval batches take the base path: one ``generator.generate`` call, no teacher.
        """
        batch_metadata = input_batch.get("batch_metadata")
        if batch_metadata is not None and batch_metadata.training_phase != "train":
            return await super().generate_on_input_batch(input_batch)

        groups = split_generator_input(input_batch, self.cfg.generator.n_samples_per_prompt)
        rollout_done_times: List[float] = []
        teacher_times: List[float] = []
        failures: dict[asyncio.Task, BaseException] = {}

        async def generate_and_score(group: GeneratorInput) -> GeneratorOutput:
            output: GeneratorOutput = await self.generator.generate(group, **self._generate_kwargs)
            rollout_done = time.monotonic()
            pixels = output.get("pixel_values")
            grids = output.get("image_grid_thw")
            if (pixels is None) != (grids is None):
                raise ValueError("pixel_values and image_grid_thw must be supplied together")
            if (
                pixels is not None
                and grids is not None
                and not (len(pixels) == len(grids) == len(output["response_ids"]))
            ):
                raise ValueError("vision fields must have one entry per response")

            async def score(i, prompt_ids, response_ids):
                if pixels is not None and grids is not None:
                    if (pixels[i] is None) != (grids[i] is None):
                        raise ValueError("each image row requires both pixels and grids")
                    if grids[i] is not None and len(grids[i]) > 0:
                        return await self.teacher_client.compute_logprobs(
                            prompt_ids, response_ids, mm_inputs={"pixel_values": pixels[i], "image_grid_thw": grids[i]}
                        )
                    if pixels[i] is not None and len(pixels[i]):
                        raise ValueError("pixel_values provided without image grids")
                return await self.teacher_client.compute_logprobs(prompt_ids, response_ids)

            rows = zip(output["prompt_token_ids"], output["response_ids"], strict=True)
            output[TEACHER_LOGPROBS_KEY] = await _gather_or_cancel(
                (score(i, *row) for i, row in enumerate(rows)), failures=failures
            )
            rollout_done_times.append(rollout_done)
            teacher_times.append(time.monotonic() - rollout_done)
            return output

        outputs = await _gather_or_cancel(
            (generate_and_score(group) for group in groups),
            failures=failures,
            tqdm_kwargs={
                "desc": "Generating and scoring groups",
                "miniters": max(1, len(groups) // 10),
                "mininterval": 5,
            },
        )
        done = time.monotonic()

        self.all_metrics["opd/teacher_time_per_group_mean"] = (
            sum(teacher_times) / len(teacher_times) if teacher_times else 0.0
        )
        # The only teacher cost the overlap cannot hide: the groups still being scored after the last
        # rollout of the batch came back.
        self.all_metrics["opd/teacher_time_exposed"] = done - max(rollout_done_times) if rollout_done_times else 0.0
        # One output in input order, with the rollout metrics re-aggregated over the whole batch and
        # `teacher_logprobs` kept as one more per-row list. `generate` logs and validates it.
        return concatenate_generator_outputs(outputs, step_wise=self.cfg.generator.step_wise_trajectories)

    @torch.no_grad()
    def postprocess_generator_output(
        self, generator_output: GeneratorOutput, uids: List[str]
    ) -> Tuple[GeneratorOutput, List[str]]:
        generator_output, uids = super().postprocess_generator_output(generator_output, uids)
        if not self.cfg.trainer.algorithm.opd.use_task_reward:
            # Pure OPD: the estimator sees zeros, so A_rl = 0 and the advantage is the teacher term
            # alone. super() already logged the verifier's pass rate (reward/avg_pass_at_n) from the
            # real rewards, which stays a free diagnostic for pure runs.
            generator_output["rewards"] = [[0.0] * len(reward) for reward in generator_output["rewards"]]
        return generator_output, uids

    def convert_to_training_input(self, generator_output: GeneratorOutput, uids: List[str]) -> TrainingInputBatch:
        teacher_logprobs = generator_output.pop(TEACHER_LOGPROBS_KEY, None)
        if teacher_logprobs is None:
            raise RuntimeError(
                f"GeneratorOutput has no {TEACHER_LOGPROBS_KEY!r}: rollouts must come from "
                "OPDTrainer.generate_on_input_batch"
            )
        batch = super().convert_to_training_input(generator_output, uids)
        batch[TEACHER_LOGPROBS_KEY] = pad_teacher_logprobs(
            teacher_logprobs, batch["response_mask"], batch.metadata.get("pad_size", 0)
        )
        return batch

    @torch.no_grad()
    def compute_advantages_and_returns(self, data: TrainingInputBatch) -> TrainingInputBatch:
        data = super().compute_advantages_and_returns(data)  # the configured estimator; moves data to CPU
        teacher_logprobs: torch.Tensor = data.pop(TEACHER_LOGPROBS_KEY)  # never shipped to the workers
        action_log_probs = data["action_log_probs"]
        if action_log_probs is None:
            raise RuntimeError(
                "action_log_probs is None: the policy forward pass was skipped, but the OPD term needs the "
                "old-policy logprobs (see validate_opd_cfg)"
            )
        advantages, metrics = apply_opd_to_advantages(
            advantages=data["advantages"],
            action_log_probs=action_log_probs,
            teacher_logprobs=teacher_logprobs.to(action_log_probs.device),
            loss_mask=data["loss_mask"],
            kl_coef=self.cfg.trainer.algorithm.opd.kl_coef,
        )
        data["advantages"] = advantages
        self.all_metrics.update(metrics)
        return data
