"""Teacher log-probability clients for on-policy distillation.

During on-policy distillation, the teacher only needs to compute the log-probability of
the student trajectory, nothing else. Therefore, the teacher can actually be treated
like an inference engine.

The ``TeacherLogprobClient`` abstract base class defines how the teacher model should
behave, including the concurrency limit, empty-response case, the length, missing-logprob and
finiteness invariants, etc. Creating a new teacher backend consists of implementing the
``_compute_logprobs`` method. Callers will use the public method, ``compute_logprobs``.

Backends:

- ``SkyRLTeacherClient``: a vLLM deployment this job launched (``trainer.teacher.backend="skyrl"``),
  driven through its ``RemoteInferenceClient``. Scoring goes through the client's ``sample()`` with
  ``include_prompt_logprobs``.
- ``VLLMTeacherClient``: supports having a teacher on an external vLLM server. Similar to the
  ``SkyRLTeacherClient``, scoring goes through the OpenAI-compatible ``/v1/completions`` with
  vLLM's ``prompt_logprobs`` parameter for text. Images use ``/inference/v1/generate``.
"""

from __future__ import annotations

import abc
import asyncio
import math
import random
import struct
import threading
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

import aiohttp
from loguru import logger

from skyrl.train.opd.mm import ImageCut, cut_row_images

if TYPE_CHECKING:
    from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import (
        RemoteInferenceClient,
    )
    from skyrl.backends.skyrl_train.inference_servers.setup import InferenceServerSetup

_HTTP_RETRY_STATUSES = {408, 409, 425, 429, 500, 502, 503, 504}
_FOREIGN_CLOSE_TIMEOUT_S: float = 5.0


async def _close_session_and_yield(session: aiohttp.ClientSession) -> None:
    await session.close()
    await asyncio.sleep(0)


def _close_on_stopped_loop(loop: asyncio.AbstractEventLoop, session: aiohttp.ClientSession, timeout: float) -> None:
    """Drive an idle owner loop in a worker thread so aiohttp can finish transport callbacks."""
    if loop.is_running() or loop.is_closed() or asyncio.all_tasks(loop):
        logger.warning("cannot safely restart teacher HTTP session loop, retry aclose() on its owning loop")
        return

    async def close():
        async with asyncio.timeout(timeout):
            await _close_session_and_yield(session)

    coro = close()
    try:
        loop.run_until_complete(coro)
    finally:
        coro.close()


class TeacherLogprobClient(abc.ABC):
    """A frozen model that can return its log-probability of each token of a given sequence."""

    def __init__(self, max_concurrency: int = 32):
        if max_concurrency <= 0:
            raise ValueError(f"max_concurrency must be positive, got {max_concurrency}")
        self._max_concurrency = max_concurrency
        # Created lazily per event loop: the generator's agent-loop tasks all share one client
        # inside the trainer's loop, and a semaphore is bound to the loop that created it.
        self._sem: Optional[asyncio.Semaphore] = None
        self._sem_loop: Optional[asyncio.AbstractEventLoop] = None

    def _semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._sem is None or self._sem_loop is not loop:
            self._sem = asyncio.Semaphore(self._max_concurrency)
            self._sem_loop = loop
        return self._sem

    async def compute_logprobs(
        self, prompt_ids: List[int], response_ids: List[int], *, mm_inputs: dict[str, Any] | None = None
    ) -> List[float]:
        """``log p_teacher(response_ids[t] | prompt_ids + response_ids[:t])`` for every ``t``.

        Returns one float per response token, in order. Empty responses return ``[]`` without a
        request. At most ``max_concurrency`` requests are in flight per client. A wrong number of
        values, a missing value or a non-finite value raises: a missing value means the teacher could
        not score the student's token id, and a NaN or infinity would poison the advantages.
        """
        if not response_ids:
            return []
        if mm_inputs:
            if set(mm_inputs) != {"pixel_values", "image_grid_thw"}:
                raise ValueError("mm_inputs requires only pixel_values and image_grid_thw")
            if not len(mm_inputs["image_grid_thw"]):
                if len(mm_inputs["pixel_values"]):
                    raise ValueError("pixel_values provided without image grids")
                mm_inputs = None
        async with self._semaphore():
            kwargs = {"mm_inputs": mm_inputs} if mm_inputs else {}
            logprobs = await self._compute_logprobs(list(prompt_ids), list(response_ids), **kwargs)
        if len(logprobs) != len(response_ids):
            raise RuntimeError(f"teacher returned {len(logprobs)} logprobs for {len(response_ids)} response tokens")
        missing = [i for i, value in enumerate(logprobs) if value is None]
        if missing:
            shown = missing[:5]
            raise RuntimeError(
                f"teacher returned no logprob for response position(s) {shown} (token ids "
                f"{[response_ids[i] for i in shown]}); the teacher's vocabulary may differ from the student's"
            )
        parsed: List[float] = []
        for value in logprobs:
            validated = _parse_logprob(value)
            assert validated is not None
            parsed.append(validated)
        return parsed

    @abc.abstractmethod
    async def _compute_logprobs(
        self, prompt_ids: List[int], response_ids: List[int], *, mm_inputs: dict[str, Any] | None = None
    ) -> List[Optional[float]]:
        """Backend-specific request. Called by ``compute_logprobs``; do not call directly.

        Must return the teacher's log-probability of each response token, in order: a float, or ``None``
        where the teacher returned no logprob for that token. ``response_ids`` is non-empty.
        """

    async def aclose(self) -> None:
        """Release network resources. The default holds none."""
        return None


def _parse_logprob(value: Any) -> Optional[float]:
    """Validate and convert a single teacher logprob without echoing raw payloads."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"teacher returned non-numeric logprob ({type(value).__name__})")
    try:
        result = float(value)
        # pad_teacher_logprobs stores the scores in a float32 tensor.
        as_float32 = struct.unpack("<f", struct.pack("<f", result))[0]
    except OverflowError:
        pass
    else:
        if math.isfinite(as_float32):
            return result
    raise RuntimeError("teacher returned a non-finite logprob in float32")


def _lookup_token_entry(entry: dict[Any, Any], token_id: int) -> Any:
    if isinstance(token_id, bool) or not isinstance(token_id, int):
        raise ValueError("token_id must be an integer")
    str_key = str(token_id)
    if str_key in entry:
        return entry[str_key]
    for key, val in entry.items():
        if not isinstance(key, bool) and isinstance(key, int) and key == token_id:
            return val
    return None


def _vllm_prompt_logprob(entry: Any, token_id: int) -> Optional[float]:
    """The logprob of ``token_id`` in one vLLM ``prompt_logprobs`` entry, or ``None`` if it has none.

    An entry is ``{token_id: {"logprob": float, "rank": int, "decoded_token": str}, ...}`` (keys are
    strings once serialized to JSON) covering the prompt token at that position plus any top-k
    alternatives requested, or ``None`` at position 0, which has no context to be scored under. The
    lookup by id works for any k, so a server configured to return more entries is fine.
    """
    if entry is None:
        return None
    if not isinstance(entry, dict):
        raise RuntimeError(f"teacher returned malformed prompt_logprobs entry ({type(entry).__name__})")
    value = _lookup_token_entry(entry, token_id)
    logprob = value.get("logprob") if isinstance(value, dict) else value
    return _parse_logprob(logprob)


def normalize_server_url(server_url: Optional[str]) -> str:
    """Validate a vLLM teacher's server root and drop a trailing slash.

    The client appends ``/v1/completions``, so a URL that already ends in ``/v1`` (the OpenAI SDK's
    ``base_url`` convention) would request ``/v1/v1/completions``; it is refused instead.
    """
    url = (server_url or "").strip().rstrip("/")
    if not url:
        raise ValueError("vLLM teacher needs a server url, e.g. http://host:8000")
    if url.endswith("/v1"):
        raise ValueError("server_url is the server root and the client appends /v1/completions; drop the trailing /v1")
    return url


class _TeacherCookieJar(aiohttp.DummyCookieJar):
    """Skip header parsing, which can log malformed cookie names even with a dummy jar."""

    def update_cookies_from_headers(self, *args, **kwargs) -> None:
        pass


class VLLMTeacherClient(TeacherLogprobClient):
    """Teacher behind one vLLM endpoint you run, scored through the OpenAI-compatible ``/v1/completions``.

    ``server_url`` is this teacher model's one endpoint: a single ``vllm serve``, a data-parallel one, or
    a router in front of several servers (SkyRL's ``serve`` entrypoint starts one and logs it as
    ``proxy_url``). Spreading requests over replicas is the endpoint's job; the client neither
    round-robins nor fails over.

    Request: integer prompt ``prompt_ids + response_ids``, ``max_tokens=1`` (vLLM refuses 0; the
    generated token is discarded), ``temperature=1.0`` and vLLM's ``prompt_logprobs=0``: zero top-k
    alternatives, so each position carries only the prompt token's own entry (vLLM always includes
    it), which is the value SkyRL's own Tinker-compatible sampling path sends for the same purpose.
    The choice's ``prompt_logprobs`` has one entry per prompt token; the last ``len(response_ids)``
    entries are looked up by the token id that was sent, so a tokenizer mismatch surfaces as a
    missing id rather than a wrong number. ``model_name`` is the served model name.

    Transport: one ``aiohttp`` session per event loop (a session is bound to the loop that created
    it); timeouts, connection errors and retryable statuses are retried on the same endpoint with
    exponential backoff.
    """

    def __init__(
        self,
        model_name: str,
        *,
        server_url: str,
        max_concurrency: int = 32,
        request_timeout_s: float = 120.0,
        max_retries: int = 3,
        mm_feature_builder: Callable[[list[ImageCut]], dict[str, Any]] | None = None,
        image_token_id: int | None = None,
        spatial_merge_size: int | None = None,
    ):
        super().__init__(max_concurrency=max_concurrency)
        if not model_name:
            raise ValueError("vLLM teacher needs the served model name, e.g. Qwen/Qwen3-32B")
        self._model_name = model_name
        self._server_url = normalize_server_url(server_url)
        self._completions_url = f"{self._server_url}/v1/completions"
        self._generate_url = f"{self._server_url}/inference/v1/generate"
        self._mm_feature_builder = mm_feature_builder
        self._image_token_id = image_token_id
        self._spatial_merge_size = spatial_merge_size
        self._headers = {"Content-Type": "application/json"}
        self._timeout = aiohttp.ClientTimeout(total=request_timeout_s)
        self._max_retries = max(0, max_retries)
        self._sessions: Dict[asyncio.AbstractEventLoop, aiohttp.ClientSession] = {}
        self._sessions_lock = threading.Lock()
        self._closing = False

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def server_url(self) -> str:
        return self._server_url

    def _pop_session(self, loop: asyncio.AbstractEventLoop, session: aiohttp.ClientSession) -> None:
        with self._sessions_lock:
            if self._sessions.get(loop) is session:
                del self._sessions[loop]

    async def _get_session(self) -> aiohttp.ClientSession:
        loop = asyncio.get_running_loop()
        with self._sessions_lock:
            if self._closing:
                raise RuntimeError("teacher client is closing")
            session = self._sessions.get(loop)
            if session is None or session.closed:
                connector = aiohttp.TCPConnector(limit=self._max_concurrency, enable_cleanup_closed=True)
                session = aiohttp.ClientSession(
                    connector=connector,
                    cookie_jar=_TeacherCookieJar(),
                    timeout=self._timeout,
                    headers=self._headers,
                    trust_env=False,
                )
                self._sessions[loop] = session
            return session

    def _endpoint_route(self, url: str) -> str:
        if url == self._generate_url:
            return "/inference/v1/generate"
        if url == self._completions_url:
            return "/v1/completions"
        return "<teacher>"

    async def _post(self, body: Dict[str, Any], *, url: str | None = None) -> Dict[str, Any]:
        """POST ``body`` to the endpoint, retrying transient failures on it with exponential backoff."""
        url = url or self._completions_url
        route = self._endpoint_route(url)
        last_failure: Optional[str] = None
        for attempt in range(self._max_retries + 1):
            if self._closing:
                raise RuntimeError("teacher client is closing")
            session = await self._get_session()
            retry_reason: Optional[str] = None
            fatal_error: Optional[str] = None
            try:
                async with session.post(url, json=body, allow_redirects=False) as resp:
                    if 300 <= resp.status < 400:
                        fatal_error = f"teacher HTTP redirect {resp.status} on {route} refused"
                    elif resp.status in _HTTP_RETRY_STATUSES:
                        retry_reason = f"HTTP {resp.status}"
                    elif resp.status >= 400:
                        fatal_error = f"teacher HTTP {resp.status} on {route}"
                    else:
                        try:
                            data = await resp.json()
                        except (aiohttp.ContentTypeError, ValueError) as exc:
                            fatal_error = f"teacher request on {route} returned invalid JSON ({type(exc).__name__})"
                        else:
                            if not isinstance(data, dict):
                                fatal_error = (
                                    f"teacher request on {route} returned non-object JSON ({type(data).__name__})"
                                )
                            else:
                                return data
            except asyncio.TimeoutError:
                retry_reason = "TimeoutError"
            except (UnicodeError, aiohttp.InvalidURL) as exc:
                fatal_error = f"teacher request on {route} failed ({type(exc).__name__})"
            except aiohttp.ClientResponseError as exc:
                if exc.status in _HTTP_RETRY_STATUSES:
                    retry_reason = f"HTTP {exc.status}"
                else:
                    fatal_error = f"teacher HTTP {exc.status} on {route}"
            except aiohttp.ClientError as exc:
                retry_reason = type(exc).__name__

            if self._closing:
                raise RuntimeError("teacher client is closing")

            if fatal_error is not None:
                raise RuntimeError(fatal_error)

            if retry_reason is not None:
                last_failure = retry_reason
                if attempt >= self._max_retries:
                    break
                delay = min(8.0, 0.5 * (2**attempt)) * (1.0 + 0.25 * random.random())
                logger.warning(f"teacher request on {route} failed ({retry_reason}); retrying in {delay:.1f}s")
                await asyncio.sleep(delay)

        raise RuntimeError(
            f"teacher request on {route} failed after {self._max_retries + 1} attempt(s): {last_failure}"
        )

    async def _compute_logprobs(
        self, prompt_ids: List[int], response_ids: List[int], *, mm_inputs: dict[str, Any] | None = None
    ) -> List[Optional[float]]:
        token_ids = prompt_ids + response_ids
        sampling = {"max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0}
        if mm_inputs:
            build = self._mm_feature_builder
            if build is None or self._image_token_id is None or self._spatial_merge_size is None:
                raise ValueError("image scoring requires mm_feature_builder, image_token_id and spatial_merge_size")
            cuts = cut_row_images(
                token_ids, **mm_inputs, image_token_id=self._image_token_id, spatial_merge_size=self._spatial_merge_size
            )
            features = await asyncio.to_thread(build, cuts)
            if set(features) != {"mm_hashes", "mm_placeholders", "kwargs_data"}:
                raise ValueError("unexpected multimodal feature keys")
            body = {
                "model": self._model_name,
                "token_ids": token_ids,
                "features": features,
                "sampling_params": sampling,
            }
            response = await self._post(body, url=self._generate_url)
            prompt_logprobs = response.get("prompt_logprobs")
        else:
            body = {"model": self._model_name, "prompt": token_ids, **sampling}
            response = await self._post(body)
            choices = response.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise RuntimeError("teacher response missing choices[0].prompt_logprobs")
            prompt_logprobs = choices[0].get("prompt_logprobs")
        if prompt_logprobs is None:
            raise RuntimeError(
                "vLLM returned no prompt_logprobs; the server must accept the prompt_logprobs completions parameter"
            )
        if not isinstance(prompt_logprobs, (list, tuple)):
            raise RuntimeError(
                f"teacher response prompt_logprobs must be a sequence ({type(prompt_logprobs).__name__})"
            )
        expected = len(token_ids)
        if len(prompt_logprobs) != expected:
            raise RuntimeError(f"vLLM returned {len(prompt_logprobs)} prompt logprobs for {expected} tokens")
        tail = list(prompt_logprobs)[-len(response_ids) :]
        return [_vllm_prompt_logprob(entry, token_id) for entry, token_id in zip(tail, response_ids)]

    async def aclose(self, *, foreign_close_timeout_s: Optional[float] = None) -> None:
        """Close sessions on their owning loops. Call before stopping any of those loops."""
        current_loop = asyncio.get_running_loop()
        timeout = _FOREIGN_CLOSE_TIMEOUT_S if foreign_close_timeout_s is None else foreign_close_timeout_s
        with self._sessions_lock:
            self._closing = True
            entries = list(self._sessions.items())
        for loop, session in entries:
            try:
                if session.closed:
                    continue
                if loop is current_loop:
                    await _close_session_and_yield(session)
                elif loop.is_closed():
                    logger.warning(
                        "cannot close teacher HTTP session on already-closed loop, call aclose() before shutdown"
                    )
                elif not loop.is_running():
                    logger.warning("teacher HTTP session loop is stopped, attempting cleanup on its owning loop")
                    await asyncio.to_thread(_close_on_stopped_loop, loop, session, timeout)
                else:
                    coro = _close_session_and_yield(session)
                    try:
                        future = asyncio.run_coroutine_threadsafe(coro, loop)
                    except Exception:
                        coro.close()
                        raise
                    await asyncio.wait_for(asyncio.wrap_future(future), timeout=timeout)
            except asyncio.TimeoutError:
                logger.warning(f"timed out after {timeout:.1f}s closing teacher HTTP session")
            except Exception as exc:
                logger.warning(f"failed to close teacher HTTP session: {type(exc).__name__}")
            finally:
                # Keep failed or interrupted closes available for a retry on the owner loop.
                if session.closed:
                    self._pop_session(loop, session)


class SkyRLTeacherClient(TeacherLogprobClient):
    """Teacher on a vLLM deployment this job launched, driven through its ``RemoteInferenceClient``.

    Scores through the client's ``sample()`` (SkyRL's Tinker-shaped route, ``/inference/v1/generate``)
    with ``include_prompt_logprobs=True``, which the client maps to vLLM's ``prompt_logprobs=0``: each
    position carries the prompt token's own logprob and nothing else. ``max_tokens=1`` because vLLM
    refuses 0; the generated token is discarded. The client answers with one entry per sent token,
    looked up by the token id that was sent, so a tokenizer mismatch surfaces as a missing entry
    (``None``) rather than a plausible-looking number. Routing through the deployment's router, the
    per-engine concurrency cap and the retry policy are the client's, the same ones the student's
    rollouts get; ``model`` is the client's ``model_name``, the name the servers were launched under.

    The client also owns the deployment it drives: ``server_setup``, the ``InferenceServerSetup`` the
    launch returned (``skyrl.train.opd.teacher_launch.launch_teacher``), is held for the client's
    lifetime because Ray terminates a non-detached actor once every handle to it is gone, and the
    setup's server groups hold the only handles to the teacher's server actors.
    """

    def __init__(
        self,
        client: "RemoteInferenceClient",
        *,
        server_setup: Optional["InferenceServerSetup"] = None,
        max_concurrency: int = 32,
    ):
        super().__init__(max_concurrency=max_concurrency)
        self._client = client
        # Keeps the teacher's server actors alive for as long as this client exists; None when the
        # caller owns the deployment.
        self._server_setup = server_setup

    @property
    def client(self) -> "RemoteInferenceClient":
        return self._client

    @property
    def server_setup(self) -> Optional["InferenceServerSetup"]:
        return self._server_setup

    async def _compute_logprobs(
        self, prompt_ids: List[int], response_ids: List[int], *, mm_inputs: dict[str, Any] | None = None
    ) -> List[Optional[float]]:
        if mm_inputs:
            raise NotImplementedError("SkyRLTeacherClient does not support image scoring")
        token_ids = prompt_ids + response_ids
        response = await self._client.sample(
            {
                "json": {
                    "prompt": {"chunks": [{"type": "encoded_text", "tokens": token_ids}]},
                    "num_samples": 1,
                    "sampling_params": {"max_tokens": 1, "temperature": 1.0},
                    "include_prompt_logprobs": True,
                }
            }
        )
        prompt_logprobs = response.get("prompt_logprobs")
        if prompt_logprobs is None:
            raise RuntimeError("the teacher deployment returned no prompt_logprobs")
        if not isinstance(prompt_logprobs, (list, tuple)):
            raise RuntimeError(
                f"the teacher deployment returned non-sequence prompt_logprobs ({type(prompt_logprobs).__name__})"
            )
        if len(prompt_logprobs) != len(token_ids):
            raise RuntimeError(
                f"the teacher deployment returned {len(prompt_logprobs)} prompt logprobs for {len(token_ids)} tokens"
            )
        tail = list(prompt_logprobs)[-len(response_ids) :]
        return [_parse_logprob(value) for value in tail]

    async def aclose(self) -> None:
        # TODO (kyuds): consider gracefully shutting down the deployment in server_setup here (router,
        # server groups, placement group) when the run ends. Today it goes down with the Ray job, like
        # the student's engines; an explicit stop would matter for a long-lived driver that runs several
        # experiments in one job, where placement groups outlive the run.
        await self._client.teardown()
