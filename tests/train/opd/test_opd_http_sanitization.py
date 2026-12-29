"""Red-first HTTP error, retry, redirect, numeric, and header sanitization tests (patch 0034)."""

from __future__ import annotations

import logging
import socket
import traceback
from typing import Any, List
from unittest.mock import patch

import aiohttp
import pytest
import torch
from aiohttp import web
from loguru import logger

from skyrl.train.opd.teacher_client import (
    SkyRLTeacherClient,
    TeacherLogprobClient,
    VLLMTeacherClient,
    _vllm_prompt_logprob,
    normalize_server_url,
)

SENTINEL_TAG = "sentinel-endpoint-tag-0034"
SENTINEL_BODY = "SENTINEL_SECRET_RESPONSE_BODY_0034"
SENTINEL_REDIRECT = "sentinel-redirect-target-0034"
SENTINEL_KEY = "http://sentinel-key/secret"
SENTINEL_BAD_FLOAT = "sentinel-bad-float"
SENTINEL_UNICODE_CRED = "p\u0100ss-sentinel-cred-0034"
SENTINEL_COOKIE_NAME = "bad sentinel-cookie-secret-0034"
SENTINEL_COOKIE_VAL = "sentinel-cookie-replay-0034"


def _assert_no_leak(exc: BaseException, logs: List[str], *forbidden: str) -> None:
    tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    combined = "\n".join([str(exc), repr(exc.__cause__), repr(exc.__context__), tb_text, *logs])
    for needle in forbidden:
        assert needle not in combined, f"leaked {needle!r} in diagnostics:\n{combined}"
    assert len(str(exc)) < 300, f"unbounded exception message ({len(str(exc))} chars): {str(exc)[:200]!r}"


def _mm_inputs() -> dict[str, Any]:
    return {
        "pixel_values": torch.ones(8, 2, dtype=torch.float32),
        "image_grid_thw": torch.tensor([[1, 2, 4]]),
    }


def _mm_builder(cuts):
    return {
        "mm_hashes": {"image": [c.content_hash for c in cuts]},
        "mm_placeholders": {"image": [{"offset": c.offset, "length": c.length} for c in cuts]},
        "kwargs_data": [],
    }


def test_normalize_server_url_trailing_v1_does_not_leak_url():
    bad_url = f"http://127.0.0.1:9999/{SENTINEL_TAG}/v1"
    with pytest.raises(ValueError, match="trailing /v1") as exc_info:
        normalize_server_url(bad_url)
    _assert_no_leak(exc_info.value, [], SENTINEL_TAG, "127.0.0.1:9999")


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("use_mm", [False, True])
async def test_redirects_refused_without_retry_or_url_leak(status: int, use_mm: bool):
    hits: List[str] = []
    redirect_target_hits: List[str] = []

    async def handle_redirect(request: web.Request) -> web.Response:
        hits.append(request.path)
        return web.Response(
            status=status,
            headers={"Location": f"/{SENTINEL_REDIRECT}"},
            text=f"{SENTINEL_BODY} " + ("R" * 2048),
        )

    async def handle_target(request: web.Request) -> web.Response:
        redirect_target_hits.append(request.path)
        return web.json_response({"choices": [{"prompt_logprobs": [None, {"2": -0.1}]}]})

    app = web.Application()
    app.router.add_post(f"/{SENTINEL_TAG}/v1/completions", handle_redirect)
    app.router.add_post(f"/{SENTINEL_TAG}/inference/v1/generate", handle_redirect)
    app.router.add_route("*", f"/{SENTINEL_REDIRECT}", handle_target)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    logs: List[str] = []
    handler_id = logger.add(logs.append, level="WARNING")
    client = VLLMTeacherClient(
        "teacher",
        server_url=f"http://127.0.0.1:{port}/{SENTINEL_TAG}",
        max_retries=2,
        mm_feature_builder=_mm_builder if use_mm else None,
        image_token_id=99 if use_mm else None,
        spatial_merge_size=2 if use_mm else None,
    )
    try:
        with pytest.raises(RuntimeError, match=f"redirect.*{status}") as exc_info:
            if use_mm:
                await client.compute_logprobs([1, 99, 99], [2], mm_inputs=_mm_inputs())
            else:
                await client.compute_logprobs([1], [2])
        assert len(hits) == 1, f"redirect should not be retried, got {len(hits)} hits"
        assert not redirect_target_hits, "redirect target must never be requested"
        _assert_no_leak(exc_info.value, logs, SENTINEL_TAG, SENTINEL_BODY, SENTINEL_REDIRECT, f"127.0.0.1:{port}")
    finally:
        logger.remove(handler_id)
        await client.aclose()
        await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,expected_hits",
    [
        (400, 1),
        (404, 1),
        (500, 3),
        (503, 3),
    ],
)
async def test_http_error_and_retry_exhaustion_sanitize_url_and_body(status: int, expected_hits: int):
    hits = 0

    async def handle_err(request: web.Request) -> web.Response:
        nonlocal hits
        hits += 1
        return web.Response(status=status, text=f"{SENTINEL_BODY} " + ("X" * 4096))

    app = web.Application()
    app.router.add_post(f"/{SENTINEL_TAG}/v1/completions", handle_err)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    logs: List[str] = []
    handler_id = logger.add(logs.append, level="WARNING")
    client = VLLMTeacherClient(
        "teacher",
        server_url=f"http://127.0.0.1:{port}/{SENTINEL_TAG}",
        max_retries=2,
    )
    try:

        async def _no_sleep(_delay: float) -> None:
            return None

        with patch("skyrl.train.opd.teacher_client.asyncio.sleep", side_effect=_no_sleep):
            with pytest.raises(RuntimeError, match=str(status)) as exc_info:
                await client.compute_logprobs([1], [2])
        assert hits == expected_hits
        _assert_no_leak(exc_info.value, logs, SENTINEL_TAG, SENTINEL_BODY, f"127.0.0.1:{port}", "XXXX")
    finally:
        logger.remove(handler_id)
        await client.aclose()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_connection_error_retry_exhaustion_sanitizes_url():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        unused_port = sock.getsockname()[1]

    logs: List[str] = []
    handler_id = logger.add(logs.append, level="WARNING")
    client = VLLMTeacherClient(
        "teacher",
        server_url=f"http://127.0.0.1:{unused_port}/{SENTINEL_TAG}",
        max_retries=1,
        request_timeout_s=2.0,
    )
    try:

        async def _no_sleep(_delay: float) -> None:
            return None

        with patch("skyrl.train.opd.teacher_client.asyncio.sleep", side_effect=_no_sleep):
            with pytest.raises(RuntimeError, match="failed after 2 attempt") as exc_info:
                await client.compute_logprobs([1], [2])
        _assert_no_leak(exc_info.value, logs, SENTINEL_TAG, f"127.0.0.1:{unused_port}")
    finally:
        logger.remove(handler_id)
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content_type,body_text",
    [
        ("application/json", "{" + SENTINEL_BODY + ("B" * 2048)),
        ("text/plain", f"<html>{SENTINEL_BODY} " + ("C" * 2048) + "</html>"),
        ("application/json", f'["{SENTINEL_BODY}"]'),
    ],
)
async def test_malformed_json_does_not_retry_or_leak(content_type: str, body_text: str):
    hits = 0

    async def handle_bad_json(request: web.Request) -> web.Response:
        nonlocal hits
        hits += 1
        return web.Response(status=200, content_type=content_type, text=body_text)

    app = web.Application()
    app.router.add_post(f"/{SENTINEL_TAG}/v1/completions", handle_bad_json)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    logs: List[str] = []
    handler_id = logger.add(logs.append, level="WARNING")
    client = VLLMTeacherClient(
        "teacher",
        server_url=f"http://127.0.0.1:{port}/{SENTINEL_TAG}",
        max_retries=2,
    )
    try:
        with pytest.raises(RuntimeError) as exc_info:
            await client.compute_logprobs([1], [2])
        assert hits == 1, f"malformed JSON must not be retried, got {hits} hits"
        _assert_no_leak(exc_info.value, logs, SENTINEL_TAG, SENTINEL_BODY, f"127.0.0.1:{port}", "BBBB", "CCCC")
    finally:
        logger.remove(handler_id)
        await client.aclose()
        await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {
            "choices": [],
            SENTINEL_KEY: f"{SENTINEL_BODY} " + ("Z" * 4096),
        },
        {
            "choices": [SENTINEL_BODY],
            SENTINEL_KEY: "value",
        },
        {
            SENTINEL_KEY: "no-choices-key",
        },
    ],
)
async def test_missing_choices_response_sanitizes_body_and_keys(payload: dict[str, Any]):
    async def handle_no_choices(request: web.Request) -> web.Response:
        return web.json_response(payload)

    app = web.Application()
    app.router.add_post(f"/{SENTINEL_TAG}/v1/completions", handle_no_choices)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    logs: List[str] = []
    handler_id = logger.add(logs.append, level="WARNING")
    client = VLLMTeacherClient(
        "teacher",
        server_url=f"http://127.0.0.1:{port}/{SENTINEL_TAG}",
        max_retries=1,
    )
    try:
        with pytest.raises(RuntimeError, match="missing choices") as exc_info:
            await client.compute_logprobs([1], [2])
        _assert_no_leak(
            exc_info.value,
            logs,
            SENTINEL_KEY,
            "sentinel-key",
            SENTINEL_TAG,
            SENTINEL_BODY,
            f"127.0.0.1:{port}",
            "ZZZZ",
        )
    finally:
        logger.remove(handler_id)
        await client.aclose()
        await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entry",
    [
        {"2": {"logprob": SENTINEL_BAD_FLOAT}},
        {"2": SENTINEL_BAD_FLOAT},
    ],
)
async def test_malformed_string_logprob_does_not_leak_value(entry: dict[str, Any]):
    async def handle_bad_logprob(request: web.Request) -> web.Response:
        return web.json_response({"choices": [{"prompt_logprobs": [None, entry]}]})

    app = web.Application()
    app.router.add_post(f"/{SENTINEL_TAG}/v1/completions", handle_bad_logprob)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    logs: List[str] = []
    handler_id = logger.add(logs.append, level="WARNING")
    client = VLLMTeacherClient(
        "teacher",
        server_url=f"http://127.0.0.1:{port}/{SENTINEL_TAG}",
        max_retries=1,
    )
    try:
        with pytest.raises(RuntimeError, match="non-numeric logprob") as exc_info:
            await client.compute_logprobs([1], [2])
        _assert_no_leak(exc_info.value, logs, SENTINEL_BAD_FLOAT, SENTINEL_TAG, f"127.0.0.1:{port}")
    finally:
        logger.remove(handler_id)
        await client.aclose()
        await runner.cleanup()

    # Also verify SkyRLTeacherClient rejects malformed string logprobs without leaking the raw string.
    class _FakeRemote:
        async def sample(self, _payload):
            return {"prompt_logprobs": [None, SENTINEL_BAD_FLOAT]}

    skyrl_client = SkyRLTeacherClient(_FakeRemote())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="non-numeric logprob") as exc_info:
        await skyrl_client.compute_logprobs([1], [2])
    _assert_no_leak(exc_info.value, [], SENTINEL_BAD_FLOAT)


@pytest.mark.parametrize("value", [-1e100, 1e39])
def test_logprob_must_be_finite_in_float32(value):
    with pytest.raises(RuntimeError, match="non-finite logprob") as exc_info:
        _vllm_prompt_logprob({"2": {"logprob": value}}, 2)
    assert str(exc_info.value) == "teacher returned a non-finite logprob in float32"
    assert exc_info.value.__context__ is None
    assert exc_info.value.__cause__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_bool", [True, False])
async def test_boolean_logprob_and_bool_token_id_rejected(bad_bool: bool):
    """JSON booleans must be rejected (never silently converted to 1.0/0.0), and bool token keys/ids rejected."""

    async def handle_bool_logprob(request: web.Request) -> web.Response:
        return web.json_response({"choices": [{"prompt_logprobs": [None, {"2": {"logprob": bad_bool}}]}]})

    app = web.Application()
    app.router.add_post(f"/{SENTINEL_TAG}/v1/completions", handle_bool_logprob)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    client = VLLMTeacherClient("teacher", server_url=f"http://127.0.0.1:{port}/{SENTINEL_TAG}", max_retries=0)
    try:
        with pytest.raises(RuntimeError, match="non-numeric logprob"):
            await client.compute_logprobs([1], [2])
    finally:
        await client.aclose()
        await runner.cleanup()

    # Base TeacherLogprobClient.compute_logprobs must also reject booleans returned by any subclass.
    class _BoolTeacher(TeacherLogprobClient):
        async def _compute_logprobs(self, prompt_ids, response_ids, *, mm_inputs=None):
            return [bad_bool] * len(response_ids)  # type: ignore[list-item]

    with pytest.raises(RuntimeError, match="non-numeric logprob"):
        await _BoolTeacher().compute_logprobs([1], [2])

    # SkyRLTeacherClient must also reject booleans.
    class _FakeRemote:
        async def sample(self, _payload):
            return {"prompt_logprobs": [None, bad_bool]}

    with pytest.raises(RuntimeError, match="non-numeric logprob"):
        await SkyRLTeacherClient(_FakeRemote()).compute_logprobs([1], [2])  # type: ignore[arg-type]

    # Int-keyed dict lookup must reject bool keys colliding with 0/1 and reject bool token_id.
    assert _vllm_prompt_logprob({bad_bool: {"logprob": -0.5}}, int(bad_bool)) is None
    with pytest.raises(ValueError, match="token_id"):
        _vllm_prompt_logprob({"1": {"logprob": -0.5}}, bad_bool)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_non_latin1_url_credential_does_not_leak():
    """Non-Latin-1 URL credentials fail fast without leaking credentials."""
    logs: List[str] = []
    handler_id = logger.add(logs.append, level="WARNING")
    bad_cred_client = VLLMTeacherClient(
        "teacher",
        server_url=f"http://opd:{SENTINEL_UNICODE_CRED}@127.0.0.1:9/{SENTINEL_TAG}",
        max_retries=2,
    )
    try:
        with pytest.raises(RuntimeError, match="UnicodeEncodeError") as exc_info:
            await bad_cred_client.compute_logprobs([1], [2])
        _assert_no_leak(exc_info.value, logs, SENTINEL_UNICODE_CRED, SENTINEL_TAG, "127.0.0.1:9", "opd:")
    finally:
        logger.remove(handler_id)
        await bad_cred_client.aclose()


@pytest.mark.asyncio
async def test_malformed_cookie_is_neither_logged_nor_replayed():
    """Even the dummy cookie jar in aiohttp 3.14.3 parses malformed headers by default."""
    seen_cookies: List[str | None] = []

    async def handle_cookies(request: web.Request) -> web.Response:
        seen_cookies.append(request.headers.get("Cookie"))
        return web.json_response(
            {"choices": [{"prompt_logprobs": [None, {"2": {"logprob": -0.25}}]}]},
            headers=[
                ("Set-Cookie", "bad,probe"),
                ("Set-Cookie", "bad,probe=val"),
                ("Set-Cookie", f"{SENTINEL_COOKIE_NAME}=val"),
                ("Set-Cookie", f"sid={SENTINEL_COOKIE_VAL}"),
            ],
        )

    app = web.Application()
    app.router.add_post(f"/{SENTINEL_TAG}/v1/completions", handle_cookies)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    aiohttp_records: List[str] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            aiohttp_records.append(record.getMessage())

    capture = _CaptureHandler()
    aiohttp_logger = logging.getLogger("aiohttp")
    prev_level = aiohttp_logger.level
    aiohttp_logger.addHandler(capture)
    aiohttp_logger.setLevel(logging.WARNING)

    cookie_client = VLLMTeacherClient("teacher", server_url=f"http://localhost:{port}/{SENTINEL_TAG}", max_retries=0)
    try:
        assert await cookie_client.compute_logprobs([1], [2]) == [-0.25]
        assert await cookie_client.compute_logprobs([1], [2]) == [-0.25]
        session = await cookie_client._get_session()
        assert isinstance(session.cookie_jar, aiohttp.DummyCookieJar)
        assert seen_cookies == [None, None], f"cookies were replayed across requests: {seen_cookies}"
        joined = "\n".join(aiohttp_records)
        assert "bad,probe" not in joined
        assert SENTINEL_COOKIE_NAME not in joined, f"malformed cookie name leaked to logs: {joined}"
        assert SENTINEL_COOKIE_VAL not in joined, f"cookie value leaked to logs: {joined}"
    finally:
        aiohttp_logger.removeHandler(capture)
        aiohttp_logger.setLevel(prev_level)
        await cookie_client.aclose()
        await runner.cleanup()
