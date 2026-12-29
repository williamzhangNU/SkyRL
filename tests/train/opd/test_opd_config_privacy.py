"""Red-first persistent teacher config privacy tests (logs, trackers, checkpoints, env resolution; patch 0035)."""

from __future__ import annotations

import dataclasses
import io
import sys
import threading
import types
from collections import OrderedDict
from unittest.mock import MagicMock

import pytest
import torch
import yaml
from loguru import logger
from omegaconf import OmegaConf

import skyrl.train.entrypoints.main_opd as main_opd
import skyrl.train.utils.tracking as tracking_mod
from skyrl.train.config import (
    get_config_as_dict,
    get_config_as_yaml_str,
    get_sanitized_config_dict,
)
from skyrl.train.entrypoints.main_base import BasePPOExp
from skyrl.train.opd.config import OPDExpConfig, TeacherConfig, validate_opd_cfg
from skyrl.train.opd.teacher_client import TeacherLogprobClient, VLLMTeacherClient
from skyrl.train.opd.trainer import OPDTrainer
from skyrl.train.utils.tracking import Tracking
from skyrl.train.utils.utils import prepare_runtime_environment

SENTINEL_TAG = "sentinel-teacher-endpoint-0035"
SENTINEL_CRED = "tok-secret-0035"
SENTINEL_URL = f"http://opd:{SENTINEL_CRED}@127.0.0.1:9876/{SENTINEL_TAG}"
TEACHER_MODEL = "Qwen/Qwen3-32B"


class _NoopTeacher(TeacherLogprobClient):
    async def _compute_logprobs(self, prompt_ids, response_ids, *, mm_inputs=None):
        return [-0.1] * len(response_ids)


class _DummyDataset:
    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return "dummy"

    def collate_fn(self, batch):
        return batch


def _opd_cfg(ckpt_path: str = "/tmp/opd_unused_ckpt") -> OPDExpConfig:
    return OPDExpConfig.from_cli_overrides(
        [
            f"trainer.teacher.model={TEACHER_MODEL}",
            "trainer.teacher.backend=vllm",
            f"trainer.teacher.server_url={SENTINEL_URL}",
            f"trainer.ckpt_path={ckpt_path}",
            "trainer.ckpt_interval=1",
            "trainer.resume_mode=latest",
            "trainer.train_batch_size=1",
            "trainer.eval_batch_size=1",
            "trainer.policy_mini_batch_size=1",
            "trainer.epochs=1",
        ]
    )


def _assert_no_sentinel(text: str, surface: str) -> None:
    for needle in (SENTINEL_TAG, SENTINEL_CRED, "127.0.0.1:9876", SENTINEL_URL):
        assert needle not in text, f"{surface} leaked {needle!r}"


def test_startup_yaml_log_redacts_teacher_server_url_and_preserves_live_cfg():
    cfg = _opd_cfg()
    yaml_direct = get_config_as_yaml_str(cfg)
    yaml_base = BasePPOExp.get_cfg_as_str(cfg)

    for label, text in (("get_config_as_yaml_str", yaml_direct), ("BasePPOExp.get_cfg_as_str", yaml_base)):
        _assert_no_sentinel(text, label)
        parsed = yaml.safe_load(text)
        assert parsed["trainer"]["teacher"]["model"] == TEACHER_MODEL
        assert parsed["trainer"]["teacher"]["backend"] == "vllm"
        assert parsed["trainer"]["teacher"]["server_url"] is None

    # Live in-memory config must stay intact for runtime teacher client creation.
    assert cfg.trainer.teacher.server_url == SENTINEL_URL


def test_nested_dictconfig_dataclass_mapping_and_uncopyable_lock_leaf():
    """Sanitizer recursively normalizes nested DictConfig/ListConfig/dataclasses/mappings and tolerates lock leaves.

    Also verifies general-purpose get_config_as_dict behavior is NOT altered to resolve OmegaConf DictConfig.
    """
    lock = threading.Lock()
    teacher_dc = TeacherConfig(backend="vllm", model=TEACHER_MODEL, server_url=SENTINEL_URL)
    nested_oc = OmegaConf.create(
        {
            "base": SENTINEL_URL,
            "teacher": {
                "backend": "vllm",
                "model": TEACHER_MODEL,
                "server_url": "${base}",
            },
        }
    )

    @dataclasses.dataclass
    class _OpaqueConfig:
        teacher: TeacherConfig
        lock: threading.Lock
        tags: list[str]

    mixed_plain_dict = {
        "trainer": OrderedDict(
            [
                ("teacher", teacher_dc),
                ("opaque", _OpaqueConfig(teacher=teacher_dc, lock=lock, tags=["a"])),
                ("lock_leaf", lock),
                ("oc_block", nested_oc),
                ("oc_list", OmegaConf.create([{"teacher": {"server_url": SENTINEL_URL}}])),
                ("list_of_dc", [teacher_dc]),
                ("tuple_of_dc", (teacher_dc,)),
                ("tag_set", {"alpha", "beta"}),
            ]
        ),
        "flat_teacher_dc": teacher_dc,
    }

    sanitized = get_sanitized_config_dict(mixed_plain_dict)
    assert isinstance(sanitized, dict)
    assert sanitized["trainer"]["teacher"]["model"] == TEACHER_MODEL
    assert sanitized["trainer"]["teacher"]["server_url"] is None
    assert sanitized["trainer"]["opaque"]["teacher"]["server_url"] is None
    assert sanitized["trainer"]["opaque"]["lock"] == "<non-serializable>"
    assert sanitized["trainer"]["lock_leaf"] == "<non-serializable>"
    assert sanitized["trainer"]["oc_block"]["teacher"]["server_url"] is None
    assert sanitized["trainer"]["oc_block"]["base"] is None
    assert sanitized["trainer"]["oc_list"][0]["teacher"]["server_url"] is None
    assert sanitized["trainer"]["list_of_dc"][0]["server_url"] is None
    assert sanitized["trainer"]["tuple_of_dc"][0]["server_url"] is None
    assert sanitized["trainer"]["tag_set"] == {"alpha", "beta"}
    assert sanitized["flat_teacher_dc"]["server_url"] is None

    # Original live objects must not be mutated.
    assert teacher_dc.server_url == SENTINEL_URL
    assert mixed_plain_dict["trainer"]["opaque"].lock is lock
    _assert_no_sentinel(yaml.safe_dump(sanitized), "entire sanitized config")

    # General-purpose get_config_as_dict must remain unchanged (no OmegaConf resolution added to it).
    oc_cfg = OmegaConf.create({"a": 1})
    with pytest.raises(TypeError):
        get_config_as_dict(oc_cfg)  # type: ignore[arg-type]


def test_exact_endpoint_aliases_across_omegaconf_and_plain_containers():
    oc_block = OmegaConf.create(
        {
            "base": SENTINEL_URL,
            "teacher": {"server_url": "${base}"},
            "copy": "${teacher.server_url}",
            "nested": ["${teacher.server_url}"],
            "model": TEACHER_MODEL,
            "model_copy": "${model}",
        }
    )
    raw_url = "http://teacher/${name}"
    resolved_url = "http://teacher/model"
    plain_url = "http://plain"
    dataclass_url = "http://dataclass"
    cfg = {
        "aliases": [raw_url, resolved_url, plain_url, dataclass_url, SENTINEL_URL],
        "oc_block": oc_block,
        "trainer": {"teacher": {"server_url": plain_url}},
        "second": OmegaConf.create({"name": "model", "trainer": {"teacher": {"server_url": raw_url}}}),
        "third": TeacherConfig(server_url=dataclass_url),
        "different": plain_url + "/other",
    }

    sanitized = get_sanitized_config_dict(cfg)
    assert sanitized["oc_block"]["base"] is None
    assert sanitized["oc_block"]["copy"] is None
    assert sanitized["oc_block"]["nested"] == [None]
    assert sanitized["oc_block"]["model_copy"] == TEACHER_MODEL
    assert sanitized["aliases"] == [None] * 5
    assert sanitized["different"] == plain_url + "/other"
    _assert_no_sentinel(yaml.safe_dump(sanitized), "resolved aliases")
    assert oc_block["copy"] == SENTINEL_URL
    assert cfg["aliases"][0] == raw_url


def test_config_cycle_does_not_restore_raw_teacher():
    teacher = {"server_url": SENTINEL_URL}
    cfg = {"trainer": {"teacher": teacher}}
    teacher["parent"] = cfg
    sanitized = get_sanitized_config_dict(cfg)
    assert sanitized["trainer"]["teacher"] == {"server_url": None, "parent": "<cycle>"}
    _assert_no_sentinel(yaml.safe_dump(sanitized), "cyclic config")
    assert teacher["parent"] is cfg


def test_uncopyable_leaf_is_safe_for_yaml_and_checkpoint():
    lock = threading.Lock()
    cfg = {"lock": lock, "teacher": {"server_url": SENTINEL_URL}}
    sanitized = get_sanitized_config_dict(cfg)
    assert sanitized["lock"] == "<non-serializable>"
    _assert_no_sentinel(yaml.safe_dump(sanitized), "config with lock")
    checkpoint = io.BytesIO()
    torch.save(sanitized, checkpoint)
    checkpoint.seek(0)
    assert torch.load(checkpoint, map_location="cpu", weights_only=True) == sanitized
    assert cfg["lock"] is lock


def test_tracker_config_projections_redact_teacher_server_url_and_skip_unused_backends(monkeypatch):
    cfg = _opd_cfg()

    # 1. wandb via BasePPOExp.get_tracker()
    wandb_calls = []
    fake_wandb = types.ModuleType("wandb")
    fake_wandb.run = None  # type: ignore[attr-defined]
    fake_wandb.init = lambda **kwargs: wandb_calls.append(kwargs)  # type: ignore[attr-defined]
    fake_wandb.finish = lambda **kwargs: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    cfg.trainer.logger = "wandb"
    exp = BasePPOExp.__new__(BasePPOExp)
    exp.cfg = cfg
    tracker_wandb = exp.get_tracker()
    tracker_wandb._finished = True
    assert len(wandb_calls) == 1
    wandb_cfg = wandb_calls[0]["config"]
    _assert_no_sentinel(repr(wandb_cfg), "wandb.init config")
    assert wandb_cfg["trainer"]["teacher"]["model"] == TEACHER_MODEL
    assert wandb_cfg["trainer"]["teacher"]["server_url"] is None

    # 2. Direct Tracking(..., backend="swanlab", config=cfg)
    swanlab_calls = []
    fake_swanlab = types.ModuleType("swanlab")
    fake_swanlab.init = lambda **kwargs: swanlab_calls.append(kwargs)  # type: ignore[attr-defined]
    fake_swanlab.finish = lambda **kwargs: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "swanlab", fake_swanlab)

    direct_swanlab = Tracking("proj", "exp", backend="swanlab", config=cfg)
    direct_swanlab._finished = True
    assert len(swanlab_calls) == 1
    _assert_no_sentinel(repr(swanlab_calls[0]["config"]), "swanlab.init config")
    assert swanlab_calls[0]["config"]["trainer"]["teacher"]["model"] == TEACHER_MODEL
    assert swanlab_calls[0]["config"]["trainer"]["teacher"]["server_url"] is None

    # 3. Direct Tracking(..., backend="mlflow", config=...) exercising REAL _compute_mlflow_params_from_objects
    #    on both full OPDExpConfig AND a plain dict wrapping nested DictConfig + TeacherConfig dataclass!
    mlflow_logged = []
    fake_mlflow = types.ModuleType("mlflow")
    fake_mlflow.active_run = lambda: object()  # type: ignore[attr-defined]
    fake_mlflow.log_params = lambda params: mlflow_logged.append(params)  # type: ignore[attr-defined]
    fake_mlflow.end_run = lambda: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)

    direct_mlflow = Tracking("proj", "exp", backend="mlflow", config=cfg)
    direct_mlflow._finished = True
    assert len(mlflow_logged) == 1
    assert mlflow_logged[0]["trainer/teacher/model"] == TEACHER_MODEL
    assert mlflow_logged[0]["trainer/teacher/server_url"] is None
    _assert_no_sentinel(repr(mlflow_logged[0]), "mlflow full config params")

    mixed_mlflow_cfg = {
        "trainer": {
            "teacher": TeacherConfig(backend="vllm", model=TEACHER_MODEL, server_url=SENTINEL_URL),
            "nested_oc": OmegaConf.create({"teacher": {"model": TEACHER_MODEL, "server_url": SENTINEL_URL}}),
        }
    }
    mixed_mlflow = Tracking("proj", "exp", backend="mlflow", config=mixed_mlflow_cfg)  # type: ignore[arg-type]
    mixed_mlflow._finished = True
    assert len(mlflow_logged) == 2
    assert mlflow_logged[1]["trainer/teacher/model"] == TEACHER_MODEL
    assert mlflow_logged[1]["trainer/teacher/server_url"] is None
    assert mlflow_logged[1]["trainer/nested_oc/teacher/server_url"] is None
    _assert_no_sentinel(repr(mlflow_logged[1]), "mlflow mixed dict+dataclass+DictConfig params")

    # 4. Console and TensorBoard backends must NOT build sanitized config projections at all!
    sanitize_calls = 0
    orig_sanitizer = getattr(tracking_mod, "get_sanitized_config_dict", None)

    def spy_sanitizer(arg):
        nonlocal sanitize_calls
        sanitize_calls += 1
        return orig_sanitizer(arg)

    if orig_sanitizer is not None:
        monkeypatch.setattr(tracking_mod, "get_sanitized_config_dict", spy_sanitizer)

    cfg_with_lock = {"lock": threading.Lock(), "trainer": {"teacher": {"server_url": SENTINEL_URL}}}
    console_tracker = Tracking("proj", "exp", backend="console", config=cfg_with_lock)  # type: ignore[arg-type]
    console_tracker._finished = True

    class _FakeSummaryWriter:
        def __init__(self, _logdir):
            pass

        def add_scalar(self, *args, **kwargs):
            pass

        def close(self):
            pass

    fake_tb = types.ModuleType("torch.utils.tensorboard")
    fake_tb.SummaryWriter = _FakeSummaryWriter  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", fake_tb)
    tb_tracker = Tracking("proj", "exp", backend="tensorboard", config=cfg_with_lock)  # type: ignore[arg-type]
    tb_tracker._finished = True

    cfg.trainer.logger = "console"
    exp_console = BasePPOExp.__new__(BasePPOExp)
    exp_console.cfg = cfg
    tracker_from_exp = exp_console.get_tracker()
    tracker_from_exp._finished = True

    assert sanitize_calls == 0, f"unused console/tensorboard backends projected config {sanitize_calls} time(s)"

    # Live in-memory config untouched after all tracker projections.
    assert cfg.trainer.teacher.server_url == SENTINEL_URL


def test_checkpoint_trainer_state_redacts_server_url_and_preserves_resume(tmp_path):
    ckpt_dir = tmp_path / "ckpts"
    cfg = _opd_cfg(ckpt_path=str(ckpt_dir))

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
        generator=MagicMock(),
        teacher_client=_NoopTeacher(),
    )
    trainer.dispatch = MagicMock()
    trainer.dispatch.get_node_ids.return_value = []
    trainer.global_step = 7

    saved_folder = trainer.save_checkpoints()
    state_path = ckpt_dir / "global_step_7" / "trainer_state.pt"
    assert state_path.exists()

    state = torch.load(state_path, map_location="cpu", weights_only=False)
    assert state["global_step"] == 7
    _assert_no_sentinel(repr(state), "trainer_state.pt repr")
    _assert_no_sentinel(yaml.dump(state["config"]), "trainer_state.pt yaml")
    assert state["config"]["trainer"]["teacher"]["model"] == TEACHER_MODEL
    assert state["config"]["trainer"]["teacher"]["backend"] == "vllm"
    assert state["config"]["trainer"]["teacher"]["server_url"] is None

    oc = OmegaConf.create(state["config"])
    assert oc.trainer.teacher.model == TEACHER_MODEL
    assert oc.trainer.teacher.server_url is None

    assert trainer.cfg.trainer.teacher.server_url == SENTINEL_URL

    resumed_step, resumed_path = trainer.load_checkpoints()
    assert resumed_step == 7
    assert resumed_path == saved_folder
    assert trainer._resumed_from_checkpoint is True
    assert trainer.cfg.trainer.teacher.server_url == SENTINEL_URL


def test_env_var_teacher_server_url_avoids_argv_ray_runtime_env_and_persisted_artifacts(monkeypatch, tmp_path):
    """SKYRL_TEACHER_SERVER_URL resolves external vLLM URL without leaking into argv, Ray runtime_env, logs, or checkpoints."""
    monkeypatch.setenv("SKYRL_TEACHER_SERVER_URL", SENTINEL_URL)
    ckpt_dir = tmp_path / "env_ckpts"
    cli_args = [
        "main_opd.py",
        "trainer.teacher.backend=vllm",
        f"trainer.teacher.model={TEACHER_MODEL}",
        f"trainer.ckpt_path={ckpt_dir}",
        "trainer.ckpt_interval=1",
        "trainer.resume_mode=none",
        "trainer.train_batch_size=1",
        "trainer.eval_batch_size=1",
        "trainer.policy_mini_batch_size=1",
        "trainer.epochs=1",
    ]
    _assert_no_sentinel(" ".join(cli_args), "driver argv")

    # 1. Direct config validation & OPDExp.get_teacher_client() resolve SKYRL_TEACHER_SERVER_URL when omitted.
    cfg_omitted = OPDExpConfig.from_cli_overrides(cli_args[1:])
    assert cfg_omitted.trainer.teacher.server_url is None
    validate_opd_cfg(cfg_omitted)
    exp = main_opd.OPDExp.__new__(main_opd.OPDExp)
    exp.cfg = cfg_omitted
    client = exp.get_teacher_client()
    assert isinstance(client, VLLMTeacherClient)
    assert client.server_url == SENTINEL_URL

    # 2. prepare_runtime_environment must NOT export SKYRL_TEACHER_SERVER_URL into Ray runtime_env metadata or logs.
    logs: list[str] = []
    handler_id = logger.add(logs.append, level="INFO")
    try:
        env_vars = prepare_runtime_environment(cfg_omitted)
    finally:
        logger.remove(handler_id)
    assert "SKYRL_TEACHER_SERVER_URL" not in env_vars
    _assert_no_sentinel(repr(env_vars), "ray runtime_env env_vars")
    _assert_no_sentinel("\n".join(logs), "prepare_runtime_environment logs")

    # 3. main_opd.main() resolves SKYRL_TEACHER_SERVER_URL for skyrl_entrypoint.remote(cfg) without argv exposure,
    #    while sanitized config projections and saved trainer_state.pt redact it cleanly.
    captured_cfg: list[OPDExpConfig] = []
    monkeypatch.setattr(sys, "argv", cli_args)
    monkeypatch.setattr(main_opd, "validate_cfg", lambda _cfg: None)
    monkeypatch.setattr(main_opd, "initialize_ray", lambda _cfg: None)
    monkeypatch.setattr(main_opd.ray, "get", lambda ref: ref)
    monkeypatch.setattr(main_opd.skyrl_entrypoint, "remote", lambda c: captured_cfg.append(c) or "ok")

    main_opd.main()
    assert len(captured_cfg) == 1
    launched_cfg = captured_cfg[0]
    assert launched_cfg.trainer.teacher.server_url == SENTINEL_URL
    _assert_no_sentinel(get_config_as_yaml_str(launched_cfg), "launched cfg startup YAML")

    tok = MagicMock()
    tok.eos_token_id = 4
    tok.pad_token_id = 0
    trainer = OPDTrainer(
        cfg=launched_cfg,
        tracker=None,
        tokenizer=tok,
        train_dataset=_DummyDataset(),
        eval_dataset=None,
        inference_engine_client=None,
        generator=MagicMock(),
        teacher_client=_NoopTeacher(),
    )
    trainer.dispatch = MagicMock()
    trainer.dispatch.get_node_ids.return_value = []
    trainer.global_step = 3
    trainer.save_checkpoints()
    state = torch.load(ckpt_dir / "global_step_3" / "trainer_state.pt", map_location="cpu", weights_only=False)
    _assert_no_sentinel(repr(state), "env-resolved trainer_state.pt")
    assert state["config"]["trainer"]["teacher"]["server_url"] is None

    # 4. Backward compatibility: explicit CLI/config server_url still wins over SKYRL_TEACHER_SERVER_URL.
    explicit_url = "http://127.0.0.1:8123/explicit-teacher"
    cfg_explicit = OPDExpConfig.from_cli_overrides(
        [
            "trainer.teacher.backend=vllm",
            f"trainer.teacher.model={TEACHER_MODEL}",
            f"trainer.teacher.server_url={explicit_url}",
        ]
    )
    validate_opd_cfg(cfg_explicit)
    exp_explicit = main_opd.OPDExp.__new__(main_opd.OPDExp)
    exp_explicit.cfg = cfg_explicit
    assert exp_explicit.get_teacher_client().server_url == explicit_url

    # 5. backend='skyrl' ignores SKYRL_TEACHER_SERVER_URL in env.
    cfg_skyrl = OPDExpConfig.from_cli_overrides([f"trainer.teacher.model={TEACHER_MODEL}"])
    validate_opd_cfg(cfg_skyrl)

    # 6. Invalid trailing /v1 in SKYRL_TEACHER_SERVER_URL is rejected without leaking the URL.
    monkeypatch.setenv("SKYRL_TEACHER_SERVER_URL", f"{SENTINEL_URL}/v1")
    with pytest.raises(ValueError, match="trailing /v1") as exc_info:
        validate_opd_cfg(cfg_omitted)
    _assert_no_sentinel(str(exc_info.value), "validate_opd_cfg trailing /v1 error")
