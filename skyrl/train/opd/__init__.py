"""On-policy distillation (OPD) for SkyRL.

Entry point: ``skyrl.train.entrypoints.main_opd``; read run scripts and documentation under
``examples/train/on_policy_distillation``.

- ``teacher_client``: ``TeacherLogprobClient`` (abstract base) with the launched (``SkyRLTeacherClient``
  over a ``RemoteInferenceClient``) and vLLM-URL backends.
- ``teacher_launch``: launching the teacher's vLLM deployment inside the job (``backend="skyrl"``).
- ``trainer``: ``OPDTrainer``. Its ``generate_on_input_batch`` runs one ``generator.generate`` call per prompt group
  concurrently and scores each group under the teacher as it finishes (any generator works); three
  more ``RayPPOTrainer`` overrides consume the teacher logprobs.
- ``config``: ``trainer.teacher`` and ``trainer.algorithm.opd`` blocks, ``OPDExpConfig``, ``validate_opd_cfg``.
- ``utils``: the pure helpers (batch splitting, padding, the advantage term).
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from skyrl.train.opd.config import (
        TEACHER_BACKENDS,
        OPDAlgorithmConfig,
        OPDConfig,
        OPDExpConfig,
        OPDTrainerConfig,
        TeacherConfig,
        validate_opd_cfg,
    )
    from skyrl.train.opd.teacher_client import (
        SkyRLTeacherClient,
        TeacherLogprobClient,
        VLLMTeacherClient,
    )
    from skyrl.train.opd.teacher_launch import launch_teacher
    from skyrl.train.opd.trainer import OPDTrainer
    from skyrl.train.opd.utils import (
        TEACHER_LOGPROBS_KEY,
        apply_opd_to_advantages,
        pad_teacher_logprobs,
        split_generator_input,
    )

__all__ = [
    "TEACHER_BACKENDS",
    "OPDAlgorithmConfig",
    "OPDConfig",
    "OPDExpConfig",
    "OPDTrainerConfig",
    "TeacherConfig",
    "validate_opd_cfg",
    "TEACHER_LOGPROBS_KEY",
    "SkyRLTeacherClient",
    "TeacherLogprobClient",
    "VLLMTeacherClient",
    "launch_teacher",
    "OPDTrainer",
    "apply_opd_to_advantages",
    "pad_teacher_logprobs",
    "split_generator_input",
]

_EXPORTS = {
    "TEACHER_BACKENDS": "config",
    "OPDAlgorithmConfig": "config",
    "OPDConfig": "config",
    "OPDExpConfig": "config",
    "OPDTrainerConfig": "config",
    "TeacherConfig": "config",
    "validate_opd_cfg": "config",
    "TEACHER_LOGPROBS_KEY": "utils",
    "SkyRLTeacherClient": "teacher_client",
    "TeacherLogprobClient": "teacher_client",
    "VLLMTeacherClient": "teacher_client",
    "launch_teacher": "teacher_launch",
    "OPDTrainer": "trainer",
    "apply_opd_to_advantages": "utils",
    "pad_teacher_logprobs": "utils",
    "split_generator_input": "utils",
}


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
