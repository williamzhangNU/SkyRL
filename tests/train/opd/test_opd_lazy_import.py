"""Check the OPD package in a process without prior trainer imports."""

import subprocess
import sys


def test_opd_config_does_not_import_trainer():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import skyrl.train.opd.config
import skyrl.train.opd as opd

deferred = {
    "skyrl.train.trainer",
    "skyrl.train.opd.trainer",
    "skyrl.train.opd.teacher_launch",
    "skyrl.train.opd.utils",
    "skyrl.train.generators",
}
assert set(opd.__all__) <= set(dir(opd))
assert opd.OPDExpConfig is opd.config.OPDExpConfig
loaded = deferred.intersection(sys.modules)
assert not loaded, loaded
assert hasattr(opd, "OPDTrainer")
assert opd.OPDTrainer is sys.modules["skyrl.train.opd.trainer"].OPDTrainer
assert all(hasattr(opd, name) for name in opd.__all__)
assert not hasattr(opd, "unknown_export")
""",
        ],
        check=True,
    )
