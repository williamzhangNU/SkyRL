import ast
import re
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def probe(monkeypatch):
    # Isolate the Ray actor boundary so these tests need no running cluster.
    path = Path(__file__).resolve().parents[3] / "skyrl/train/utils/utils.py"
    names = {
        "_probe_bundle_placement",
        "_parse_pci_bus_id",
        "_physical_gpu_sort_key",
        "InfoActor",
    }
    nodes = [
        n for n in ast.parse(path.read_text()).body if getattr(n, "name", "") in names
    ]
    ray = Mock()
    ray.remote.return_value = lambda cls: cls
    ray.get.side_effect = lambda refs: refs
    scope = dict(
        ray=ray,
        torch=torch,
        re=re,
        subprocess=subprocess,
        Counter=Counter,
        PlacementGroupSchedulingStrategy=lambda **kw: kw[
            "placement_group_bundle_index"
        ],
        placement_group_table=lambda pg: pg,
    )
    exec(compile(ast.Module(nodes, []), str(path), "exec"), scope)
    actor = scope["InfoActor"]()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def run(rows):
        buses = {gpu: bus for _, gpu, bus in rows}

        def query(cmd, **kwargs):
            bus = buses[cmd[-1].split("=")[1]]
            return (bus or "") + "\n"

        monkeypatch.setattr(subprocess, "check_output", query)

        def options(scheduling_strategy, **kwargs):
            gpu = rows[scheduling_strategy][1]

            def remote():
                ray.get_gpu_ids.return_value = [gpu]
                return actor.get_gpu_info()

            return SimpleNamespace(
                remote=lambda: SimpleNamespace(
                    get_gpu_info=SimpleNamespace(remote=remote),
                    get_gpu_id=SimpleNamespace(remote=lambda: gpu),
                )
            )

        scope["InfoActor"] = SimpleNamespace(options=options)
        return scope["_probe_bundle_placement"](
            {
                "bundles": rows,
                "bundles_to_node_id": {i: row[0] for i, row in enumerate(rows)},
            }
        )

    return run


def test_probe_bundle_placement_sorts_by_physical_pci_not_uuid(probe):
    rows = [
        ("a", "GPU-a", "0000:10:00.0"),
        ("b", "GPU-q", None),
        ("a", "GPU-z", "0000:09:00.0"),
        ("a", "GPU-b", "00000000:0A:00.0"),
    ]
    assert probe(rows) == [
        (2, "a", "GPU-z"),
        (3, "a", "GPU-b"),
        (0, "a", "GPU-a"),
        (1, "b", "GPU-q"),
    ]


def test_probe_bundle_placement_fails_closed_when_pci_unresolved_multi_gpu(probe):
    with pytest.raises(RuntimeError, match="PCI"):
        probe([("a", "GPU-z", "0000:09:00.0"), ("a", "GPU-a", "malformed")])


def test_probe_bundle_placement_mig_deterministic_across_permutations(probe):
    rows = [
        ("a", "MIG-z", "0000:0a:00.0"),
        ("a", "MIG-b", "0000:0A:00.0"),
        ("a", "GPU-a", "0000:10:00.0"),
    ]
    for i in range(3):
        assert [gpu for _, _, gpu in probe(rows[i:] + rows[:i])] == [
            "MIG-b",
            "MIG-z",
            "GPU-a",
        ]
