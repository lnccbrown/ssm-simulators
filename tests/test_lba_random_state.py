"""The LBA kernels must draw from ``random_state`` (issue #399).

They used to draw from NumPy's global generator, which ``random_state`` never
seeds, so the same seed gave different data on every call and in every process.
The comparison runs in fresh interpreters: that is where it bit downstream (a
seeded fixture, a tutorial re-run), and inside one process a stray
``np.random.seed`` would hide it.
"""

from __future__ import annotations

import json
import subprocess
import sys

from ssms.config import model_config

LBA_MODELS = sorted(
    name
    for name, config in model_config.items()
    if getattr(config["simulator"], "__module__", None) == "cssm.lba_models"
)

# argv: JSON list of model names.
# Prints {model: [draws for seed 1, seed 1 again, seed 2]}.
_WORKER = r"""
import json, sys
import numpy as np
from ssms.basic_simulators.simulator import simulator
from ssms.config import model_config

def draw(model, seed):
    config = model_config[model]
    out = simulator(
        theta=dict(zip(config["params"], config["default_params"])),
        model=model,
        n_samples=50,
        random_state=seed,
    )
    return np.column_stack([out["rts"].ravel(), out["choices"].ravel()]).tolist()

print(
    json.dumps({m: [draw(m, 1), draw(m, 1), draw(m, 2)] for m in json.loads(sys.argv[1])})
)
"""


def _run_in_fresh_process() -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", _WORKER, json.dumps(LBA_MODELS)],
        check=True,
        stdout=subprocess.PIPE,  # stderr stays visible in pytest's failure report
        text=True,
        timeout=300,
    )
    return json.loads(proc.stdout.splitlines()[-1])  # libraries may log above it


def test_lba_random_state_is_reproducible_across_processes():
    assert {"lba2", "lba3", "lba4", "lba_angle_3"} <= set(LBA_MODELS)
    first, second = _run_in_fresh_process(), _run_in_fresh_process()
    for model in LBA_MODELS:
        seed_1, seed_1_again, seed_2 = first[model]
        assert seed_1 == seed_1_again, f"{model}: same seed, one process"
        assert seed_1 == second[model][0], f"{model}: same seed, two processes"
        assert seed_1 != seed_2, f"{model}: different seeds"
