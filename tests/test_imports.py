"""Phase 0 acceptance test: every module imports cleanly.

Catches a broken environment (missing package, syntax error) before any phase
runs. Stub modules must import without heavy deps (torch, lightgbm), so this
test also works on a fresh data-only machine.
"""

import importlib

import pytest

MODULES = [
    "src.seed",
    "src.data_load",
    "src.demand_recovery",
    "src.evaluate_recovery",
    "src.elasticity",
    "src.env",
    "src.baselines",
    "src.dp_solver",
    "src.train_ppo",
    "src.evaluate",
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    importlib.import_module(module)
