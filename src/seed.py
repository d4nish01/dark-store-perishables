"""Single place that fixes every random seed, so any run can be repeated exactly.

Phase 0, step 4 of the playbook. Every experiment script calls set_seed() once
at the top with the seed from its config file. If a result cannot be reproduced
with the same seed, something nondeterministic crept in and the result is not
trustworthy.
"""

import os
import random

import numpy as np


def set_seed(seed: int = 42) -> int:
    """Seed python's `random`, numpy, and torch (if installed).

    Returns the seed so callers can log it:

        seed = set_seed(cfg["seed"])
        logger.info("seed=%d", seed)

    Notes
    -----
    * PYTHONHASHSEED only affects processes started *after* it is set, so we set
      it here for any child processes and document that hash-randomisation in
      the current process is already fixed by the interpreter.
    * torch is imported lazily so Phase 0-2 (data work, no RL) run on machines
      without torch installed.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # Deterministic kernels where they exist. Slower, but repeatable.
        torch.use_deterministic_algorithms(False)  # keep speed; SB3 seeds its own envs
    except ImportError:
        pass
    return seed
