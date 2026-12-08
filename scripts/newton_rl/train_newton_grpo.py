#!/usr/bin/env python
"""Halo Environmental GRPO training entrypoint with `newton_discovery` registered."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for candidate in (str(ROOT), str(ROOT / "halo"), "/workspace"):
    if Path(candidate).exists() and candidate not in sys.path:
        sys.path.insert(0, candidate)

from newton_rl.halo_env import register_newton_environment

register_newton_environment()

from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from scripts.training.grpo.environmental import main  # noqa: E402

if __name__ == "__main__":
    with_distributed_teardown(main)()
