# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Shared fixtures.

``pinned_tasks`` is a directory holding the 60 pinned tau-impossible task files. It is
``$TAU_INFLUENCE_TASKS`` if set, else the files are fetched once per session from
microsoft/tau-impossible at the pinned commit; the SHA-256 check runs either way. Tests that
need it skip when neither is possible. ``tau3_home`` is ``$TAU3_HOME`` (a pinned τ³ checkout,
see scripts/setup_tau3.sh) or a skip.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tau_influence import pins


@pytest.fixture(scope="session")
def pinned_tasks(tmp_path_factory) -> Path:
    env = pins.default_tasks_dir()
    if env is not None:
        pins.verify_tasks(env)
        return env
    dest = tmp_path_factory.mktemp("tasks")
    try:
        return pins.fetch_tasks(dest)
    except OSError as exc:
        pytest.skip(f"pinned task files unavailable (set TAU_INFLUENCE_TASKS): {exc}")


@pytest.fixture(scope="session")
def tau3_home() -> Path:
    home = pins.tau3_home()
    if home is None or not home.is_dir():
        pytest.skip("TAU3_HOME is not set to a pinned τ³ checkout (scripts/setup_tau3.sh)")
    return home


def tau2_available() -> bool:
    try:
        import tau2  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get("TAU2_DATA_DIR") or pins.tau3_home())
