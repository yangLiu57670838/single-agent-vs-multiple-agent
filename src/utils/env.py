"""Load local environment variables from the gitignored ``.env`` file."""

from __future__ import annotations

import os
from pathlib import Path

from src.utils.io import REPO_ROOT

DEFAULT_ENV_PATH = REPO_ROOT / ".env"


def load_env(path: str | Path = DEFAULT_ENV_PATH, *, override: bool = False) -> dict[str, str]:
    """Load ``KEY=value`` pairs from ``.env`` into ``os.environ``.

    Existing environment variables win unless ``override`` is True. A missing
    file is ignored so unit tests can run without a key.
    """
    env_path = Path(path)
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = _unquote(value.strip())
        if not key:
            continue
        if override or key not in os.environ:
            os.environ[key] = value
        loaded[key] = os.environ[key]
    return loaded


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value
