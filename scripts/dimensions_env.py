"""Load Dimensions credentials from environment variables or a local env file.

The default file is ``<repository root>/.env.dimensions``. Set
``DIMENSIONS_ENV_FILE`` to use another file. Existing process variables always
take precedence unless ``override=True`` is passed explicitly.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from project_paths import PROJECT_ROOT


DEFAULT_FILENAME = ".env.dimensions"
_WINDOWS_FALLBACK_KEYS = (
    "DIMENSIONS_API_KEY",
    "DIMENSIONS_TOKEN",
    "DIMENSIONS_BASE_URL",
)


def _load_windows_user_env(keys: tuple[str, ...]) -> None:
    """Fill missing values from the Windows user environment."""
    if not sys.platform.startswith("win"):
        return
    missing = [key for key in keys if not (os.getenv(key) or "").strip()]
    if not missing:
        return

    script = "\n".join(
        f"Write-Output ([Environment]::GetEnvironmentVariable('{key}', 'User'))"
        for key in missing
    )
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return
    if result.returncode != 0:
        return

    for key, value in zip(missing, (result.stdout or "").splitlines()):
        value = value.strip()
        if value:
            os.environ[key] = value


def project_root() -> Path:
    """Return this repository's root directory."""
    return Path(PROJECT_ROOT).resolve()


def load_local_env(
    env_file: Path | None = None,
    *,
    override: bool = False,
) -> Path | None:
    """Load ``KEY=value`` entries and return the loaded path, if any."""
    path = env_file
    if path is None:
        configured_path = (os.getenv("DIMENSIONS_ENV_FILE") or "").strip()
        path = Path(configured_path) if configured_path else project_root() / DEFAULT_FILENAME
    path = path.expanduser().resolve()

    loaded: Path | None = None
    if path.is_file():
        loaded = path
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = (part.strip() for part in line.split("=", 1))
            if value[:1] == value[-1:] and value[:1] in "\"'":
                value = value[1:-1]
            if key and (override or not (os.getenv(key) or "").strip()):
                os.environ[key] = value

    _load_windows_user_env(_WINDOWS_FALLBACK_KEYS)
    return loaded
