"""Shared Dimensions API and atomic-output helpers for this repository."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import requests

import dimensions_env


DEFAULT_BASE_URL = "https://app.dimensions.ai"
AUTH_PATHS = ("/api/auth", "/api/auth.json")
DSL_PATH = "/api/dsl/v2"

# Dimensions permits 30 requests per minute per IP; 2.1 seconds stays below it.
MIN_SECONDS_BETWEEN_CALLS = 2.1
JWT_MAX_AGE_SECONDS = 100 * 60
DEFAULT_TIMEOUT = 120


def safe(value: Any) -> str:
    """Return a stripped string, treating common null values as empty."""
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "nat"} else text


def _replace_with_retry(temporary_path: Path, destination: Path) -> None:
    last_error: PermissionError | None = None
    for _ in range(10):
        try:
            temporary_path.replace(destination)
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.2)
    if last_error is not None:
        raise last_error


def save_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    """Write a UTF-8-with-BOM CSV and atomically replace its destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary_path, index=False, encoding="utf-8-sig")
    _replace_with_retry(temporary_path, path)


def save_json_atomic(value: Any, path: Path) -> None:
    """Write indented UTF-8 JSON and atomically replace its destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _replace_with_retry(temporary_path, path)


@dataclass
class DimensionsClient:
    """Authenticated, throttled Dimensions DSL client with retry handling."""

    api_key: str = ""
    base_url: str = DEFAULT_BASE_URL
    throttle_seconds: float = MIN_SECONDS_BETWEEN_CALLS
    timeout: float = DEFAULT_TIMEOUT

    _session: requests.Session = field(default_factory=requests.Session)
    _jwt: str = ""
    _jwt_issued_at: float = 0.0
    _last_call_at: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    def from_env(
        cls,
        base_url: str = DEFAULT_BASE_URL,
        throttle_seconds: float = MIN_SECONDS_BETWEEN_CALLS,
    ) -> "DimensionsClient":
        """Build a client from process, user, or local-file credentials."""
        dimensions_env.load_local_env()
        api_key = safe(os.getenv("DIMENSIONS_API_KEY") or os.getenv("DIMENSIONS_TOKEN"))
        if not api_key:
            raise RuntimeError(
                "Missing DIMENSIONS_API_KEY (or DIMENSIONS_TOKEN). "
                "Set it in the environment or .env.dimensions file."
            )
        configured_base_url = safe(os.getenv("DIMENSIONS_BASE_URL"))
        if configured_base_url:
            base_url = configured_base_url

        client = cls(
            api_key=api_key,
            base_url=base_url.rstrip("/"),
            throttle_seconds=throttle_seconds,
        )
        client._session.trust_env = safe(os.getenv("DIMENSIONS_TRUST_ENV")).lower() in {
            "1",
            "true",
            "yes",
        }
        return client

    def _exchange_key(self) -> None:
        last_error = ""
        for path in AUTH_PATHS:
            url = self.base_url + path
            try:
                response = self._session.post(
                    url,
                    json={"key": self.api_key},
                    timeout=self.timeout,
                )
                if response.status_code == 200:
                    token = response.json().get("token")
                    if token:
                        self._jwt = str(token)
                        self._jwt_issued_at = time.time()
                        return
                    last_error = f"{url} -> missing token"
                else:
                    last_error = (
                        f"{url} -> HTTP {response.status_code}: {response.text[:300]}"
                    )
            except Exception as exc:
                last_error = f"{url} -> {type(exc).__name__}: {exc}"
        raise RuntimeError(f"Dimensions auth failed: {last_error}")

    def _ensure_jwt(self) -> None:
        if not self._jwt or time.time() - self._jwt_issued_at > JWT_MAX_AGE_SECONDS:
            self._exchange_key()

    def _throttle(self) -> None:
        with self._lock:
            wait = self.throttle_seconds - (time.time() - self._last_call_at)
            if wait > 0:
                time.sleep(wait)
            self._last_call_at = time.time()

    def query(
        self,
        dsl: str,
        *,
        max_attempts: int = 4,
    ) -> tuple[int, dict[str, Any], str]:
        """Execute DSL and return ``(status, response_data, error_message)``."""
        error = ""
        for attempt in range(1, max_attempts + 1):
            self._ensure_jwt()
            self._throttle()
            headers = {
                "Authorization": f"JWT {self._jwt}",
                "Accept": "application/json",
            }
            try:
                response = self._session.post(
                    self.base_url + DSL_PATH,
                    data=dsl.encode("utf-8"),
                    headers=headers,
                    timeout=self.timeout,
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                time.sleep(min(2**attempt, 30))
                continue

            if response.status_code == 200:
                try:
                    return 200, response.json(), ""
                except Exception as exc:
                    return 200, {}, f"json_decode: {exc}"

            if response.status_code in (401, 403):
                self._jwt = ""
                self._jwt_issued_at = 0.0
                error = f"HTTP {response.status_code}: {response.text[:300]}"
                continue

            if response.status_code == 429 or 500 <= response.status_code < 600:
                error = f"HTTP {response.status_code}: {response.text[:300]}"
                time.sleep(min(2**attempt, 60))
                continue

            error = f"HTTP {response.status_code}: {response.text[:500]}"
            return response.status_code, {}, error

        return 0, {}, error or "unknown_error"


__all__ = ["DimensionsClient", "safe", "save_csv_atomic", "save_json_atomic"]
