"""HTTP transport peer for the two remote CPU worker containers.

Uses only the Python standard library (``urllib``) so the API image does not
need an extra HTTP client dependency.  The worker service speaks the small
JSON protocol implemented in :mod:`app.worker_main`; message DTOs are rebuilt
into :class:`app.core.wire.WireMessage` so the engine treats local and remote
peers identically.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from .core.wire import WireMessage


class WorkerHTTPError(RuntimeError):
    pass


def _request(method: str, url: str, payload: dict | None = None,
             timeout: float = 15.0, retries: int = 3) -> dict[str, Any]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)

    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            # 5xx / connection-ish errors get a retry; 4xx is a protocol bug.
            if 500 <= exc.code < 600 and attempt < retries - 1:
                last_exc = WorkerHTTPError(f"HTTP {exc.code} from {url}: {detail}")
                time.sleep(0.4 * (attempt + 1))
                continue
            raise WorkerHTTPError(f"HTTP {exc.code} from {url}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise WorkerHTTPError(f"cannot reach worker at {url}: {exc}") from exc
    raise WorkerHTTPError(f"request failed: {last_exc}")


def _message_from_dto(dto: dict[str, Any]) -> WireMessage:
    return WireMessage(
        message_id=dto["message_id"],
        side=dto["side"],
        step=int(dto["step"]),
        pairs=tuple((int(i), float(v)) for i, v in dto["pairs"]),
        wire_bytes=int(dto["bytes"]),
        wire_hex=dto["wire_hex"],
        sha256=dto["sha256"],
    )


class HttpWorkerPeer:
    """Engine peer that talks to one station's worker HTTP service."""

    def __init__(self, side: str, base_url: str):
        self.side = side.upper()
        self.base_url = base_url.rstrip("/")

    def create_trial(self, trial_id: str) -> dict[str, Any]:
        return _request("PUT", f"{self.base_url}/v1/trials/{trial_id}", {})

    def prepare(self, trial_id: str, step: int, weights_flat: list[float],
                max_bytes: int) -> WireMessage:
        dto = _request(
            "POST",
            f"{self.base_url}/v1/trials/{trial_id}/rounds/{step}/message",
            {"weights": [float(v) for v in weights_flat], "max_bytes": int(max_bytes)},
        )
        return _message_from_dto(dto)

    def resend(self, trial_id: str, step: int) -> WireMessage:
        dto = _request(
            "POST",
            f"{self.base_url}/v1/trials/{trial_id}/rounds/{step}/resend",
            {},
        )
        return _message_from_dto(dto)

    def acknowledge(self, trial_id: str, step: int, message_id: str) -> dict[str, Any]:
        dto = _request(
            "POST",
            f"{self.base_url}/v1/trials/{trial_id}/rounds/{step}/ack",
            {"message_id": message_id},
        )
        # Worker service wraps the carryover as {"status": ..., "carryover": {...}}.
        return dto.get("carryover", dto)

    def carryover(self, trial_id: str) -> dict[str, Any]:
        return _request("GET", f"{self.base_url}/v1/trials/{trial_id}/carryover")

    def health(self) -> dict[str, Any]:
        return _request("GET", f"{self.base_url}/health", retries=1, timeout=5.0)


def build_http_peers(a_url: str, b_url: str) -> dict[str, HttpWorkerPeer]:
    return {"A": HttpWorkerPeer("A", a_url), "B": HttpWorkerPeer("B", b_url)}
