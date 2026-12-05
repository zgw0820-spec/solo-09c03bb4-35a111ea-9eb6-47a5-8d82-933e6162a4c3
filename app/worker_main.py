"""FastAPI service for one CPU printing-station worker.

Run twice (Docker Compose does this via the ``worker-a`` / ``worker-b``
services) with ``WORKER_SIDE=A`` and ``WORKER_SIDE=B``.  Each process owns
its fixed built-in NumPy sample set and the per-trial pending-gradient
queues; it never performs aggregation.
"""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .core import config as C
from .core.data import dataset_summary
from .core.worker import Worker

SIDE = os.environ.get("WORKER_SIDE", "A").strip().upper()
if SIDE not in ("A", "B"):
    raise RuntimeError(f"WORKER_SIDE must be 'A' or 'B', got {SIDE!r}")

worker = Worker(SIDE)

app = FastAPI(
    title=f"Registration Training Worker {SIDE}",
    version="1.0.0",
    description="CPU NumPy gradient worker for one printing station "
                "(budget-limited sparse gradient messages with carryover).",
)


class MessageRequest(BaseModel):
    weights: list[float] = Field(..., min_length=C.N_PARAMS, max_length=C.N_PARAMS)
    max_bytes: int = Field(..., ge=C.MIN_MAX_BYTES_API, le=C.MAX_MAX_BYTES_API)


class AckRequest(BaseModel):
    message_id: str


@app.get("/")
def root() -> dict:
    return {
        "service": f"registration-worker-{SIDE.lower()}",
        "side": SIDE,
        "endpoints": [
            "GET /health",
            "PUT /v1/trials/{trial_id}",
            "POST /v1/trials/{trial_id}/rounds/{step}/message",
            "POST /v1/trials/{trial_id}/rounds/{step}/resend",
            "POST /v1/trials/{trial_id}/rounds/{step}/ack",
            "GET /v1/trials/{trial_id}/carryover",
        ],
    }


@app.get("/health")
def health() -> dict:
    d = worker.station
    return {
        "status": "ok",
        "side": SIDE,
        "n_samples": d.n_samples,
        "seed": d.seed,
        "n_params": C.N_PARAMS,
        "numpy_threads_note": "single-process NumPy worker",
    }


@app.get("/v1/dataset")
def dataset() -> dict:
    return dataset_summary()[SIDE]


@app.put("/v1/trials/{trial_id}")
def create_trial(trial_id: str) -> dict:
    try:
        return worker.create_trial(trial_id)
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/trials/{trial_id}/rounds/{step}/message")
def prepare_message(trial_id: str, step: int, req: MessageRequest) -> dict:
    if not (0 <= step <= C.MAX_STEPS):
        raise HTTPException(status_code=422, detail=f"step out of range: {step}")
    try:
        msg = worker.prepare(trial_id, step, req.weights, req.max_bytes)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        # Includes re-preparing an already prepared round (use resend).
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return msg.to_dict()


@app.post("/v1/trials/{trial_id}/rounds/{step}/resend")
def resend_message(trial_id: str, step: int) -> dict:
    try:
        msg = worker.resend(trial_id, step)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return msg.to_dict()


@app.post("/v1/trials/{trial_id}/rounds/{step}/ack")
def acknowledge(trial_id: str, step: int, req: AckRequest) -> dict:
    try:
        carry = worker.ack(trial_id, step, req.message_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"status": "acked", "side": SIDE, "step": step, "carryover": carry}


@app.get("/v1/trials/{trial_id}/carryover")
def get_carryover(trial_id: str) -> dict:
    try:
        return worker.carryover(trial_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
