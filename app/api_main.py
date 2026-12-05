"""FastAPI trial API for the two-station narrowband gradient experiment.

Run modes
---------
* ``WORKER_MODE=http`` (default, used by Docker Compose): the API process
  orchestrates the two separate worker containers over HTTP.
* ``WORKER_MODE=local``: the API runs the two NumPy workers in-process
  (used by ``scripts/selftest.py`` and local development without Compose).

Endpoints
---------
GET  /health            - liveness + mode
GET  /api/config        - defaults, wire format, built-in dataset summary
POST /api/trial         - one trial (pipelined confirmation by default; optional
                          ACK-loss / slow-confirmation fault; 409 report on
                          final confirmation failure)
POST /api/compare       - clean vs faulted run + exact state-parity report
POST /api/equiv         - original serial engine vs pipeline, bit-identical check
POST /api/sweep         - validation-loss vs byte-cap sweep (the headline experiment)
GET  /api/selftest      - in-process key-flow self checks
GET  /ui/               - tiny vanilla-JS trial dashboard
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .core import config as C
from .core.data import dataset_summary, get_station
from .core.engine import (
    FaultSpec,
    compare_reports,
    compare_serial_pipeline,
    run_trial,
    wire_format_info,
)
from .core.model import gradient_check
from .core.peers import build_local_peers
from .core.wire import decode_wire, encode_wire
from .http_client import WorkerHTTPError, build_http_peers

WORKER_MODE = os.environ.get("WORKER_MODE", "http").strip().lower()
WORKER_A_URL = os.environ.get("WORKER_A_URL", "http://worker-a:8001")
WORKER_B_URL = os.environ.get("WORKER_B_URL", "http://worker-b:8001")


def build_peers() -> dict:
    if WORKER_MODE == "local":
        return build_local_peers()
    if WORKER_MODE != "http":
        raise RuntimeError(f"unknown WORKER_MODE={WORKER_MODE!r} (expected 'http' or 'local')")
    return build_http_peers(WORKER_A_URL, WORKER_B_URL)


app = FastAPI(
    title="Two-Station Narrowband Registration Training Trial",
    version="1.0.0",
    description=(
        "两个印刷工位经窄带链路联合训练套印偏差预测模型。"
        "FastAPI 试跑接口 + 两个 NumPy CPU 工作器；按字节上限打包稀疏梯度，"
        "余量结转、同步齐收才更新、ACK 丢失重发且状态与无故障一致。"
    ),
)

# Peers are built once at import. In http mode the clients are lazy (no
# connection until a request), so importing the app never blocks on workers.
peers = build_peers()


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class FaultSpecIn(BaseModel):
    side: Literal["A", "B"] = "A"
    step: int = Field(..., ge=0, le=C.MAX_STEPS - 1)
    drops: int = Field(
        1, ge=0, le=C.MAX_ACK_ATTEMPTS,
        description="Number of ACKs to drop for this side/step. "
                    f"{C.MAX_ACK_ATTEMPTS} means every attempt is lost (final failure).",
    )
    delay_ms: int = Field(
        0, ge=0, le=C.MAX_CONFIRM_DELAY_MS,
        description="Simulated confirmation latency (ms) for this side/step; "
                    "exercises the pipelined confirmation path.",
    )


class TrialRequest(BaseModel):
    steps: int = Field(C.DEFAULT_STEPS, ge=C.MIN_STEPS, le=C.MAX_STEPS)
    lr: float = Field(C.DEFAULT_LR, ge=C.MIN_LR, le=C.MAX_LR)
    max_bytes: int = Field(
        C.DEFAULT_MAX_BYTES,
        ge=C.MIN_MAX_BYTES_API,
        le=C.MAX_MAX_BYTES_API,
        description="Per-side per-step total wire byte cap including header and index bytes.",
    )
    caps: dict[str, int] | None = Field(
        None, description="Optional per-side overrides, e.g. {'A': 14, 'B': 68}."
    )
    fault: FaultSpecIn | None = Field(
        None, description="Optional ACK-loss / slow-confirmation injection."
    )
    pipeline: bool = Field(
        True,
        description="Pipelined confirmations (default): each station packs its "
                    "next-step message immediately after its own ACK/deduction. "
                    "false reproduces the original serial run.",
    )


class CompareRequest(TrialRequest):
    pass


class SweepRequest(BaseModel):
    steps: int = Field(C.DEFAULT_STEPS, ge=C.MIN_STEPS, le=C.MAX_STEPS)
    lr: float = Field(C.DEFAULT_LR, ge=C.MIN_LR, le=C.MAX_LR)
    caps: list[int] = Field(
        default_factory=lambda: list(C.SWEEP_CAPS),
        description="Byte caps to sweep; default progression covers 1..22 coords.",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fault_from(req: TrialRequest, steps: int) -> FaultSpec | None:
    if req.fault is None:
        return None
    return FaultSpec.parse(req.fault.model_dump(), steps)


def _validate_caps(caps: dict[str, int] | None) -> None:
    if caps is None:
        return
    for side, cap in caps.items():
        if side.upper() not in ("A", "B"):
            raise ValueError(f"caps keys must be 'A' or 'B', got {side!r}")
        if not (C.MIN_MAX_BYTES_API <= int(cap) <= C.MAX_MAX_BYTES_API):
            raise ValueError(
                f"caps[{side!r}]={cap} out of range "
                f"[{C.MIN_MAX_BYTES_API}, {C.MAX_MAX_BYTES_API}]"
            )


# ---------------------------------------------------------------------------
# Core endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "registration-trial-api",
        "version": app.version,
        "worker_mode": WORKER_MODE,
        "worker_urls": {"A": WORKER_A_URL, "B": WORKER_B_URL} if WORKER_MODE == "http" else "in-process",
    }


@app.get("/api/config")
def api_config() -> dict:
    return {
        "defaults": {
            "steps": C.DEFAULT_STEPS,
            "lr": C.DEFAULT_LR,
            "max_bytes": C.DEFAULT_MAX_BYTES,
            "sweep_caps": list(C.SWEEP_CAPS),
            "min_max_bytes": C.MIN_MAX_BYTES,
            "max_steps": C.MAX_STEPS,
        },
        "wire": wire_format_info(),
        "model": {
            "kind": "linear NumPy model",
            "feature_names": C.FEATURE_NAMES,
            "target_names": C.TARGET_NAMES,
            "n_params": C.N_PARAMS,
        },
        "datasets": dataset_summary(),
        "protocol": {
            "round": "pipelined: both same-step messages ingested -> one weight update -> "
                     "concurrent ACK/deduct per side -> each side that finished its ACK "
                     "immediately packs its next-step message with the new weights and "
                     "its post-deduction remainder",
            "next_update_gate": "the next weight update only happens after BOTH sides "
                                "confirmed the current step AND both next-step messages arrived",
            "carryover": "unsent coordinates stay in worker float32 pending queue and are "
                         "stacked onto the next step's gradient",
            "fault_parity": "faulted run weights/validation-loss/carryover and wire bytes "
                            "are identical to the serial clean run; only retransmission "
                            "bytes increase",
        },
    }


@app.post("/api/trial")
def create_trial(req: TrialRequest) -> dict:
    _validate_caps(req.caps)
    fault = _fault_from(req, req.steps)
    report = run_trial(
        peers,
        steps=req.steps,
        lr=req.lr,
        max_bytes=req.max_bytes,
        caps={k.upper(): int(v) for k, v in req.caps.items()} if req.caps else None,
        fault=fault,
        pipeline=req.pipeline,
    )
    # Final confirmation failure is a well-formed report, not a crash: return
    # it with HTTP 409 and the failing station / step at the top level.
    if report.get("status") == "confirmation_failed":
        return JSONResponse(status_code=409, content=report)
    return report


@app.post("/api/compare")
def compare(req: CompareRequest) -> dict:
    """Run the same configuration clean and with an ACK-loss fault and compare."""
    _validate_caps(req.caps)
    clean_fault = None
    fault = _fault_from(req, req.steps)
    if fault is None:
        # Default demonstration fault: side A at round index min(3, steps-1).
        fault = FaultSpec(side="A", step=min(3, req.steps - 1), drops=1)

    common = dict(
        steps=req.steps,
        lr=req.lr,
        max_bytes=req.max_bytes,
        caps={k.upper(): int(v) for k, v in req.caps.items()} if req.caps else None,
        pipeline=req.pipeline,
    )
    baseline = run_trial(peers, fault=clean_fault, **common)
    faulted = run_trial(peers, fault=fault, **common)
    parity = compare_reports(baseline, faulted)
    return {
        "request": req.model_dump(),
        "injected_fault": fault.to_dict(),
        "parity": parity,
        "baseline": baseline,
        "faulted": faulted,
    }


@app.post("/api/equiv")
def equivalence(req: TrialRequest) -> dict:
    """Compare the original serial engine with the pipelined engine.

    Both runs use the same request (including any ACK-loss fault).  The
    per-step weights, both sides' remainders, the validation loss and the
    actual bytes handed to the link must be bit-identical.
    """
    _validate_caps(req.caps)
    fault = _fault_from(req, req.steps)
    common = dict(
        steps=req.steps,
        lr=req.lr,
        max_bytes=req.max_bytes,
        caps={k.upper(): int(v) for k, v in req.caps.items()} if req.caps else None,
        fault=fault,
    )
    serial = run_trial(peers, pipeline=False, **common)
    pipelined = run_trial(peers, pipeline=True, **common)
    return {
        "request": req.model_dump(),
        "serial": {
            "status": serial["status"],
            "final_val_loss": serial["final"]["val_loss"],
            "totals": serial["totals"],
        },
        "pipeline": {
            "status": pipelined["status"],
            "final_val_loss": pipelined["final"]["val_loss"],
            "totals": pipelined["totals"],
        },
        "equivalence": compare_serial_pipeline(serial, pipelined),
    }


@app.post("/api/sweep")
def sweep(req: SweepRequest) -> dict:
    """Run one trial per byte cap and report validation-loss curves."""
    caps = list(req.caps)
    if not caps:
        raise ValueError("caps must not be empty")
    if len(caps) > 12:
        raise ValueError("at most 12 caps per sweep")
    for cap in caps:
        if not (C.MIN_MAX_BYTES_API <= int(cap) <= C.MAX_MAX_BYTES_API):
            raise ValueError(f"cap {cap} out of range")

    rows = []
    for cap in caps:
        report = run_trial(
            peers,
            steps=req.steps,
            lr=req.lr,
            max_bytes=int(cap),
        )
        curves = [st["val_loss"] for st in report["steps"]]
        rows.append(
            {
                "max_bytes": int(cap),
                "max_coords_per_message": (int(cap) - C.HEADER_BYTES) // C.ENTRY_BYTES,
                "full_message_bytes": C.HEADER_BYTES + C.ENTRY_BYTES * C.N_PARAMS,
                "initial_val_loss": report["initial_val_loss"],
                "final_val_loss": report["final"]["val_loss"],
                "val_loss_curve": curves,
                "bytes_sent_total": report["totals"]["bytes_sent_total"],
                "bytes_sent_by_side": report["totals"]["bytes_sent"],
                "mean_entries_per_message": round(
                    sum(st["messages"]["A"]["entry_count"] for st in report["steps"])
                    / max(1, req.steps),
                    3,
                ),
                "final_pending_coords": {
                    s: report["final"]["carryover"][s]["pending_coords"]
                    for s in ("A", "B")
                },
                "final_weights": report["final"]["weights"],
            }
        )

    # Headline conclusion helper: best (largest cap) vs smallest cap.
    rows_sorted = sorted(rows, key=lambda r: r["max_bytes"])
    smallest, largest = rows_sorted[0], rows_sorted[-1]
    conclusion = {
        "smallest_cap": smallest["max_bytes"],
        "largest_cap": largest["max_bytes"],
        "val_loss_at_smallest": smallest["final_val_loss"],
        "val_loss_at_largest": largest["final_val_loss"],
        "loss_gap_small_minus_large": smallest["final_val_loss"] - largest["final_val_loss"],
    }
    return {
        "params": {"steps": req.steps, "lr": req.lr},
        "wire": wire_format_info(),
        "results": rows,
        "conclusion": conclusion,
    }


@app.get("/api/selftest")
def selftest() -> dict:
    """Run key-flow checks in-process (wire, gradient, fault parity, sweep)."""
    checks: list[dict] = []

    # 1) Wire round-trip and exact byte accounting.
    pairs = [(0, 1.5), (21, -0.25), (7, 3.25)]
    raw = encode_wire("A", 2, pairs)
    side, step, decoded = decode_wire(raw)
    checks.append(
        {
            "name": "wire_roundtrip_and_bytes",
            "ok": (side == "A" and step == 2 and decoded == [(0, 1.5), (21, -0.25), (7, 3.25)]
                   and len(raw) == C.HEADER_BYTES + 3 * C.ENTRY_BYTES),
            "detail": {"encoded_bytes": len(raw), "expected_bytes": C.HEADER_BYTES + 18,
                       "decoded": decoded},
        }
    )
    try:
        encode_wire("A", 0, [])  # header-only is encodable
        header_only_ok = True
    except Exception:
        header_only_ok = False
    checks.append({"name": "header_only_encodable", "ok": header_only_ok})

    # 2) Analytic gradient vs finite differences on real built-in samples.
    gcheck = gradient_check(__import__("numpy").zeros(C.N_PARAMS),
                            get_station("A").X[:64], get_station("A").y[:64])
    checks.append(
        {
            "name": "gradient_matches_finite_difference",
            "ok": gcheck["relative_error"] < 1e-5,
            "detail": gcheck,
        }
    )

    # 3) Fault parity across caps and fault placements (fully in-process).
    parity_cases = []
    all_parity_ok = True
    for cap, fside, fstep, drops in [
        (14, "A", 0, 1),
        (20, "B", 3, 1),
        (38, "A", 7, 2),
        (68, "B", 11, 1),
        (140, "A", 15, 1),
    ]:
        steps = 20
        base = run_trial(build_local_peers(), steps=steps, lr=C.DEFAULT_LR, max_bytes=cap)
        fault = FaultSpec(side=fside, step=min(fstep, steps - 1), drops=drops)
        faulted = run_trial(build_local_peers(), steps=steps, lr=C.DEFAULT_LR,
                            max_bytes=cap, fault=fault)
        serial_faulted = run_trial(build_local_peers(), steps=steps, lr=C.DEFAULT_LR,
                                   max_bytes=cap, fault=fault, pipeline=False)
        equiv = compare_serial_pipeline(serial_faulted, faulted)
        parity = compare_reports(base, faulted)
        case_ok = (
            parity["state_identical"] and parity["max_weights_abs_diff"] == 0.0
            and equiv["state_identical"] and equiv["max_step_bytes_sent_diff"] == 0
        )
        all_parity_ok = all_parity_ok and case_ok
        parity_cases.append(
            {
                "cap": cap, "fault": fault.to_dict(),
                "state_identical": parity["state_identical"],
                "max_weights_abs_diff": parity["max_weights_abs_diff"],
                "max_val_loss_diff": parity["max_val_loss_diff"],
                "extra_bytes_fault_run": parity["traffic_bytes_extra_fault_run"],
                "serial_vs_pipeline_identical": equiv["state_identical"],
                "serial_vs_pipeline_max_step_byte_diff":
                    equiv["max_step_bytes_sent_diff"],
                "ok": case_ok,
            }
        )
    checks.append(
        {
            "name": "fault_ack_loss_parity_and_serial_equivalence",
            "ok": all_parity_ok,
            "detail": {"cases": parity_cases},
        }
    )

    # 4) Pipelined confirmation must not change any training state or byte.
    eq = compare_serial_pipeline(
        run_trial(build_local_peers(), steps=16, lr=C.DEFAULT_LR, max_bytes=26),
        run_trial(build_local_peers(), steps=16, lr=C.DEFAULT_LR, max_bytes=26,
                  pipeline=True),
    )
    checks.append(
        {
            "name": "pipeline_matches_serial_exactly",
            "ok": (
                eq["state_identical"] and eq["max_weights_abs_diff"] == 0.0
                and eq["max_val_loss_diff"] == 0.0
                and eq["max_carryover_diff"] == 0.0
                and eq["max_step_bytes_sent_diff"] == 0
            ),
            "detail": eq,
        }
    )

    # 5) A slow confirmation must overlap with the other station's packing,
    #    and losing every ACK must surface the failing station/step.
    slow = run_trial(
        build_local_peers(), steps=6, lr=C.DEFAULT_LR, max_bytes=26,
        fault=FaultSpec(side="A", step=2, drops=0, delay_ms=100),
    )
    timing = slow["steps"][2]["timeline"]
    checks.append(
        {
            "name": "slow_confirmation_overlaps_next_prepare",
            "ok": (
                slow["status"] == "completed"
                and timing["confirm_order"] == ["B", "A"]
                and timing["next_prepare_before_other_confirm"]["B"] is True
            ),
            "detail": timing,
        }
    )
    failed = run_trial(
        build_local_peers(), steps=6, lr=C.DEFAULT_LR, max_bytes=38,
        fault=FaultSpec(side="B", step=3, drops=C.MAX_ACK_ATTEMPTS),
    )
    checks.append(
        {
            "name": "final_confirmation_failure_reports_side_and_step",
            "ok": (
                failed["status"] == "confirmation_failed"
                and failed["failed_side"] == "B"
                and failed["failed_step"] == 3
                and failed["failure"]["next_update_applied"] is False
                and failed["final"]["weights"]
                == failed["failure"]["weights_after_current_step"]
            ),
            "detail": {
                "status": failed["status"],
                "failed_side": failed["failed_side"],
                "failed_step": failed["failed_step"],
                "discarded_next_prepares": failed.get("discarded_next_prepares"),
            },
        }
    )

    # 6) The headline experiment must show the expected direction: smaller
    #    caps cannot beat the full-message run at the same step budget.
    sweep_rows = []
    for cap in [14, 26, 68, 140]:
        rep = run_trial(build_local_peers(), steps=24, lr=C.DEFAULT_LR, max_bytes=cap)
        sweep_rows.append({"cap": cap, "final_val_loss": rep["final"]["val_loss"]})
    losses = {r["cap"]: r["final_val_loss"] for r in sweep_rows}
    direction_ok = losses[140] <= losses[14] + 1e-12
    checks.append(
        {
            "name": "smaller_cap_not_better_than_full",
            "ok": direction_ok,
            "detail": {"final_val_loss_by_cap": sweep_rows},
        }
    )

    return {
        "ok": all(c["ok"] for c in checks),
        "mode": WORKER_MODE,
        "execution": {"mode": "pipeline", "concurrent_confirmation": True,
                      "early_next_round_prepare": True},
        "checks": checks,
        "note": "These checks run the core engine with in-process NumPy workers; "
                "the HTTP worker topology is exercised by "
                "scripts/selftest.py --base-url http://127.0.0.1:8000.",
    }


# ---------------------------------------------------------------------------
# Error mapping for transport failures
# ---------------------------------------------------------------------------

@app.exception_handler(WorkerHTTPError)
async def worker_http_error_handler(_request, exc: WorkerHTTPError):
    return JSONResponse(status_code=502, content={"detail": f"worker link error: {exc}"})


@app.exception_handler(ValueError)
async def value_error_handler(_request, exc: ValueError):
    """Request-parameter / protocol-validation errors are client errors."""
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(KeyError)
async def key_error_handler(_request, exc: KeyError):
    return JSONResponse(status_code=404, content={"detail": f"unknown resource: {exc.args[0] if exc.args else exc}"})


# ---------------------------------------------------------------------------
# Static dashboard + root redirect
# ---------------------------------------------------------------------------

@app.get("/")
def root() -> RedirectResponse:
    return RedirectResponse(url="/ui/")


_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
if _STATIC_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=str(_STATIC_DIR), html=True), name="ui")
