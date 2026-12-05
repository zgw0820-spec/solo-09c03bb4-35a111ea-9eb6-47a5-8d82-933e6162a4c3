"""Deterministic round engine with pipelined confirmation / next-step packing.

The engine is transport-agnostic: a :class:`Peer` knows how to prepare /
resend / acknowledge a round on one station's worker.  Two implementations
exist:

* :class:`app.core.peers.LocalPeer` — in-process :class:`Worker` objects
  (used by ``scripts/selftest.py`` and the API's ``WORKER_MODE=local``);
* :class:`app.http_client.HttpWorkerPeer` — JSON-over-HTTP clients for the
  two worker containers in Docker Compose.

Two execution modes
-------------------

``pipeline=False`` (the original serial mode)
    For round ``t``: both workers prepare at ``W_t``; once both messages are
    ingested, ``W_{t+1}`` is applied exactly once; then the ACK/resend
    handshakes run for A and then for B.  While A is waiting for / retrying
    its confirmation, B idles, even though ``W_{t+1}`` is already known.

``pipeline=True`` (default, used by ``POST /api/trial``)
    The same update order is kept — messages are always prepared with the
    same weights and the same worker remainder as in serial mode — but the
    confirmation handshakes run concurrently.  As soon as one station has
    completed its ACK (and therefore deducted the acknowledged coordinates),
    it prepares its *next* round's message with ``W_{t+1}`` and its
    post-deduction remainder, even if the other station is still waiting for
    a confirmation or resending its identical message.  The early-prepared
    message is staged at the aggregator and is only released into the next
    update after **both** stations have confirmed round ``t`` **and** both
    next-round messages are present.  Consequently a slow confirmation on
    one station no longer makes the other station idle, while every per-step
    weight, remainder, validation loss and on-wire byte count stays
    bit-identical to the serial run.

Failure semantics
-----------------
A fault can drop up to ``C.MAX_ACK_ATTEMPTS`` confirmations for one
``(side, step)``.  If every attempt is dropped the handshake raises
:class:`ConfirmationFailed`; the report is marked
``status="confirmation_failed"`` and carries ``failed_side`` /
``failed_step``.  Any message that the other station prepared early is
discarded (``applied_to_update=false``) so it can never drive the next
weight update.
"""

from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from . import config as C
from .aggregator import Aggregator
from .data import dataset_summary, get_validation
from .wire import WireMessage


@dataclass(frozen=True)
class FaultSpec:
    side: str = "A"
    step: int = 3          # 0-based step index
    drops: int = 1         # number of ACK attempts to drop (each => one resend)
    delay_ms: int = 0      # simulated confirmation latency for this side/step

    def to_dict(self) -> dict:
        return {
            "side": self.side,
            "step": self.step,
            "drops": self.drops,
            "delay_ms": self.delay_ms,
        }

    def applies(self, side: str, step: int) -> bool:
        return self.side == side and self.step == int(step)

    @staticmethod
    def parse(raw: dict | None, steps: int) -> "FaultSpec | None":
        if raw is None:
            return None
        side = str(raw.get("side", "A")).upper()
        if side not in ("A", "B"):
            raise ValueError("fault.side must be 'A' or 'B'")
        step = int(raw.get("step", 0))
        if not (0 <= step < steps):
            raise ValueError(f"fault.step must be in [0, {steps - 1}], got {step}")
        drops = int(raw.get("drops", 1))
        if not (0 <= drops <= C.MAX_ACK_ATTEMPTS):
            raise ValueError(
                f"fault.drops must be in [0, {C.MAX_ACK_ATTEMPTS}], got {drops} "
                f"(drops={C.MAX_ACK_ATTEMPTS} means every confirmation is lost)"
            )
        delay_ms = int(raw.get("delay_ms", 0))
        if not (0 <= delay_ms <= C.MAX_CONFIRM_DELAY_MS):
            raise ValueError(
                f"fault.delay_ms must be in [0, {C.MAX_CONFIRM_DELAY_MS}], "
                f"got {delay_ms}"
            )
        return FaultSpec(side=side, step=step, drops=drops, delay_ms=delay_ms)


class ConfirmationFailed(RuntimeError):
    """Every allowed ACK attempt for one side/step was lost."""

    def __init__(self, side: str, step: int, attempts: int, message_id: str,
                 message: WireMessage, bytes_sent: int, retries: int):
        self.side = side
        self.step = int(step)
        self.attempts = int(attempts)
        self.message_id = message_id
        self.message = message
        self.bytes_sent = int(bytes_sent)
        self.retries = int(retries)
        super().__init__(
            f"confirmation failed for side {side} step {step}: "
            f"all {attempts} ACK attempts were lost"
        )


class Peer(Protocol):
    """A transport endpoint for one station worker."""

    side: str

    def create_trial(self, trial_id: str) -> dict[str, Any]: ...

    def prepare(self, trial_id: str, step: int, weights_flat: list[float],
                max_bytes: int) -> WireMessage: ...

    def resend(self, trial_id: str, step: int) -> WireMessage: ...

    def acknowledge(self, trial_id: str, step: int, message_id: str) -> dict[str, Any]: ...


def wire_format_info() -> dict:
    return {
        "format": "register-gradient-v1",
        "endian": "little",
        "header_struct": C.HEADER_STRUCT,
        "header_bytes": C.HEADER_BYTES,
        "entry_bytes": C.ENTRY_BYTES,
        "index_dtype": C.INDEX_DTYPE,
        "index_bytes": C.INDEX_BYTES,
        "value_dtype": C.VALUE_DTYPE,
        "value_bytes": C.VALUE_BYTES,
        "coord_layout": C.COORD_LAYOUT,
        "min_max_bytes": C.MIN_MAX_BYTES,
        "encoding_example": "header(8B) + k * (uint16 index(2B) + float32 value(4B))",
    }


def _ms_since(clock_base: float) -> float:
    return round((time.perf_counter() - clock_base) * 1000.0, 3)


def _confirm_one(
    peer: Peer,
    trial_id: str,
    step: int,
    first_message: WireMessage,
    fault: FaultSpec | None,
    aggregator: Aggregator,
    fault_events: list[dict],
    *,
    clock_base: float,
    next_weights: list[float] | None = None,
    next_max_bytes: int | None = None,
) -> dict:
    """Run the ACK / resend handshake for one side of one round.

    When ``next_weights`` is provided (pipeline mode, non-final round), the
    worker immediately prepares its next-round message after the successful
    ACK / deduction, using the post-deduction remainder.
    """
    msg = first_message
    bytes_sent = msg.wire_bytes
    retries = 0
    ack_attempt = 0
    carryover: dict[str, Any] = {}
    delay_s = (
        fault.delay_ms / 1000.0
        if fault is not None and fault.applies(peer.side, step)
        else 0.0
    )

    while True:
        ack_attempt += 1
        if ack_attempt > C.MAX_ACK_ATTEMPTS:
            raise ConfirmationFailed(
                peer.side, step, ack_attempt - 1, msg.message_id, msg,
                bytes_sent, retries,
            )
        drop_now = (
            fault is not None
            and fault.applies(peer.side, step)
            and ack_attempt <= fault.drops
        )
        if delay_s:
            # Simulated slow confirmation on this station/step.
            time.sleep(delay_s)
        if drop_now:
            fault_events.append(
                {
                    "type": "ack_lost",
                    "side": peer.side,
                    "step": step,
                    "ack_attempt": ack_attempt,
                    "message_id": msg.message_id,
                }
            )
            retries += 1
            if ack_attempt >= C.MAX_ACK_ATTEMPTS:
                raise ConfirmationFailed(
                    peer.side, step, ack_attempt, msg.message_id, msg,
                    bytes_sent, retries,
                )
            # The worker resends the exact stored message; the aggregator's
            # ingestion is idempotent for the identical message id/bytes.
            msg = peer.resend(trial_id, step)
            if msg.message_id != first_message.message_id or msg.wire_hex != first_message.wire_hex:
                raise ProtocolError(
                    f"retransmission differs from original for {peer.side} step {step}"
                )
            bytes_sent += msg.wire_bytes
            aggregator.ingest(msg)
            continue

        carryover = peer.acknowledge(trial_id, step, msg.message_id)
        confirm_end = time.perf_counter()
        break

    next_message: WireMessage | None = None
    next_prepare_end: float | None = None
    if next_weights is not None:
        if next_max_bytes is None:
            raise RuntimeError("next_max_bytes is required when preparing next round")
        next_message = peer.prepare(trial_id, step + 1, next_weights, next_max_bytes)
        next_prepare_end = time.perf_counter()

    return {
        "message": first_message.to_dict(),
        "attempts": ack_attempt,
        "retries": retries,
        "ack_dropped": retries > 0,
        "bytes_sent": int(bytes_sent),
        "carryover": carryover,
        "confirm_end_perf": confirm_end,
        "confirm_end_ms": _ms_since(clock_base),
        "next_prepare_end_perf": next_prepare_end,
        "next_prepare_end_ms": (
            _ms_since(clock_base) if next_prepare_end is not None else None
        ),
        "next_message": next_message,
    }


def _round_timeline(
    handshakes: dict[str, dict],
    *,
    has_next_round: bool,
) -> dict:
    """Ordering of confirmation ends and next-round prepare completions."""
    events: list[dict] = []
    confirm_ms: dict[str, float] = {}
    prepare_ms: dict[str, float | None] = {}
    for side in ("A", "B"):
        hs = handshakes[side]
        confirm_ms[side] = hs["confirm_end_ms"]
        prepare_ms[side] = hs["next_prepare_end_ms"]
        events.append(
            {
                "event": "confirm_end",
                "side": side,
                "at_ms": hs["confirm_end_ms"],
                "_perf": hs["confirm_end_perf"],
            }
        )
        if has_next_round and hs["next_prepare_end_perf"] is not None:
            events.append(
                {
                    "event": "next_prepare_end",
                    "side": side,
                    "at_ms": hs["next_prepare_end_ms"],
                    "_perf": hs["next_prepare_end_perf"],
                }
            )
    events.sort(key=lambda e: e["_perf"])
    for ev in events:
        ev.pop("_perf", None)

    confirm_order = sorted(
        ("A", "B"), key=lambda s: handshakes[s]["confirm_end_perf"]
    )
    next_prepare_order = [
        s for s in sorted(
            ("A", "B"), key=lambda s: (
                handshakes[s]["next_prepare_end_perf"]
                if handshakes[s]["next_prepare_end_perf"] is not None
                else float("inf")
            )
        )
        if handshakes[s]["next_prepare_end_perf"] is not None
    ]
    before_other_confirm: dict[str, bool | None] = {}
    for side in ("A", "B"):
        other = "B" if side == "A" else "A"
        prep = handshakes[side]["next_prepare_end_perf"]
        if prep is None:
            before_other_confirm[side] = None
        else:
            before_other_confirm[side] = bool(
                prep < handshakes[other]["confirm_end_perf"]
            )

    return {
        "events": events,
        "event_order": [f"{e['event']}:{e['side']}" for e in events],
        "confirm_end_ms": confirm_ms,
        "next_prepare_end_ms": prepare_ms,
        "confirm_order": confirm_order,
        "next_prepare_order": next_prepare_order,
        "next_prepare_before_other_confirm": before_other_confirm,
    }


def _totals(
    total_bytes: dict[str, int],
    total_message_bytes: dict[str, int],
    total_retries: dict[str, int],
) -> dict:
    return {
        "bytes_sent": dict(total_bytes),
        "bytes_sent_total": total_bytes["A"] + total_bytes["B"],
        "message_bytes": dict(total_message_bytes),
        "retransmit_bytes": {
            "A": total_bytes["A"] - total_message_bytes["A"],
            "B": total_bytes["B"] - total_message_bytes["B"],
        },
        "retries": dict(total_retries),
    }


def _build_report(
    *,
    tid: str,
    params: dict,
    execution: dict,
    fault: FaultSpec | None,
    fault_events: list[dict],
    step_traces: list[dict],
    initial_weights: list[float],
    initial_val_loss: float,
    final: dict,
    totals: dict,
    pipeline_summary: dict,
    status: str = "completed",
    failure: dict | None = None,
    discarded_next_prepares: dict | None = None,
) -> dict:
    report = {
        "trial_id": tid,
        "status": status,
        "params": params,
        "execution": execution,
        "wire": wire_format_info(),
        "model": {
            "kind": "linear registration model (NumPy)",
            "feature_names": C.FEATURE_NAMES,
            "target_names": C.TARGET_NAMES,
            "n_features": C.N_FEATURES,
            "n_targets": C.N_TARGETS,
            "n_params": C.N_PARAMS,
            "initial_weights": initial_weights,
        },
        "datasets": dataset_summary(),
        "fault": fault.to_dict() if fault is not None else None,
        "fault_events": fault_events,
        "steps": step_traces,
        "initial_val_loss": initial_val_loss,
        "final": final,
        "totals": totals,
        "pipeline": pipeline_summary,
    }
    if failure is not None:
        report["failed_side"] = failure["side"]
        report["failed_step"] = failure["step"]
        report["failure"] = failure
    if discarded_next_prepares is not None:
        report["discarded_next_prepares"] = discarded_next_prepares
    return report


def _step_trace(
    step: int,
    cap_bytes: dict[str, int],
    w_before: list[float],
    w_after: list[float],
    vl_before: float,
    vl_after: float,
    update_norm: float,
    first_messages: dict[str, WireMessage],
    handshakes: dict[str, dict],
    timeline: dict,
    pipeline: bool,
) -> dict:
    trace = {
        "step": step,
        "round": step + 1,
        "cap_bytes": dict(cap_bytes),
        "weights_before": w_before,
        "weights": w_after,
        "weights_after": w_after,
        "val_loss_before": vl_before,
        "val_loss": vl_after,
        "update_norm": update_norm,
        "messages": {s: handshakes[s]["message"] for s in ("A", "B")},
        "attempts": {s: handshakes[s]["attempts"] for s in ("A", "B")},
        "retries": {s: handshakes[s]["retries"] for s in ("A", "B")},
        "ack_dropped": {s: handshakes[s]["ack_dropped"] for s in ("A", "B")},
        "message_bytes": {s: first_messages[s].wire_bytes for s in ("A", "B")},
        "bytes_sent": {s: handshakes[s]["bytes_sent"] for s in ("A", "B")},
        "retransmit_bytes": {
            s: handshakes[s]["bytes_sent"] - first_messages[s].wire_bytes
            for s in ("A", "B")
        },
        "carryover": {s: handshakes[s]["carryover"] for s in ("A", "B")},
        "timeline": timeline,
        "pipeline_confirmation": bool(pipeline),
    }
    return trace


def _validate_trial_args(steps: int, lr: float, effective_caps: dict[str, int]) -> None:
    if not (C.MIN_STEPS <= steps <= C.MAX_STEPS):
        raise ValueError(f"steps must be in [{C.MIN_STEPS}, {C.MAX_STEPS}]")
    if not (C.MIN_LR <= float(lr) <= C.MAX_LR):
        raise ValueError(f"lr must be in [{C.MIN_LR}, {C.MAX_LR}]")
    for side, cap in effective_caps.items():
        if cap < C.MIN_MAX_BYTES_API or cap > C.MAX_MAX_BYTES_API:
            raise ValueError(
                f"cap for side {side} must be in [{C.MIN_MAX_BYTES_API}, "
                f"{C.MAX_MAX_BYTES_API}], got {cap}"
            )


def run_trial(
    peers: dict[str, Peer],
    *,
    steps: int = C.DEFAULT_STEPS,
    lr: float = C.DEFAULT_LR,
    max_bytes: int = C.DEFAULT_MAX_BYTES,
    caps: dict[str, int] | None = None,
    fault: FaultSpec | None = None,
    trial_id: str | None = None,
    val_data: tuple[np.ndarray, np.ndarray] | None = None,
    pipeline: bool = True,
) -> dict[str, Any]:
    """Execute one complete trial and return the JSON-serializable trace.

    ``pipeline=False`` reproduces the original serial run exactly;
    ``pipeline=True`` (default) overlaps confirmation with next-round packing
    while keeping the same per-step training state and wire bytes.
    """
    for side in ("A", "B"):
        if side not in peers:
            raise ValueError(f"missing peer for side {side!r}")

    steps = int(steps)
    effective_caps = {
        "A": int((caps or {}).get("A", max_bytes)),
        "B": int((caps or {}).get("B", max_bytes)),
    }
    _validate_trial_args(steps, lr, effective_caps)

    tid = trial_id or f"trial-{uuid.uuid4().hex[:12]}"
    for side, peer in peers.items():
        peer.create_trial(tid)

    val = val_data if val_data is not None else get_validation()
    X_val, y_val = val[0], val[1]
    aggregator = Aggregator(X_val, y_val)
    initial_weights = aggregator.weights_list()
    initial_val_loss = aggregator.validation_loss()

    fault_events: list[dict] = []
    step_traces: list[dict] = []
    total_bytes = {"A": 0, "B": 0}
    total_message_bytes = {"A": 0, "B": 0}
    total_retries = {"A": 0, "B": 0}
    clock_base = time.perf_counter()

    params = {
        "steps": steps,
        "lr": float(lr),
        "max_bytes": int(max_bytes),
        "caps": effective_caps,
        "aggregation": "W_{t+1} = W_t - lr * (Delta_A,t + Delta_B,t); "
                       "one update per step after both side messages arrive",
        "ack_policy": "ACK per (side, step); lost ACK triggers identical resend; "
                      "aggregator deduplicates by message_id/wire hash",
        "pipeline": bool(pipeline),
    }
    execution = {
        "mode": "pipeline" if pipeline else "serial",
        "pipeline": bool(pipeline),
        "concurrent_confirmation": bool(pipeline),
        "early_next_round_prepare": bool(pipeline),
        "ack_attempt_limit": C.MAX_ACK_ATTEMPTS,
        "next_update_gate": "both current-step confirmations complete AND both "
                            "next-step messages collected",
    }

    def final_report(
        status: str,
        final: dict,
        failure: dict | None = None,
        discarded: dict | None = None,
    ) -> dict:
        pipeline_summary = {
            "enabled": bool(pipeline),
            "concurrent_confirmation": bool(pipeline),
            "steps": [
                {
                    "step": st["step"],
                    "event_order": st["timeline"]["event_order"],
                    "confirm_order": st["timeline"]["confirm_order"],
                    "next_prepare_order": st["timeline"]["next_prepare_order"],
                    "next_prepare_before_other_confirm":
                        st["timeline"]["next_prepare_before_other_confirm"],
                }
                for st in step_traces
            ],
        }
        return _build_report(
            tid=tid,
            params=params,
            execution=execution,
            fault=fault,
            fault_events=fault_events,
            step_traces=step_traces,
            initial_weights=initial_weights,
            initial_val_loss=initial_val_loss,
            final=final,
            totals=_totals(total_bytes, total_message_bytes, total_retries),
            pipeline_summary=pipeline_summary,
            status=status,
            failure=failure,
            discarded_next_prepares=discarded,
        )

    # ------------------------------------------------------------------
    # Pipelined mode
    # ------------------------------------------------------------------
    if pipeline:
        prepared: dict[str, WireMessage] = {}
        w0 = aggregator.weights_list()
        # Round 0 has no previous confirmation to overlap with.
        for side in ("A", "B"):
            msg = peers[side].prepare(tid, 0, w0, effective_caps[side])
            prepared[side] = msg
            total_message_bytes[side] += msg.wire_bytes

        for t in range(steps):
            w_before = aggregator.weights_list()
            vl_before = aggregator.validation_loss()
            first_messages = prepared

            for side in ("A", "B"):
                aggregator.ingest(first_messages[side])

            if not aggregator.apply_if_complete(t, float(lr)):
                raise RuntimeError(f"aggregator did not apply round {t}")

            vl_after = aggregator.validation_loss()
            w_after = aggregator.weights_list()
            last_round = t == steps - 1

            # Confirmations are independent per station: run them in
            # parallel.  Each station may prepare its next round as soon as
            # its own ACK/deduction is done.
            handshakes: dict[str, dict] = {}
            failures: dict[str, ConfirmationFailed] = {}
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix=f"ack-{tid}") as ex:
                futures = {
                    side: ex.submit(
                        _confirm_one,
                        peers[side],
                        tid,
                        t,
                        first_messages[side],
                        fault,
                        aggregator,
                        fault_events,
                        clock_base=clock_base,
                        next_weights=None if last_round else w_after,
                        next_max_bytes=None if last_round else effective_caps[side],
                    )
                    for side in ("A", "B")
                }
                for side in ("A", "B"):
                    try:
                        handshakes[side] = futures[side].result()
                    except ConfirmationFailed as exc:
                        failures[side] = exc

            if failures:
                # Current-step update was already applied before confirmations
                # (same as serial mode).  Count the bytes that were actually
                # on the wire, including the failed side's resends.
                for side, hs in handshakes.items():
                    total_bytes[side] += hs["bytes_sent"]
                    total_retries[side] += hs["retries"]
                for side, exc in failures.items():
                    total_bytes[side] += exc.bytes_sent
                    total_retries[side] += exc.retries

                # Any early next-round message is discarded: it is never
                # ingested, so it cannot trigger the next weight update.
                discarded: dict[str, dict] = {}
                for side, hs in handshakes.items():
                    nxt = hs["next_message"]
                    if nxt is not None:
                        discarded[side] = {
                            "step": nxt.step,
                            "message_id": nxt.message_id,
                            "bytes": nxt.wire_bytes,
                            "sha256": nxt.sha256,
                            "applied_to_update": False,
                        }

                # Deterministic primary failure: A before B.
                failure = failures.get("A") or failures.get("B")
                fail_carry = {
                    side: (handshakes[side]["carryover"] if side in handshakes else None)
                    for side in ("A", "B")
                }
                failure_dict = {
                    "side": failure.side,
                    "step": failure.step,
                    "round": failure.step + 1,
                    "types": "ack_attempts_exhausted",
                    "ack_attempts": failure.attempts,
                    "message_id": failure.message_id,
                    "message_sha256": failure.message.sha256,
                    "retries": failure.retries,
                    "bytes_sent": failure.bytes_sent,
                    "failures": [
                        {
                            "side": s,
                            "step": ex.step,
                            "ack_attempts": ex.attempts,
                            "retries": ex.retries,
                            "bytes_sent": ex.bytes_sent,
                        }
                        for s, ex in sorted(failures.items())
                    ],
                    "completed_steps": len(step_traces),
                    "weights_after_current_step": w_after,
                    "val_loss_after_current_step": vl_after,
                    "next_update_applied": False,
                }
                return final_report(
                    status="confirmation_failed",
                    final={
                        "weights": aggregator.weights_list(),
                        "val_loss": aggregator.validation_loss(),
                        "carryover": fail_carry,
                    },
                    failure=failure_dict,
                    discarded=discarded,
                )

            for side in ("A", "B"):
                hs = handshakes[side]
                total_bytes[side] += hs["bytes_sent"]
                total_retries[side] += hs["retries"]

            timeline = _round_timeline(handshakes, has_next_round=not last_round)
            step_traces.append(
                _step_trace(
                    t, effective_caps, w_before, w_after, vl_before, vl_after,
                    aggregator.update_norms.get(t, 0.0),
                    first_messages, handshakes, timeline, pipeline=True,
                )
            )

            if not last_round:
                prepared = {}
                for side in ("A", "B"):
                    nxt = handshakes[side]["next_message"]
                    if nxt is None:
                        raise RuntimeError(
                            f"missing early next-round message for {side} step {t + 1}"
                        )
                    prepared[side] = nxt
                    total_message_bytes[side] += nxt.wire_bytes

        final_carryover = {
            side: (
                peers[side].carryover(tid)
                if hasattr(peers[side], "carryover")
                else step_traces[-1]["carryover"][side]
            )
            for side in ("A", "B")
        }
        return final_report(
            status="completed",
            final={
                "weights": aggregator.weights_list(),
                "val_loss": aggregator.validation_loss(),
                "carryover": final_carryover,
            },
        )

    # ------------------------------------------------------------------
    # Serial mode (original engine behaviour, kept for equivalence checks)
    # ------------------------------------------------------------------
    for t in range(steps):
        w_before = aggregator.weights_list()
        vl_before = aggregator.validation_loss()

        first_messages: dict[str, WireMessage] = {}
        for side in ("A", "B"):
            msg = peers[side].prepare(tid, t, w_before, effective_caps[side])
            first_messages[side] = msg
            aggregator.ingest(msg)
            total_message_bytes[side] += msg.wire_bytes

        if not aggregator.apply_if_complete(t, float(lr)):
            raise RuntimeError(f"aggregator did not apply round {t}")

        vl_after = aggregator.validation_loss()
        w_after = aggregator.weights_list()

        handshakes: dict[str, dict] = {}
        failures: dict[str, ConfirmationFailed] = {}
        for side in ("A", "B"):
            try:
                handshakes[side] = _confirm_one(
                    peers[side], tid, t, first_messages[side],
                    fault, aggregator, fault_events,
                    clock_base=clock_base,
                )
            except ConfirmationFailed as exc:
                failures[side] = exc
        if failures:
            for side, hs in handshakes.items():
                total_bytes[side] += hs["bytes_sent"]
                total_retries[side] += hs["retries"]
            for side, exc in failures.items():
                total_bytes[side] += exc.bytes_sent
                total_retries[side] += exc.retries
            fail_carry = {
                side: (handshakes[side]["carryover"] if side in handshakes else None)
                for side in ("A", "B")
            }
            failure = failures.get("A") or failures.get("B")
            failure_dict = {
                "side": failure.side,
                "step": failure.step,
                "round": failure.step + 1,
                "types": "ack_attempts_exhausted",
                "ack_attempts": failure.attempts,
                "message_id": failure.message_id,
                "message_sha256": failure.message.sha256,
                "retries": failure.retries,
                "bytes_sent": failure.bytes_sent,
                "failures": [
                    {
                        "side": s,
                        "step": ex.step,
                        "ack_attempts": ex.attempts,
                        "retries": ex.retries,
                        "bytes_sent": ex.bytes_sent,
                    }
                    for s, ex in sorted(failures.items())
                ],
                "completed_steps": len(step_traces),
                "weights_after_current_step": w_after,
                "val_loss_after_current_step": vl_after,
                "next_update_applied": False,
            }
            return final_report(
                status="confirmation_failed",
                final={
                    "weights": aggregator.weights_list(),
                    "val_loss": aggregator.validation_loss(),
                    "carryover": fail_carry,
                },
                failure=failure_dict,
                discarded={},
            )

        for side in ("A", "B"):
            hs = handshakes[side]
            total_bytes[side] += hs["bytes_sent"]
            total_retries[side] += hs["retries"]

        timeline = _round_timeline(handshakes, has_next_round=False)
        step_traces.append(
            _step_trace(
                t, effective_caps, w_before, w_after, vl_before, vl_after,
                aggregator.update_norms.get(t, 0.0),
                first_messages, handshakes, timeline, pipeline=False,
            )
        )

    final_carryover = {
        side: (
            peers[side].carryover(tid)
            if hasattr(peers[side], "carryover")
            else step_traces[-1]["carryover"][side]
        )
        for side in ("A", "B")
    }
    return final_report(
        status="completed",
        final={
            "weights": aggregator.weights_list(),
            "val_loss": aggregator.validation_loss(),
            "carryover": final_carryover,
        },
    )


def state_signature(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-step training-state fingerprint used by the fault-parity check."""
    sig = []
    for st in report["steps"]:
        sig.append(
            {
                "step": st["step"],
                "weights": st["weights"],
                "val_loss": st["val_loss"],
                "carryover": {
                    side: {
                        "pending_coords": st["carryover"][side]["pending_coords"],
                        "pending_wire_bytes": st["carryover"][side]["pending_wire_bytes"],
                        "pending_l1": st["carryover"][side]["pending_l1"],
                        "coordinates": st["carryover"][side]["coordinates"],
                    }
                    for side in ("A", "B")
                },
            }
        )
    return sig


def compare_reports(baseline: dict[str, Any], faulted: dict[str, Any]) -> dict[str, Any]:
    """Compare a clean run against a fault-injected run.

    The training state (weights, validation loss, both carryovers) must be
    identical at every step; only retransmission traffic may differ.
    """
    base_sig = state_signature(baseline)
    fault_sig = state_signature(faulted)
    per_step = []
    max_weight_diff = 0.0
    max_val_diff = 0.0
    max_carry_diff = 0.0
    state_identical = len(base_sig) == len(fault_sig)

    for bs, fs in zip(base_sig, fault_sig):
        w_diff = max(
            abs(a - b) for a, b in zip(bs["weights"], fs["weights"])
        ) if bs["weights"] else 0.0
        v_diff = abs(bs["val_loss"] - fs["val_loss"])
        c_diff = 0.0
        for side in ("A", "B"):
            bc = bs["carryover"][side]
            fc = fs["carryover"][side]
            c_diff = max(
                c_diff,
                abs(bc["pending_l1"] - fc["pending_l1"]),
                abs(bc["pending_wire_bytes"] - fc["pending_wire_bytes"]),
                abs(bc["pending_coords"] - fc["pending_coords"]),
            )
            b_coords = [(c["index"], c["value"]) for c in bc["coordinates"]]
            f_coords = [(c["index"], c["value"]) for c in fc["coordinates"]]
            if b_coords != f_coords:
                state_identical = False
        max_weight_diff = max(max_weight_diff, w_diff)
        max_val_diff = max(max_val_diff, v_diff)
        max_carry_diff = max(max_carry_diff, c_diff)
        if w_diff != 0.0 or v_diff != 0.0 or c_diff != 0.0:
            state_identical = False
        per_step.append(
            {
                "step": bs["step"],
                "weights_max_abs_diff": w_diff,
                "val_loss_diff": v_diff,
                "carryover_max_diff": c_diff,
                "baseline_bytes_sent": baseline["steps"][bs["step"]]["bytes_sent"],
                "fault_bytes_sent": faulted["steps"][fs["step"]]["bytes_sent"],
                "fault_retries": faulted["steps"][fs["step"]]["retries"],
            }
        )

    traffic_diff = {
        side: faulted["totals"]["bytes_sent"][side] - baseline["totals"]["bytes_sent"][side]
        for side in ("A", "B")
    }
    return {
        "state_identical": bool(state_identical),
        "max_weights_abs_diff": max_weight_diff,
        "max_val_loss_diff": max_val_diff,
        "max_carryover_diff": max_carry_diff,
        "per_step": per_step,
        "traffic_bytes_extra_fault_run": traffic_diff,
        "baseline_totals_bytes": baseline["totals"]["bytes_sent"],
        "fault_totals_bytes": faulted["totals"]["bytes_sent"],
        "fault_events": faulted.get("fault_events", []),
    }


def compare_serial_pipeline(serial: dict[str, Any], pipelined: dict[str, Any]) -> dict[str, Any]:
    """Exact equivalence report between the original serial run and pipeline.

    In addition to the training state, the actual per-step wire bytes must be
    identical under the same parameters and ACK-loss settings.
    """
    base = compare_reports(serial, pipelined)
    state = base["state_identical"]
    byte_mismatch: list[dict] = []
    max_step_byte_diff = 0
    if len(serial["steps"]) != len(pipelined["steps"]):
        state = False
    for ss, ps in zip(serial["steps"], pipelined["steps"]):
        diffs = {
            side: ps["bytes_sent"][side] - ss["bytes_sent"][side]
            for side in ("A", "B")
        }
        max_step_byte_diff = max(max_step_byte_diff, *[abs(v) for v in diffs.values()])
        if any(v != 0 for v in diffs.values()):
            byte_mismatch.append({"step": ss["step"], "bytes_sent_diff": diffs})
            state = False
    totals_diff = {
        side: pipelined["totals"]["bytes_sent"][side]
        - serial["totals"]["bytes_sent"][side]
        for side in ("A", "B")
    }
    if any(v != 0 for v in totals_diff.values()):
        state = False
    return {
        "state_identical": bool(state),
        "max_weights_abs_diff": base["max_weights_abs_diff"],
        "max_val_loss_diff": base["max_val_loss_diff"],
        "max_carryover_diff": base["max_carryover_diff"],
        "max_step_bytes_sent_diff": max_step_byte_diff,
        "step_byte_mismatches": byte_mismatch,
        "totals_bytes_sent_diff": totals_diff,
        "serial_totals_bytes": serial["totals"]["bytes_sent"],
        "pipeline_totals_bytes": pipelined["totals"]["bytes_sent"],
    }


class ProtocolError(RuntimeError):
    """Raised when the wire protocol violates the round/message contract."""
