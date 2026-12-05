"""Deterministic synchronous round engine for the two-station trial.

The engine is transport-agnostic: a :class:`Peer` knows how to prepare /
resend / acknowledge a round on one station's worker.  Two implementations
exist:

* :class:`app.core.peers.LocalPeer` — in-process :class:`Worker` objects
  (used by ``scripts/selftest.py`` and the API's ``WORKER_MODE=local``);
* :class:`app.http_client.HttpWorkerPeer` — JSON-over-HTTP clients for the
  two worker containers in Docker Compose.

Round timeline (step ``t``)
---------------------------
1. Aggregator holds ``W_t``; each worker computes its local gradient at
   ``W_t``, stacks it onto its pending remainder and packs one cap-limited
   message (no deduction yet).
2. Both messages are ingested by the aggregator; once the same step has both
   sides, ``W_{t+1}`` is applied exactly once (duplicate resends are idempotent).
3. Confirmation (ACK) phase per side.  A fault policy may drop the first
   ``drops`` ACK attempts for a configured ``(side, step)``.  On a dropped
   ACK the worker is asked to resend the *same* stored message (identical
   bytes/id); the aggregator ignores the duplicate; the next ACK is delivered
   and the worker deducts the acknowledged gradient.
4. The step trace records actual wire bytes handed to the link (including
   retransmissions), the weights, both sides' carryover and validation loss.

Because every recovery path converges to the same deduction and the same
aggregator update, a faulted run is state-for-state identical to a clean run
(only the on-wire byte count of the retransmitted round differs).
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass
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
    drops: int = 1        # number of ACK attempts to drop (each => one resend)

    def to_dict(self) -> dict:
        return {"side": self.side, "step": self.step, "drops": self.drops}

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
        if not (1 <= drops <= C.MAX_ACK_ATTEMPTS - 2):
            raise ValueError(f"fault.drops must be in [1, {C.MAX_ACK_ATTEMPTS - 2}]")
        return FaultSpec(side=side, step=step, drops=drops)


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


def _handshake(
    peer: Peer,
    trial_id: str,
    step: int,
    first_message: WireMessage,
    fault: FaultSpec | None,
    aggregator: Aggregator,
    fault_events: list[dict],
) -> dict:
    """Run the ACK / resend handshake for one side of one round."""
    msg = first_message
    bytes_sent = msg.wire_bytes
    retries = 0
    ack_attempt = 0
    carryover: dict[str, Any] = {}

    while True:
        ack_attempt += 1
        drop_now = (
            fault is not None
            and fault.side == peer.side
            and fault.step == step
            and ack_attempt <= fault.drops
        )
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
            if retries > C.MAX_ACK_ATTEMPTS:
                raise RuntimeError(
                    f"too many resend attempts for {peer.side} step {step}"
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
        break

    return {
        "message": msg.to_dict(),
        "attempts": ack_attempt,
        "retries": retries,
        "ack_dropped": retries > 0,
        "bytes_sent": int(bytes_sent),
        "carryover": carryover,
    }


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
) -> dict[str, Any]:
    """Execute one complete trial and return the JSON-serializable trace."""
    for side in ("A", "B"):
        if side not in peers:
            raise ValueError(f"missing peer for side {side!r}")

    steps = int(steps)
    if not (C.MIN_STEPS <= steps <= C.MAX_STEPS):
        raise ValueError(f"steps must be in [{C.MIN_STEPS}, {C.MAX_STEPS}]")
    if not (C.MIN_LR <= float(lr) <= C.MAX_LR):
        raise ValueError(f"lr must be in [{C.MIN_LR}, {C.MAX_LR}]")

    effective_caps = {
        "A": int((caps or {}).get("A", max_bytes)),
        "B": int((caps or {}).get("B", max_bytes)),
    }
    for side, cap in effective_caps.items():
        if cap < C.MIN_MAX_BYTES_API or cap > C.MAX_MAX_BYTES_API:
            raise ValueError(
                f"cap for side {side} must be in [{C.MIN_MAX_BYTES_API}, "
                f"{C.MAX_MAX_BYTES_API}], got {cap}"
            )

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

    for t in range(steps):
        w_before = aggregator.weights_list()
        vl_before = aggregator.validation_loss()

        # -- phase 1: workers compute + pack one message each ---------------
        first_messages: dict[str, WireMessage] = {}
        for side in ("A", "B"):
            msg = peers[side].prepare(tid, t, w_before, effective_caps[side])
            first_messages[side] = msg
            aggregator.ingest(msg)
            total_message_bytes[side] += msg.wire_bytes

        # -- phase 2: both same-step messages present -> one update ---------
        if not aggregator.apply_if_complete(t, float(lr)):
            raise RuntimeError(f"aggregator did not apply round {t}")

        vl_after = aggregator.validation_loss()
        w_after = aggregator.weights_list()

        # -- phase 3: ACK / resend handshake -------------------------------
        handshakes: dict[str, dict] = {}
        for side in ("A", "B"):
            hs = _handshake(
                peers[side], tid, t, first_messages[side],
                fault, aggregator, fault_events,
            )
            handshakes[side] = hs
            total_bytes[side] += hs["bytes_sent"]
            total_retries[side] += hs["retries"]

        step_traces.append(
            {
                "step": t,
                "round": t + 1,
                "cap_bytes": dict(effective_caps),
                "weights_before": w_before,
                "weights": w_after,
                "weights_after": w_after,
                "val_loss_before": vl_before,
                "val_loss": vl_after,
                "update_norm": aggregator.update_norms.get(t, 0.0),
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
            }
        )

    # Final carryover: prefer an explicit worker query; local peers expose
    # ``carryover``; HTTP peers do too via the client wrapper.
    final_carryover = {
        side: (
            peers[side].carryover(tid)
            if hasattr(peers[side], "carryover")
            else step_traces[-1]["carryover"][side]
        )
        for side in ("A", "B")
    }

    return {
        "trial_id": tid,
        "params": {
            "steps": steps,
            "lr": float(lr),
            "max_bytes": int(max_bytes),
            "caps": effective_caps,
            "aggregation": "W_{t+1} = W_t - lr * (Delta_A,t + Delta_B,t); "
                           "one update per step after both side messages arrive",
            "ack_policy": "ACK per (side, step); lost ACK triggers identical resend; "
                          "aggregator deduplicates by message_id/wire hash",
        },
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
        "final": {
            "weights": aggregator.weights_list(),
            "val_loss": aggregator.validation_loss(),
            "carryover": final_carryover,
        },
        "totals": {
            "bytes_sent": dict(total_bytes),
            "bytes_sent_total": total_bytes["A"] + total_bytes["B"],
            "message_bytes": dict(total_message_bytes),
            "retransmit_bytes": {
                "A": total_bytes["A"] - total_message_bytes["A"],
                "B": total_bytes["B"] - total_message_bytes["B"],
            },
            "retries": dict(total_retries),
        },
    }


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
