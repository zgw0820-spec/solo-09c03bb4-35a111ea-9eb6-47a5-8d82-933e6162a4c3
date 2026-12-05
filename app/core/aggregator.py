"""Aggregator: collects both stations' same-step messages and updates weights.

The aggregator lives in the FastAPI (API) process.  It never talks to the
workers directly except through the transport peer used by the engine.

Update rule
-----------
For round ``t``, once **both** side ``A`` and side ``B`` messages for step
``t`` have been ingested, the shared flat weights are updated once::

    W_{t+1} = W_t - lr * (Delta_A,t + Delta_B,t)

where each ``Delta_s,t`` is the sparse (budget-limited, carryover-stacked)
gradient chunk decoded from that side's message (float32 values widened to
float64).  Messages are keyed by ``(step, side, message_id)`` and duplicate
retransmissions are idempotent, so a lost-ACK resend never applies the same
gradient twice.

Pipeline mode runs the two stations' confirmation handshakes concurrently,
so ingestion is lock-protected; the weight update stays a single
orchestrator-thread operation and is bit-identical to the serial engine.
"""

from __future__ import annotations

import threading

import numpy as np

from . import config as C
from .model import mse_loss
from .wire import WireMessage


class Aggregator:
    def __init__(self, X_val: np.ndarray, y_val: np.ndarray,
                 initial_weights: np.ndarray | None = None):
        self.X_val = X_val
        self.y_val = y_val
        self.w = (
            np.zeros(C.N_PARAMS, dtype=np.float64)
            if initial_weights is None
            else np.asarray(initial_weights, dtype=np.float64).copy()
        )
        #: step -> {side: WireMessage}
        self.inbox: dict[int, dict[str, WireMessage]] = {}
        self.applied_steps: set[int] = set()
        self.update_norms: dict[int, float] = {}
        # Confirmations of both stations may run concurrently (pipeline mode);
        # ingestion is therefore serialised.  The weight update itself only
        # happens on the orchestrating thread, after both messages arrived.
        self._lock = threading.Lock()

    # -- ingestion / idempotency --------------------------------------------

    def ingest(self, message: WireMessage) -> bool:
        """Store a message. Returns ``True`` if it was a new delivery."""
        with self._lock:
            bucket = self.inbox.setdefault(int(message.step), {})
            existing = bucket.get(message.side)
            if existing is None:
                bucket[message.side] = message
                return True
            if existing.message_id != message.message_id or existing.wire_hex != message.wire_hex:
                raise ProtocolError(
                    f"conflicting messages for step {message.step} side {message.side}: "
                    f"{existing.message_id} vs {message.message_id}"
                )
            # Identical retransmission (ACK loss recovery): no-op.
            return False

    def has_both(self, step: int) -> bool:
        bucket = self.inbox.get(int(step))
        return bool(bucket) and all(s in bucket for s in ("A", "B"))

    # -- weight update -------------------------------------------------------

    def apply_if_complete(self, step: int, lr: float) -> bool:
        """Apply the round update exactly once when both messages are present."""
        step = int(step)
        if step in self.applied_steps:
            return False
        if not self.has_both(step):
            return False

        delta = np.zeros(C.N_PARAMS, dtype=np.float64)
        for side in ("A", "B"):
            msg = self.inbox[step][side]
            for idx, value in msg.pairs:
                delta[int(idx)] += float(np.float64(np.float32(value)))

        # Exactly one update per step, in the same order and with the same
        # operands as the serial engine -> bit-identical weights.
        with self._lock:
            self.w = self.w - float(lr) * delta
            self.applied_steps.add(step)
            self.update_norms[step] = float(np.linalg.norm(delta))
        return True

    # -- metrics -------------------------------------------------------------

    def validation_loss(self) -> float:
        return mse_loss(self.w, self.X_val, self.y_val)

    def weights_list(self) -> list[float]:
        return [float(v) for v in self.w]


class ProtocolError(RuntimeError):
    """Raised when the wire protocol violates the round/message contract."""
