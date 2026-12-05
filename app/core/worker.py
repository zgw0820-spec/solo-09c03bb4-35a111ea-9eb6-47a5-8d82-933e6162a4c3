"""CPU worker: owns one station's built-in samples and its gradient queue.

The worker is deliberately transport-agnostic: the same class is used

* in-process by :mod:`app.core.engine` for the self-test / ``WORKER_MODE=local``
  API, and
* behind the FastAPI worker service in ``app/worker_main.py`` (one container
  per station in the Docker Compose topology).

Accounting invariant
--------------------
``pending`` is a float32 vector of gradient mass that has been computed but
not yet confirmed delivered.  At round ``t`` the freshly computed local
gradient is *stacked* onto it (``pending += g_t``).  :meth:`prepare` packs a
budget-limited message but does not remove anything; only :meth:`ack` (after
the aggregator's confirmation reaches the worker) deducts the exact encoded
values of the acknowledged pairs.  A lost confirmation therefore leaves
``pending`` untouched and the same message can be re-sent byte-for-byte.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import config as C
from .data import StationData, get_station
from .model import local_gradient
from .wire import WireMessage, carryover_dict, pack_message


@dataclass
class TrialState:
    trial_id: str
    max_bytes: int | None = None
    pending: np.ndarray = field(default_factory=lambda: np.zeros(C.N_PARAMS, dtype=np.float32))
    outbox: dict[int, WireMessage] = field(default_factory=dict)
    acked_steps: set[int] = field(default_factory=set)
    prepared_steps: set[int] = field(default_factory=set)


class Worker:
    """One printing-station gradient worker (side ``"A"`` or ``"B"``)."""

    def __init__(self, side: str, station: StationData | None = None):
        self.side = side.upper()
        if self.side not in ("A", "B"):
            raise ValueError(f"side must be 'A' or 'B', got {side!r}")
        self.station = station or get_station(self.side)
        self.trials: dict[str, TrialState] = {}

    # -- trial lifecycle -----------------------------------------------------

    def create_trial(self, trial_id: str, max_bytes: int | None = None) -> dict:
        self.trials[trial_id] = TrialState(trial_id=trial_id, max_bytes=max_bytes)
        return {
            "trial_id": trial_id,
            "side": self.side,
            "n_samples": self.station.n_samples,
            "seed": self.station.seed,
            "n_params": C.N_PARAMS,
        }

    def _state(self, trial_id: str) -> TrialState:
        try:
            return self.trials[trial_id]
        except KeyError as exc:
            raise KeyError(f"unknown trial {trial_id!r} on worker {self.side}") from exc

    # -- round protocol ------------------------------------------------------

    def prepare(self, trial_id: str, step: int, weights_flat, max_bytes: int) -> WireMessage:
        """Compute this round's local gradient, stack it, and pack a message.

        Called exactly once per round by the orchestrator.  The returned
        message is stored in the outbox so :meth:`resend` can reproduce the
        identical bytes after a lost confirmation.
        """
        st = self._state(trial_id)
        step = int(step)
        if step in st.prepared_steps:
            # Preparing one round twice would stack the same gradient twice.
            # Early/prepared messages are re-sent via :meth:`resend`.
            raise ValueError(
                f"round {step} already prepared on worker {self.side}; use resend"
            )
        w = np.asarray(weights_flat, dtype=np.float64)
        if w.shape != (C.N_PARAMS,):
            raise ValueError(f"weights must have shape ({C.N_PARAMS},), got {w.shape}")

        g = local_gradient(w, self.station.X, self.station.y)
        g32 = g.astype(np.float32)
        # Stack the fresh gradient onto the not-yet-delivered remainder.
        st.pending = st.pending + g32

        message = pack_message(
            st.pending,
            int(max_bytes),
            side=self.side,
            step=step,
            message_id=f"{self.side}-t{step}",
        )
        st.outbox[step] = message
        st.prepared_steps.add(step)
        return message

    def resend(self, trial_id: str, step: int) -> WireMessage:
        """Re-send the stored message for a round (identical bytes/id)."""
        st = self._state(trial_id)
        try:
            return st.outbox[int(step)]
        except KeyError as exc:
            raise KeyError(
                f"no stored message for trial {trial_id!r} step {step} on {self.side}"
            ) from exc

    def ack(self, trial_id: str, step: int, message_id: str) -> dict:
        """Apply confirmation: deduct the delivered gradient from pending."""
        st = self._state(trial_id)
        msg = st.outbox.get(int(step))
        if msg is None:
            raise KeyError(f"no message for trial {trial_id!r} step {step}")
        if msg.message_id != message_id:
            raise ValueError(
                f"ack message_id mismatch: got {message_id!r}, "
                f"expected {msg.message_id!r}"
            )
        if int(step) in st.acked_steps:
            # Idempotent ACK: return current carryover without double deduct.
            return carryover_dict(st.pending)

        for idx, value in msg.pairs:
            delivered = np.float32(value)
            # pending is float32 and ``value`` is exactly the packed element,
            # so the subtraction removes the coordinate exactly (to zero).
            st.pending[int(idx)] = st.pending[int(idx)] - delivered
        st.acked_steps.add(int(step))
        return carryover_dict(st.pending)

    def carryover(self, trial_id: str) -> dict:
        return carryover_dict(self._state(trial_id).pending)

    def close_trial(self, trial_id: str) -> None:
        self.trials.pop(trial_id, None)
