"""In-process peer implementation backed by :class:`app.core.worker.Worker`."""

from __future__ import annotations

from .worker import Worker
from .wire import WireMessage


class LocalPeer:
    """Adapter exposing the engine :class:`Peer` protocol over a local Worker."""

    def __init__(self, worker: Worker):
        self.worker = worker
        self.side = worker.side

    def create_trial(self, trial_id: str) -> dict:
        return self.worker.create_trial(trial_id)

    def prepare(self, trial_id: str, step: int, weights_flat: list[float],
                max_bytes: int) -> WireMessage:
        return self.worker.prepare(trial_id, step, weights_flat, max_bytes)

    def resend(self, trial_id: str, step: int) -> WireMessage:
        return self.worker.resend(trial_id, step)

    def acknowledge(self, trial_id: str, step: int, message_id: str) -> dict:
        return self.worker.ack(trial_id, step, message_id)

    def carryover(self, trial_id: str) -> dict:
        return self.worker.carryover(trial_id)


def build_local_peers() -> dict[str, LocalPeer]:
    """Build the two CPU workers from their built-in NumPy samples."""
    return {"A": LocalPeer(Worker("A")), "B": LocalPeer(Worker("B"))}
