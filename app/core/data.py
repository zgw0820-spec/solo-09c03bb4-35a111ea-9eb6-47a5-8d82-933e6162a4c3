"""Built-in NumPy samples for the two printing stations and validation.

The data is synthetic but physically motivated: each sheet's registration
error ``(dx, dy)`` is a linear function of the press process variables plus
a station-specific offset and measurement/process noise.  Station A and B run
in different operating envelopes (different speed/temperature/humidity means)
and have slightly different noise floors, so a joint model benefits from both
sides while the narrowband cap changes how much gradient mass reaches the
aggregator per round.

Everything is generated from fixed seeds at import time and cached, so every
run (and every Docker replica) starts from identical built-in samples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as C


@dataclass(frozen=True)
class StationData:
    side: str
    seed: int
    n_samples: int
    X: np.ndarray          # (n, N_FEATURES) float64
    y: np.ndarray          # (n, N_TARGETS) float64, registration offset in µm
    noise_sigma: float
    operating_means: tuple[float, ...]


# ---------------------------------------------------------------------------
# Fixed ground-truth registration model (normalised feature units -> µm)
# ---------------------------------------------------------------------------

#: True coefficient matrix W_true with shape (N_FEATURES, N_TARGETS).
#: Rows follow C.FEATURE_NAMES; columns are dx, dy.
W_TRUE = np.array(
    [
        [0.35, -0.25],   # bias (base registration offset, µm)
        [0.90, 0.15],    # speed
        [0.25, 0.85],    # viscosity
        [0.70, 0.55],    # temp
        [-0.45, 0.80],   # humidity
        [0.65, -0.35],   # pressure
        [0.55, 0.45],    # moisture
        [-0.80, 0.25],   # tension
        [0.30, -0.70],   # hardness
        [0.40, 0.40],    # ambient
        [1.15, -0.95],   # station_b indicator: station B offset
    ],
    dtype=np.float64,
)

#: Per-station operating-envelope shifts for the 9 physical columns
#: (speed .. ambient), in standardised units.
_STATION_SHIFTS = {
    "A": np.array([0.85, 0.10, 0.55, -0.35, -0.20, 0.15, -0.10, 0.05, 0.30]),
    "B": np.array([-0.65, -0.15, -0.30, 0.75, 0.55, -0.25, 0.20, -0.05, -0.20]),
}

_STATION_NOISE = {"A": 0.12, "B": 0.18}


def _generate(side: str, seed: int, n: int) -> StationData:
    rng = np.random.default_rng(seed)
    # Physical process variables: standardised around the station envelope.
    phys = rng.normal(size=(n, C.N_FEATURES - 2))
    phys = phys + _STATION_SHIFTS[side][None, :]
    # Mild per-feature scale so columns are not perfectly isotropic.
    scales = np.array([1.00, 0.90, 1.10, 0.95, 1.05, 1.00, 0.90, 1.10, 1.00])
    phys = phys * scales[None, :]

    X = np.empty((n, C.N_FEATURES), dtype=np.float64)
    X[:, 0] = 1.0                       # bias
    X[:, 1:1 + (C.N_FEATURES - 2)] = phys
    X[:, C.N_FEATURES - 1] = 0.0 if side == "A" else 1.0   # station_b

    sigma = _STATION_NOISE[side]
    noise = rng.normal(scale=sigma, size=(n, C.N_TARGETS))
    y = X @ W_TRUE + noise
    return StationData(
        side=side,
        seed=seed,
        n_samples=n,
        X=X,
        y=y,
        noise_sigma=sigma,
        operating_means=tuple(float(v) for v in _STATION_SHIFTS[side]),
    )


# ---------------------------------------------------------------------------
# Cached built-in datasets
# ---------------------------------------------------------------------------

_STATION_CACHE: dict[str, StationData] = {}
_VALIDATION_CACHE: tuple[np.ndarray, np.ndarray, int] | None = None


def get_station(side: str) -> StationData:
    """Return the fixed built-in sample set for station ``"A"`` or ``"B"``."""
    side = side.upper()
    if side not in ("A", "B"):
        raise ValueError(f"unknown station side: {side!r} (expected 'A' or 'B')")
    if side not in _STATION_CACHE:
        seed = C.SEED_STATION_A if side == "A" else C.SEED_STATION_B
        _STATION_CACHE[side] = _generate(side, seed, C.N_TRAIN_PER_STATION)
    return _STATION_CACHE[side]


def get_validation() -> tuple[np.ndarray, np.ndarray, int]:
    """Independent mixed-station validation set (fixed seed).

    Returns ``(X_val, y_val, seed)`` with balanced station coverage.
    """
    global _VALIDATION_CACHE
    if _VALIDATION_CACHE is None:
        half = C.N_VALIDATION // 2
        a = _generate("A", C.SEED_VALIDATION, half)
        b = _generate("B", C.SEED_VALIDATION + 1, C.N_VALIDATION - half)
        X = np.concatenate([a.X, b.X], axis=0)
        y = np.concatenate([a.y, b.y], axis=0)
        # Shuffle with a dedicated RNG so station order is not grouped.
        rng = np.random.default_rng(C.SEED_VALIDATION + 2)
        perm = rng.permutation(X.shape[0])
        _VALIDATION_CACHE = (X[perm], y[perm], C.SEED_VALIDATION)
    return _VALIDATION_CACHE


def dataset_summary() -> dict:
    """JSON-serializable description of the built-in samples."""
    Xv, yv, seed_v = get_validation()
    out = {"validation": {"n_samples": int(Xv.shape[0]), "seed": seed_v,
                          "targets": C.TARGET_NAMES}}
    for side in ("A", "B"):
        d = get_station(side)
        out[side] = {
            "n_samples": d.n_samples,
            "seed": d.seed,
            "noise_sigma_um": d.noise_sigma,
            "feature_names": C.FEATURE_NAMES,
            "target_names": C.TARGET_NAMES,
            "y_mean_um": [float(v) for v in d.y.mean(axis=0)],
            "y_std_um": [float(v) for v in d.y.std(axis=0)],
        }
    out["validation"]["y_mean_um"] = [float(v) for v in yv.mean(axis=0)]
    out["validation"]["y_std_um"] = [float(v) for v in yv.std(axis=0)]
    return out
