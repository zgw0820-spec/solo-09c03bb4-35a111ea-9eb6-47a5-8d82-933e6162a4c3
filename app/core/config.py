"""Shared constants for the two-station registration-offset training trial.

Scenario
--------
Two printing stations (工位 A / 工位 B) each own built-in NumPy samples of
process variables and registration (套印偏差) targets ``(dx, dy)`` in µm.
A shared linear model is trained synchronously over a narrowband link:

* each side computes one local gradient per round (step);
* a gradient message is a sparse list of ``(coordinate_index, value)`` pairs;
* every coordinate index costs ``INDEX_BYTES`` wire bytes and every value
  costs ``VALUE_BYTES``, plus a fixed header; the caller's ``max_bytes``
  cap therefore limits how many coordinates fit per message;
* coordinates that do not fit remain in the worker's pending queue and are
  stacked onto the next round's gradient.

All numbers that define the wire format live here so the API, the workers and
the self-tests agree on one definition.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Model / data layout
# ---------------------------------------------------------------------------

#: Process variables. Column 0 is the bias term; the last column is the
#: station indicator (0 for station A, 1 for station B) so the joint model
#: can learn a station-specific registration offset.
FEATURE_NAMES = [
    "bias",
    "speed",          # 印刷速度 (normalised)
    "viscosity",      # 油墨黏度
    "temp",           # 烘房温度
    "humidity",       # 相对湿度
    "pressure",       # 压印滚筒压力
    "moisture",       # 纸张含水量
    "tension",        # 版材张力
    "hardness",       # 橡皮布硬度
    "ambient",        # 环境温度波动
    "station_b",      # 工位B指示
]

TARGET_NAMES = ["dx_um", "dy_um"]
N_FEATURES = len(FEATURE_NAMES)          # 11
N_TARGETS = len(TARGET_NAMES)            # 2
N_PARAMS = N_FEATURES * N_TARGETS        # 22 flat coordinates

#: Flat coordinate ``idx = feature_index * N_TARGETS + target_index``
#: (C-order reshape of the ``(N_FEATURES, N_TARGETS)`` weight matrix).
COORD_LAYOUT = "idx = feature * 2 + target (dx=0, dy=1)"

# ---------------------------------------------------------------------------
# Wire format (little-endian binary envelope; see app/core/wire.py)
# ---------------------------------------------------------------------------

WIRE_VERSION = 1
SIDE_CODES = {"A": 0, "B": 1}
SIDE_NAMES = {0: "A", 1: "B"}

HEADER_STRUCT = "<BBHHBB"   # version, side, step(u16), entry_count(u16), flags, reserved
HEADER_BYTES = 8
INDEX_DTYPE = "<u2"         # uint16 coordinate index  -> 2 bytes
VALUE_DTYPE = "<f4"         # float32 gradient value   -> 4 bytes
INDEX_BYTES = 2
VALUE_BYTES = 4
ENTRY_BYTES = INDEX_BYTES + VALUE_BYTES   # 6 bytes per (index, value) pair

#: A message must at least carry the header plus one coordinate pair.
MIN_MAX_BYTES = HEADER_BYTES + ENTRY_BYTES   # 14

# ---------------------------------------------------------------------------
# Trial defaults
# ---------------------------------------------------------------------------

DEFAULT_STEPS = 24
MIN_STEPS = 1
MAX_STEPS = 120

DEFAULT_LR = 0.12
MIN_LR = 1e-4
MAX_LR = 2.0

DEFAULT_MAX_BYTES = 68
MIN_MAX_BYTES_API = MIN_MAX_BYTES
MAX_MAX_BYTES_API = 4096

#: Byte caps used by the one-call byte-sweep experiment.  ``140`` holds all
#: 22 coordinates (8 + 22*6 = 140 bytes) -> the uncompressed baseline.
SWEEP_CAPS = [14, 20, 26, 38, 68, 140]

#: Built-in sample counts and fixed seeds (reproducible without any input).
N_TRAIN_PER_STATION = 256
N_VALIDATION = 512
SEED_STATION_A = 101
SEED_STATION_B = 202
SEED_VALIDATION = 777

#: Maximum ACK attempts for one round/side when fault injection drops ACKs.
#: Reaching this limit means the confirmation has finally failed.
MAX_ACK_ATTEMPTS = 6

#: Maximum simulated confirmation latency (fault.delay_ms) for one side/step.
MAX_CONFIRM_DELAY_MS = 5000
