#!/usr/bin/env python3
"""Key-flow self-tests for the two-station narrowband registration trial.

Two modes:

* default (no arguments): run the core engine in-process with the two NumPy
  workers and assert wire accounting, gradient correctness, ACK-loss parity
  and the byte-cap/validation-loss experiment direction.
* ``--base-url http://127.0.0.1:8000``: additionally exercise a running API
  (e.g. the Docker Compose stack or scripts/run_local.sh) over HTTP and
  validate the JSON contract of /api/trial, /api/compare and /api/sweep.

Exit code is non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from app.core import config as C  # noqa: E402
from app.core.data import get_station  # noqa: E402
from app.core.model import gradient_check  # noqa: E402
from app.core.peers import build_local_peers  # noqa: E402
from app.core.wire import (  # noqa: E402
    CapTooSmall,
    decode_wire,
    encode_wire,
    pack_message,
)
from app.core.worker import Worker  # noqa: E402
from app.core.engine import (  # noqa: E402
    FaultSpec,
    compare_reports,
    compare_serial_pipeline,
    run_trial,
)

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, ok: bool, detail: object = "") -> bool:
    global CHECKS
    CHECKS += 1
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}" + (f"  ::  {detail}" if detail not in ("", None) else ""))
    if not ok:
        FAILURES.append(name)
    return ok


def post_json(url: str, payload: dict, timeout: float = 60.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def post_json_status(url: str, payload: dict, timeout: float = 60.0) -> tuple[int, dict]:
    """POST and also return the HTTP status (for the expected 409 report)."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def get_json(url: str, timeout: float = 30.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


# ---------------------------------------------------------------------------
# Core checks
# ---------------------------------------------------------------------------

def test_wire() -> None:
    print("\n== wire format / byte accounting ==")
    raw = encode_wire("A", 2, [(0, 1.5), (21, -0.25), (7, 3.25)])
    side, step, pairs = decode_wire(raw)
    check("encode/decode roundtrip",
          (side, step, pairs) == ("A", 2, [(0, 1.5), (21, -0.25), (7, 3.25)]),
          f"bytes={len(raw)}")
    check("3 entries cost header(8)+3*6=26 bytes", len(raw) == 26, len(raw))

    pending = np.zeros(C.N_PARAMS, dtype=np.float32)
    pending[0] = 1.0
    pending[1] = 2.0
    pending[21] = 3.0
    m14 = pack_message(pending, 14, "A", 0)
    m20 = pack_message(pending, 20, "A", 0)
    m140 = pack_message(pending, 140, "B", 0)
    check("cap=14 -> exactly 1 coordinate (14B)", m14.wire_bytes == 14 and len(m14.pairs) == 1,
          f"bytes={m14.wire_bytes} pairs={m14.pairs}")
    check("cap=20 -> exactly 2 coordinates (20B)", m20.wire_bytes == 20 and len(m20.pairs) == 2,
          f"pairs={m20.pairs}")
    check("sparse pending packs only its 3 nonzero coords (26B at cap 140)",
          m140.wire_bytes == 26 and len(m140.pairs) == 3,
          f"bytes={m140.wire_bytes} entries={len(m140.pairs)}")
    pending_full = np.ones(C.N_PARAMS, dtype=np.float32)
    mfull = pack_message(pending_full, 140, "B", 0)
    check("cap=140 with all 22 nonzero -> all coordinates (140B)",
          mfull.wire_bytes == 140 and len(mfull.pairs) == C.N_PARAMS,
          f"bytes={mfull.wire_bytes} entries={len(mfull.pairs)}")
    # Top-k priority: index 21 has |v|=3 -> first under cap=14.
    check("top-priority is largest |value| (coord 21)", m14.pairs[0][0] == 21, m14.pairs)

    too_small = False
    try:
        pack_message(pending, 13, "A", 0)
    except CapTooSmall:
        too_small = True
    check("cap < header+entry (14) rejected", too_small)

    # Deterministic re-encoding: same pending/cap -> identical hex/id/hash.
    again = pack_message(pending, 20, "A", 0)
    check("packing is deterministic", again.wire_hex == m20.wire_hex
          and again.sha256 == m20.sha256 and again.message_id == m20.message_id)


def test_gradient() -> None:
    print("\n== NumPy local gradient vs finite differences ==")
    st = get_station("A")
    g = gradient_check(np.zeros(C.N_PARAMS), st.X[:128], st.y[:128])
    check("station A analytic gradient matches central differences (rel<1e-5)",
          g["relative_error"] < 1e-5,
          f"rel_err={g['relative_error']:.3e} max_abs={g['max_abs_diff']:.3e}")
    stb = get_station("B")
    gb = gradient_check(np.zeros(C.N_PARAMS), stb.X[:128], stb.y[:128])
    check("station B analytic gradient matches central differences (rel<1e-5)",
          gb["relative_error"] < 1e-5, f"rel_err={gb['relative_error']:.3e}")


def test_pipeline_equivalence() -> None:
    print("\n== pipeline vs original serial engine (state + wire bytes) ==")
    cases = [
        (14, 12, None),
        (38, 12, None),
        (140, 12, None),
        (26, 10, FaultSpec("A", 3, 1)),
        (38, 10, FaultSpec("B", 4, 1)),
        (26, 10, FaultSpec("A", 5, 2)),
        (68, 10, FaultSpec("B", 6, 1, delay_ms=120)),
    ]
    for cap, steps, fault in cases:
        serial = run_trial(build_local_peers(), steps=steps, lr=C.DEFAULT_LR,
                           max_bytes=cap, fault=fault, pipeline=False)
        pipelined = run_trial(build_local_peers(), steps=steps, lr=C.DEFAULT_LR,
                              max_bytes=cap, fault=fault, pipeline=True)
        eq = compare_serial_pipeline(serial, pipelined)
        tag = "clean" if fault is None else (
            f"{fault.side}@t{fault.step} d{fault.drops} +{fault.delay_ms}ms"
        )
        ok = (
            eq["state_identical"]
            and eq["max_weights_abs_diff"] == 0.0
            and eq["max_val_loss_diff"] == 0.0
            and eq["max_carryover_diff"] == 0.0
            and eq["max_step_bytes_sent_diff"] == 0
            and all(v == 0 for v in eq["totals_bytes_sent_diff"].values())
            and pipelined["final"]["val_loss"] == serial["final"]["val_loss"]
        )
        check(f"cap={cap:<3} steps={steps} fault={tag}", ok,
              f"w_diff={eq['max_weights_abs_diff']:.1e} "
              f"final={pipelined['final']['val_loss']:.6f} "
              f"bytes={pipelined['totals']['bytes_sent']}")

    # A slow confirmation on one station: the other station must pack its
    # next-step message before the slow ACK finishes.
    slow = run_trial(build_local_peers(), steps=8, lr=C.DEFAULT_LR, max_bytes=26,
                     fault=FaultSpec("A", 2, 0, delay_ms=120), pipeline=True)
    tl = slow["steps"][2]["timeline"]
    check("slow A@t2: B confirms + prepares next round before A finishes",
          tl["confirm_order"] == ["B", "A"]
          and tl["next_prepare_before_other_confirm"]["B"] is True
          and tl["event_order"] == ["confirm_end:B", "next_prepare_end:B",
                                    "confirm_end:A", "next_prepare_end:A"],
          f"order={tl['event_order']}")

    # Final confirmation failure: report side/step, staged gradient unused.
    failed = run_trial(build_local_peers(), steps=8, lr=C.DEFAULT_LR, max_bytes=38,
                       fault=FaultSpec("B", 3, C.MAX_ACK_ATTEMPTS), pipeline=True)
    disc = failed.get("discarded_next_prepares") or {}
    check("all ACKs lost on B@t3 -> failed_side/failed_step, no next update",
          failed["status"] == "confirmation_failed"
          and failed["failed_side"] == "B" and failed["failed_step"] == 3
          and failed["failure"]["next_update_applied"] is False
          and failed["final"]["weights"] == failed["failure"]["weights_after_current_step"]
          and set(disc) == {"A"} and disc["A"]["applied_to_update"] is False,
          f"status={failed['status']} side={failed.get('failed_side')} "
          f"step={failed.get('failed_step')} staged={list(disc)}")


def test_ack_accounting() -> None:
    print("\n== worker deduction happens only after ACK ==")
    w = Worker("A")
    w.create_trial("manual")
    msg = w.prepare("manual", 0, np.zeros(C.N_PARAMS).tolist(), 14)
    cov_before = w.carryover("manual")
    # Station A's station_b column is constant 0, so its two station_b
    # gradient coordinates are exactly zero -> 20 nonzero pending coords.
    check("prepare does not deduct: gradient stays fully pending",
          cov_before["pending_coords"] == C.N_PARAMS - 2,
          f"pending_coords={cov_before['pending_coords']}")
    check("message fits cap", msg.wire_bytes <= 14 and len(msg.pairs) == 1)

    resent = w.resend("manual", 0)
    check("resend is byte-identical (same id/hash)",
          resent.message_id == msg.message_id and resent.wire_hex == msg.wire_hex)

    bad_ack = False
    try:
        w.ack("manual", 0, "wrong-id")
    except ValueError:
        bad_ack = True
    check("ACK with wrong message_id rejected", bad_ack)

    packed_idx = msg.pairs[0][0]
    before_count = cov_before["pending_coords"]
    cov_after = w.ack("manual", 0, msg.message_id)
    check("ACK deducts exactly the delivered coordinate",
          cov_after["pending_coords"] == before_count - 1
          and all(c["index"] != packed_idx for c in cov_after["coordinates"]),
          f"packed_idx={packed_idx} pending {before_count}->{cov_after['pending_coords']}")
    # Idempotent ACK must not deduct twice.
    cov_again = w.ack("manual", 0, msg.message_id)
    check("duplicate ACK is idempotent",
          cov_again["pending_coords"] == cov_after["pending_coords"])


def test_fault_parity() -> None:
    print("\n== ACK-loss resend parity (state must match clean run) ==")
    cases = [
        (14, "A", 0, 1),
        (20, "B", 2, 1),
        (26, "A", 5, 2),
        (38, "B", 8, 1),
        (68, "A", 12, 1),
        (140, "B", 18, 1),
    ]
    for cap, side, step, drops in cases:
        steps = 24
        base = run_trial(build_local_peers(), steps=steps, lr=C.DEFAULT_LR, max_bytes=cap)
        fault = FaultSpec(side=side, step=step, drops=drops)
        faulted = run_trial(build_local_peers(), steps=steps, lr=C.DEFAULT_LR,
                            max_bytes=cap, fault=fault)
        parity = compare_reports(base, faulted)
        ok = (
            parity["state_identical"]
            and parity["max_weights_abs_diff"] == 0.0
            and parity["max_val_loss_diff"] == 0.0
            and parity["max_carryover_diff"] == 0.0
        )
        extra = parity["traffic_bytes_extra_fault_run"]
        # The faulty side must emit exactly `drops` extra full messages worth
        # of bytes at the fault step; the other side is untouched.
        clean_step_trace = base["steps"][step]
        expected_extra_side = drops * clean_step_trace["message_bytes"][side]
        traffic_ok = extra[side] == expected_extra_side and extra[
            "B" if side == "A" else "A"
        ] == 0
        events_ok = len(faulted["fault_events"]) == drops
        check(
            f"cap={cap:<3} fault={side}@t{step} drops={drops}",
            ok and traffic_ok and events_ok,
            f"state_identical={parity['state_identical']} "
            f"w_diff={parity['max_weights_abs_diff']:.1e} "
            f"extra_bytes={extra} expected={expected_extra_side} "
            f"events={len(faulted['fault_events'])}",
        )


def test_sweep_table() -> dict:
    print("\n== byte-cap sweep (24 steps, lr=%s) ==" % C.DEFAULT_LR)
    rows = []
    print(f"{'cap':>5} {'k_max':>5} {'final_val_loss':>16} {'bytes_A':>9} "
          f"{'bytes_B':>9} {'pending_A':>9} {'pending_B':>9}")
    for cap in C.SWEEP_CAPS:
        rep = run_trial(build_local_peers(), steps=24, lr=C.DEFAULT_LR, max_bytes=cap)
        fv = rep["final"]["val_loss"]
        ba = rep["totals"]["bytes_sent"]["A"]
        bb = rep["totals"]["bytes_sent"]["B"]
        pa = rep["final"]["carryover"]["A"]["pending_coords"]
        pb = rep["final"]["carryover"]["B"]["pending_coords"]
        k = (cap - C.HEADER_BYTES) // C.ENTRY_BYTES
        print(f"{cap:>5} {k:>5} {fv:>16.6f} {ba:>9} {bb:>9} {pa:>9} {pb:>9}")
        rows.append({"cap": cap, "final_val_loss": fv, "report": rep})
    full = rows[-1]["final_val_loss"]
    tiny = rows[0]["final_val_loss"]
    check("full-message run reaches lower val loss than 1-coordinate cap",
          full < tiny, f"full(140B)={full:.6f} vs tiny(14B)={tiny:.6f}")
    return {"rows": rows}


# ---------------------------------------------------------------------------
# Live API contract checks
# ---------------------------------------------------------------------------

def test_live_api(base_url: str) -> None:
    print(f"\n== live API contract against {base_url} ==")
    try:
        health = get_json(f"{base_url}/health")
        check("GET /health", health.get("status") == "ok", health)
        cfg = get_json(f"{base_url}/api/config")
        check("GET /api/config wire+model",
              cfg["wire"]["header_bytes"] == 8
              and cfg["model"]["n_params"] == C.N_PARAMS)

        sweep = post_json(f"{base_url}/api/sweep",
                          {"steps": 12, "lr": C.DEFAULT_LR, "caps": [14, 38, 140]})
        results = sweep["results"]
        check("POST /api/sweep returns 3 curves of length 12",
              len(results) == 3 and all(len(r["val_loss_curve"]) == 12 for r in results),
              f"conclusion={sweep['conclusion']}")

        trial = post_json(f"{base_url}/api/trial",
                          {"steps": 12, "lr": C.DEFAULT_LR, "max_bytes": 38})
        check("POST /api/trial has 12 step traces", len(trial["steps"]) == 12)
        st0 = trial["steps"][0]
        check("step record has bytes_sent/weights(22)/carryover/val_loss",
              set(["bytes_sent", "weights", "carryover", "val_loss", "messages"]).issubset(st0)
              and len(st0["weights"]) == C.N_PARAMS
              and set(st0["carryover"]) == {"A", "B"}
              and isinstance(st0["carryover"]["A"]["coordinates"], list),
              f"bytes={st0['bytes_sent']} loss={st0['val_loss']:.6f}")
        check("each side sends exactly one message per step with counted index bytes",
              all(st["messages"][s]["bytes"] == C.HEADER_BYTES
                  + C.ENTRY_BYTES * st["messages"][s]["entry_count"]
                  for st in trial["steps"] for s in ("A", "B")))

        cmp = post_json(
            f"{base_url}/api/compare",
            {"steps": 12, "lr": C.DEFAULT_LR, "max_bytes": 26,
             "fault": {"side": "A", "step": 2, "drops": 1}},
        )
        p = cmp["parity"]
        check("POST /api/compare reports identical state",
              p["state_identical"] and p["max_weights_abs_diff"] == 0.0
              and p["max_val_loss_diff"] == 0.0,
              f"fault={cmp['injected_fault']} extra={p['traffic_bytes_extra_fault_run']}")

        eq = post_json(f"{base_url}/api/equiv",
                       {"steps": 10, "lr": C.DEFAULT_LR, "max_bytes": 38,
                        "fault": {"side": "A", "step": 3, "drops": 2}})
        e = eq["equivalence"]
        check("POST /api/equiv serial vs pipeline identical incl. bytes",
              e["state_identical"] and e["max_step_bytes_sent_diff"] == 0
              and all(v == 0 for v in e["totals_bytes_sent_diff"].values()),
              f"totals_diff={e['totals_bytes_sent_diff']}")

        slow = post_json(f"{base_url}/api/trial",
                         {"steps": 6, "lr": C.DEFAULT_LR, "max_bytes": 26,
                          "fault": {"side": "A", "step": 2, "drops": 0,
                                    "delay_ms": 150}})
        tl = slow["steps"][2]["timeline"]
        check("POST /api/trial slow confirmation -> pipelined overlap reported",
              slow["status"] == "completed"
              and tl["confirm_order"] == ["B", "A"]
              and tl["next_prepare_before_other_confirm"]["B"] is True,
              f"order={tl['event_order']}")

        status, failed = post_json_status(f"{base_url}/api/trial",
                                          {"steps": 6, "lr": C.DEFAULT_LR,
                                           "max_bytes": 38,
                                           "fault": {"side": "B", "step": 2,
                                                     "drops": C.MAX_ACK_ATTEMPTS}})
        check("POST /api/trial final confirmation failure -> 409 + side/step",
              status == 409 and failed["failed_side"] == "B"
              and failed["failed_step"] == 2
              and failed["failure"]["next_update_applied"] is False,
              f"HTTP {status} side={failed.get('failed_side')} "
              f"step={failed.get('failed_step')}")

        selftest = get_json(f"{base_url}/api/selftest")
        check("GET /api/selftest all checks ok", selftest.get("ok") is True,
              f"checks={[(c['name'], c['ok']) for c in selftest['checks']]}")
    except (urllib.error.URLError, OSError) as exc:
        check(f"live API reachable at {base_url}", False, repr(exc))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=None,
                        help="also validate a running API at this base URL")
    args = parser.parse_args()

    print(f"Python {sys.version.split()[0]} | numpy {np.__version__} | root={ROOT}")
    test_wire()
    test_gradient()
    test_ack_accounting()
    test_pipeline_equivalence()
    test_fault_parity()
    test_sweep_table()
    if args.base_url:
        test_live_api(args.base_url.rstrip("/"))

    print("\n" + "=" * 72)
    if FAILURES:
        print(f"SELFTEST FAILED: {len(FAILURES)} check(s): {FAILURES}")
        return 1
    print(f"SELFTEST OK: {CHECKS} check(s) passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
