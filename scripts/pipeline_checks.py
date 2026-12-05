#!/usr/bin/env python3
"""Checks for the pipelined confirmation / early next-step packing mode.

Run directly (no server needed):  ``python scripts/pipeline_checks.py``
or together with the live API contract via ``--base-url``.

What is asserted
----------------
1. **Exact equivalence to the original serial engine.**  For several caps and
   ACK-loss settings (including a slow confirmation) the pipelined run must
   match the serial run bit-for-bit in every step's weights, both sides'
   pending remainders, the validation loss and the actual bytes handed to
   the link.  The clean-run numbers must also equal the original README/serial
   table (this is the "same parameters, same bytes" requirement).
2. **Early packing actually happens.**  With a slow confirmation on one side,
   the other side's next-step message is prepared before that slow
   confirmation finishes (``next_prepare_before_other_confirm[fast] == True``),
   and both sides' confirmations / next prepares are reported with their
   ordering per step.
3. **Final confirmation failure.**  When every ACK attempt is lost the report
   carries ``status``/``failed_side``/``failed_step``, the early-prepared
   gradient is marked ``applied_to_update=false``, and the final weights
   equal the post-update weights of the failing step (the staged message
   never drove an update): ``next_update_applied == False``.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core import config as C  # noqa: E402
from app.core.engine import (  # noqa: E402
    FaultSpec,
    compare_reports,
    compare_serial_pipeline,
    run_trial,
)
from app.core.peers import build_local_peers  # noqa: E402

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, ok: bool, detail: object = "") -> bool:
    global CHECKS
    CHECKS += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}"
          + (f"  ::  {detail}" if detail not in ("", None) else ""))
    if not ok:
        FAILURES.append(name)
    return ok


def test_serial_equivalence() -> None:
    print("\n== pipeline == original serial run (weights / remainder / loss / bytes) ==")
    cases = [
        # cap, steps, fault
        (14, 24, None),
        (20, 24, None),
        (26, 24, None),
        (38, 24, None),
        (68, 24, None),
        (140, 24, None),
        (26, 16, FaultSpec("A", 3, 1)),
        (38, 16, FaultSpec("B", 4, 1)),
        (26, 16, FaultSpec("A", 5, 2)),
        (68, 16, FaultSpec("B", 7, 1, delay_ms=150)),
        (14, 16, FaultSpec("A", 0, 1)),
        (140, 16, FaultSpec("B", 12, 1)),
    ]
    all_ok = True
    for cap, steps, fault in cases:
        serial = run_trial(build_local_peers(), steps=steps, lr=C.DEFAULT_LR,
                           max_bytes=cap, fault=fault, pipeline=False)
        pipelined = run_trial(build_local_peers(), steps=steps, lr=C.DEFAULT_LR,
                              max_bytes=cap, fault=fault, pipeline=True)
        equiv = compare_serial_pipeline(serial, pipelined)
        tag = "clean" if fault is None else f"{fault.side}@t{fault.step} d{fault.drops}"
        if fault is not None and fault.delay_ms:
            tag += f" +{fault.delay_ms}ms"
        ok = (
            equiv["state_identical"]
            and equiv["max_weights_abs_diff"] == 0.0
            and equiv["max_val_loss_diff"] == 0.0
            and equiv["max_carryover_diff"] == 0.0
            and equiv["max_step_bytes_sent_diff"] == 0
            and all(v == 0 for v in equiv["totals_bytes_sent_diff"].values())
            and pipelined["status"] == serial["status"]
            and pipelined["final"]["val_loss"] == serial["final"]["val_loss"]
        )
        all_ok = all_ok and ok
        check(
            f"cap={cap:<3} steps={steps} fault={tag}",
            ok,
            f"w_diff={equiv['max_weights_abs_diff']:.1e} "
            f"loss={pipelined['final']['val_loss']:.6f} "
            f"bytes={pipelined['totals']['bytes_sent']} "
            f"byte_diff={equiv['totals_bytes_sent_diff']}",
        )
    check("all pipeline/serial equivalence cases", all_ok)

    # README headline table must be reproduced exactly (default pipeline).
    expected = {14: 0.571294, 20: 0.080783, 26: 0.056056,
                38: 0.053200, 68: 0.052734, 140: 0.053101}
    rows_ok = True
    for cap, want in expected.items():
        rep = run_trial(build_local_peers(), steps=24, lr=C.DEFAULT_LR, max_bytes=cap)
        got = rep["final"]["val_loss"]
        ok = abs(got - want) < 5e-7 and rep["status"] == "completed"
        rows_ok = rows_ok and ok
        check(f"README sweep row cap={cap} final val_loss",
              ok, f"got={got:.6f} want={want:.6f}")
    check("README sweep table reproduced exactly", rows_ok)


def test_early_packing() -> None:
    print("\n== one slow confirmation: other station prepares its next round early ==")
    fault = FaultSpec("A", 2, 0, delay_ms=120)
    rep = run_trial(build_local_peers(), steps=8, lr=C.DEFAULT_LR,
                    max_bytes=26, fault=fault, pipeline=True)
    slow_step = rep["steps"][2]
    fast_before = slow_step["timeline"]["next_prepare_before_other_confirm"]
    check("slow confirmation is reported on B's fast path (A delayed)",
          slow_step["timeline"]["confirm_order"] == ["B", "A"],
          slow_step["timeline"]["confirm_order"])
    check("B prepared its next-round message before A finished confirming",
          fast_before["B"] is True and fast_before["A"] is False,
          fast_before)
    check("event order shows B: confirm->prepare, then A: confirm->prepare",
          slow_step["timeline"]["event_order"] == [
              "confirm_end:B", "next_prepare_end:B",
              "confirm_end:A", "next_prepare_end:A",
          ],
          slow_step["timeline"]["event_order"])
    check("every step reports both confirmations and both next prepares",
          all(
              any(e["event"] == "confirm_end" for e in st["timeline"]["events"])
              for st in rep["steps"]
          ) and all(
              (st["timeline"]["next_prepare_end_ms"]["A"] is None) == (st["step"] == 7)
              for st in rep["steps"]
          ),
          f"last step events={rep['steps'][-1]['timeline']['event_order']}")

    # The latency only affects timing, never the training result.
    clean = run_trial(build_local_peers(), steps=8, lr=C.DEFAULT_LR,
                      max_bytes=26, pipeline=True)
    slow = run_trial(build_local_peers(), steps=8, lr=C.DEFAULT_LR,
                     max_bytes=26, fault=fault, pipeline=True)
    parity = compare_reports(clean, slow)
    check("delay-only fault leaves state identical and adds no bytes",
          parity["state_identical"]
          and parity["traffic_bytes_extra_fault_run"] == {"A": 0, "B": 0},
          f"extra={parity['traffic_bytes_extra_fault_run']}")


def test_final_failure() -> None:
    print("\n== final confirmation failure: station and step, staged gradient unused ==")
    for pipeline in (False, True):
        fault = FaultSpec("B", 3, C.MAX_ACK_ATTEMPTS)
        rep = run_trial(build_local_peers(), steps=8, lr=C.DEFAULT_LR,
                        max_bytes=38, fault=fault, pipeline=pipeline)
        mode = "pipeline" if pipeline else "serial"
        ok = (
            rep["status"] == "confirmation_failed"
            and rep["failed_side"] == "B"
            and rep["failed_step"] == 3
            and rep["failure"]["next_update_applied"] is False
            and len(rep["steps"]) == 3
            and rep["final"]["weights"] == rep["failure"]["weights_after_current_step"]
        )
        check(f"drops={C.MAX_ACK_ATTEMPTS} on B@t3 ({mode}) -> 409-shaped report",
              ok,
              f"status={rep['status']} side={rep.get('failed_side')} "
              f"step={rep.get('failed_step')} steps_kept={len(rep['steps'])}")

    # Pipeline keeps the early message of the other side, but discards it.
    p = run_trial(build_local_peers(), steps=8, lr=C.DEFAULT_LR, max_bytes=38,
                  fault=FaultSpec("B", 3, C.MAX_ACK_ATTEMPTS), pipeline=True)
    s = run_trial(build_local_peers(), steps=8, lr=C.DEFAULT_LR, max_bytes=38,
                  fault=FaultSpec("B", 3, C.MAX_ACK_ATTEMPTS), pipeline=False)
    disc = p.get("discarded_next_prepares") or {}
    check("staged next-step message from the other station is present and unused",
          set(disc) == {"A"} and disc["A"]["step"] == 4
          and disc["A"]["applied_to_update"] is False,
          disc)
    check("failure report weights / bytes match the serial engine",
          p["final"]["weights"] == s["final"]["weights"]
          and p["totals"]["bytes_sent"] == s["totals"]["bytes_sent"],
          f"weights_equal={p['final']['weights'] == s['final']['weights']} "
          f"bytes={p['totals']['bytes_sent']}")


def _post(url: str, payload: dict, timeout: float = 120.0) -> tuple[int, dict]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def test_live_api(base_url: str) -> None:
    print("\n== live API: pipeline / equivalence / failure ==")
    status, rep = _post(f"{base_url}/api/trial", {
        "steps": 6, "max_bytes": 26,
        "fault": {"side": "A", "step": 2, "drops": 0, "delay_ms": 150},
    })
    ok = status == 200 and rep["status"] == "completed" and rep["execution"]["pipeline"] is True
    slow = rep["steps"][2] if ok else {"timeline": {}}
    check("POST /api/trial slow confirmation returns completed pipeline report",
          ok and slow["timeline"]["next_prepare_before_other_confirm"]["B"] is True,
          f"HTTP {status} order={slow['timeline'].get('event_order')}")

    status, eq = _post(f"{base_url}/api/equiv", {
        "steps": 8, "max_bytes": 38,
        "fault": {"side": "B", "step": 3, "drops": 2},
    })
    e = eq.get("equivalence", {})
    check("POST /api/equiv serial vs pipeline bit-identical incl. bytes",
          status == 200 and e.get("state_identical") is True
          and e.get("max_step_bytes_sent_diff") == 0,
          f"HTTP {status} {json.dumps(e.get('totals_bytes_sent_diff'))}")

    status, fail = _post(f"{base_url}/api/trial", {
        "steps": 6, "max_bytes": 38,
        "fault": {"side": "B", "step": 2, "drops": C.MAX_ACK_ATTEMPTS},
    })
    check("POST /api/trial final failure -> HTTP 409 with failed side/step",
          status == 409 and fail.get("failed_side") == "B"
          and fail.get("failed_step") == 2,
          f"HTTP {status} side={fail.get('failed_side')} step={fail.get('failed_step')}")

    status, err = _post(f"{base_url}/api/trial", {
        "steps": 4, "max_bytes": 26,
        "fault": {"side": "A", "step": 9, "drops": 1},
    })
    check("fault step outside [0, steps-1] rejected with 400",
          status == 400, f"HTTP {status} {err}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=None)
    args = parser.parse_args()
    test_serial_equivalence()
    test_early_packing()
    test_final_failure()
    if args.base_url:
        test_live_api(args.base_url.rstrip("/"))
    print("\n" + "=" * 72)
    if FAILURES:
        print(f"PIPELINE CHECKS FAILED: {len(FAILURES)}: {FAILURES}")
        return 1
    print(f"PIPELINE CHECKS OK: {CHECKS} passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
