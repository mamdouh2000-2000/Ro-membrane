"""Collect real labeled sensor rows from Raspberry Pi 3 hardware into data/aquapure_real_dataset.csv."""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime

import config as cfg
from generate_dataset import HEADERS
from hardware_controller import AquaPureHardware


def main() -> None:
    ap = argparse.ArgumentParser(description="Record real water sensor telemetry for AI holdout/training")
    ap.add_argument("--state-id", type=int, required=True, choices=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--seconds", type=int, default=30)
    ap.add_argument("--est-ph", type=float, default=7.0, help="Measured or reference pH for this sample")
    ap.add_argument("--bio-risk", type=float, default=10.0, help="Reference bio-risk score (0..100)")
    args = ap.parse_args()

    sdef = cfg.STATE_DEFS[args.state_id]
    hw = AquaPureHardware()
    exists = cfg.REAL_CSV_PATH.exists()

    print(f"[COLLECT] Recording state {args.state_id} ({sdef['state_name']}) for {args.seconds}s...")
    count = 0
    try:
        with cfg.REAL_CSV_PATH.open("a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if not exists:
                w.writerow(HEADERS)
            end_t = time.time() + args.seconds
            while time.time() < end_t:
                r = hw.read_all_sensors()
                temp = r["temp_c"] if r["temp_c"] is not None else 24.0
                v0 = r["tds_before_v"] if r["tds_before_v"] is not None else 0.0
                v1 = r["tds_after_v"] if r["tds_after_v"] is not None else 0.0
                tb = r["tds_before_ppm"] if r["tds_before_ppm"] is not None else 0.0
                ta = r["tds_after_ppm"] if r["tds_after_ppm"] is not None else 0.0
                delta = round(tb - ta, 2)
                rej = round(max(0.0, min(99.9, (delta / max(tb, 1.0)) * 100.0)), 2)
                flt = 1 if r["float_closed"] else 0
                w.writerow([
                    datetime.now().isoformat(timespec="milliseconds"),
                    "real_pi3",
                    sdef["state_id"],
                    sdef["state_name"],
                    sdef["binary_label"],
                    sdef["alert_level"],
                    temp, v0, tb, v1, ta, rej, delta,
                    r["flow_hz"], r["flow_lpm"], flt,
                    args.est_ph, args.bio_risk,
                ])
                count += 1
                print(f"  [{count:03d}] T={temp:.1f}C | TDS_In={tb:.1f} | TDS_Out={ta:.1f} | Flow={r['flow_lpm']:.2f} L/m | Float={flt}")
                time.sleep(1.0)
    finally:
        hw.cleanup_gpio()
    print(f"[DONE] Saved {count} real hardware samples to {cfg.REAL_CSV_PATH}")


if __name__ == "__main__":
    main()
