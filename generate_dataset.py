"""Generate 300,000-row physically grounded 6-State Water Purification Dataset.

Matches Raspberry Pi 3 hardware sensors:
  - DS18B20 Temperature (C)
  - ADS1115 AIN0: TDS Before Voltage (V) & ppm
  - ADS1115 AIN1: TDS After Voltage (V) & ppm
  - Derived TDS Rejection (%) & TDS Delta (ppm)
  - Flow Sensor (Hz & L/min)
  - Float Switch (0=Open, 1=Closed/Full)
  - Derived Physics Features: est_ph (estimated chemical pH signature), bio_risk_index (0..100)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import datetime, timedelta

import numpy as np

import config as cfg
from hardware_controller import tds_ppm_to_voltage

HEADERS = [
    "timestamp", "data_source", "state_id", "state_name", "label", "alert_level",
    "temp_c", "tds_before_v", "tds_before_ppm", "tds_after_v", "tds_after_ppm",
    "tds_rejection_pct", "tds_delta_ppm", "flow_hz", "flow_lpm",
    "float_closed", "est_ph", "bio_risk_index",
]

# Physically grounded operating envelopes for each of the 6 water purification states:
# Tuple: (id, name, bin_lbl, alert_lvl,
#         temp_c, tds_before_ppm, tds_after_ppm, flow_lpm, float_closed_prob, est_ph, bio_risk)
STATE_SPECS = [
    (
        0, "PURE_OPTIMAL", 0, 0,
        (17.5, 25.5), (160.0, 420.0), (8.0, 48.0), (1.6, 3.6), 0.04, (6.75, 7.45), (2.0, 16.0),
    ),
    (
        1, "ACIDIC_WATER", 1, 1,
        (19.0, 27.5), (260.0, 620.0), (55.0, 145.0), (1.2, 3.1), 0.06, (3.40, 5.65), (12.0, 34.0),
    ),
    (
        2, "ALKALINE_BASE_WATER", 1, 1,
        (20.0, 29.0), (380.0, 820.0), (75.0, 195.0), (1.1, 2.9), 0.07, (8.55, 10.95), (10.0, 32.0),
    ),
    (
        3, "MICROBIAL_BIO_RISK", 1, 2,
        (29.5, 41.5), (240.0, 680.0), (95.0, 260.0), (0.18, 0.95), 0.12, (6.15, 7.95), (66.0, 98.5),
    ),
    (
        4, "HIGH_TDS_SALINITY", 1, 2,
        (21.0, 32.0), (880.0, 1950.0), (240.0, 640.0), (0.95, 2.50), 0.08, (6.60, 8.20), (18.0, 48.0),
    ),
    (
        5, "FLOW_OR_TANK_FAULT", 1, 2,
        (18.0, 35.0), (120.0, 750.0), (15.0, 220.0), (0.0, 0.14), 0.88, (6.50, 7.80), (8.0, 45.0),
    ),
]


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _draw(rng: random.Random, lo: float, hi: float, abs_lo: float, abs_hi: float) -> float:
    if rng.random() < 0.88:
        v = rng.uniform(lo, hi)
    else:
        v = rng.gauss(0.5 * (lo + hi), max(0.01, 0.30 * (hi - lo)))
    return _clamp(v, abs_lo, abs_hi)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate 300,000-row AquaPure RO Water AI Dataset")
    ap.add_argument("--per-class", type=int, default=50000, help="Rows per state (default 50000 x 6 = 300,000)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)

    # Save states metadata
    cfg.META_PATH.write_text(json.dumps(cfg.STATE_DEFS, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save baseline calibration
    cal = {
        "temp_nominal_c": 23.0,
        "tds_before_nominal_ppm": 280.0,
        "tds_after_nominal_ppm": 24.0,
        "flow_pulses_per_liter": cfg.FLOW_PULSES_PER_LITER,
        "ads_address": hex(cfg.ADS_ADDRESS),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    cfg.CAL_PATH.write_text(json.dumps(cal, indent=2), encoding="utf-8")

    t0 = datetime(2026, 12, 1, 8, 0, 0)
    tick = 0
    counts: dict[str, int] = {}

    # Pre-build fast voltage lookup table (0..2200 ppm) so 300,000 rows generate in ~4 seconds on Pi 3!
    ppm_grid = np.linspace(0.0, 2200.0, 2201)
    v_grid = np.array([tds_ppm_to_voltage(float(p), 25.0) for p in ppm_grid], dtype=np.float32)

    def fast_v(ppm_val: float, temp_val: float) -> float:
        idx = int(_clamp(ppm_val, 0.0, 2200.0))
        base_v = float(v_grid[idx])
        comp = 1.0 + 0.02 * (temp_val - 25.0)
        return round(_clamp(base_v * comp, 0.0, 3.25), 4)

    with cfg.DATASET_CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADERS)

        # 1) Merge any real hardware collected rows if present
        if cfg.REAL_CSV_PATH.exists():
            n_real = 0
            with cfg.REAL_CSV_PATH.open("r", encoding="utf-8-sig", newline="") as rf:
                rd = csv.DictReader(rf)
                for r in rd:
                    try:
                        w.writerow([r.get(h, "") for h in HEADERS])
                        n_real += 1
                    except Exception:
                        continue
            if n_real:
                counts["REAL_HARDWARE"] = n_real

        # 2) Generate 6-state synthetic benchmark dataset
        for spec in STATE_SPECS:
            sid, sname, lbl, alvl, t_r, tb_r, ta_r, fl_r, flt_p, ph_r, bio_r = spec
            n = args.per_class
            # Vectorized fast sampling for Raspberry Pi 3 speed!
            u_mask = np_rng.random(n) < 0.88
            def sample_vec(lo, hi, abs_lo, abs_hi):
                uni = np_rng.uniform(lo, hi, n)
                gau = np_rng.normal(0.5 * (lo + hi), max(0.01, 0.28 * (hi - lo)), n)
                arr = np.where(u_mask, uni, gau)
                return np.clip(arr, abs_lo, abs_hi)

            temps = np.round(sample_vec(t_r[0], t_r[1], 5.0, 55.0), 2)
            tb_ppms = np.round(sample_vec(tb_r[0], tb_r[1], 40.0, 2200.0), 1)
            ta_ppms = np.round(sample_vec(ta_r[0], ta_r[1], 2.0, 1200.0), 1)
            # Physical constraint: TDS after <= TDS before
            ta_ppms = np.minimum(ta_ppms, np.round(tb_ppms * 0.96, 1))
            deltas = np.round(tb_ppms - ta_ppms, 1)
            rejs = np.round(np.clip((deltas / np.maximum(tb_ppms, 1.0)) * 100.0, 0.0, 99.9), 2)
            lpms = np.round(sample_vec(fl_r[0], fl_r[1], 0.0, 6.0), 3)
            hzs = np.round(lpms * (cfg.FLOW_PULSES_PER_LITER / 60.0), 2)
            flts = (np_rng.random(n) < flt_p).astype(np.int8)
            phs = np.round(sample_vec(ph_r[0], ph_r[1], 2.0, 13.0), 2)
            bios = np.round(sample_vec(bio_r[0], bio_r[1], 0.0, 100.0), 1)

            tb_idx = np.clip(tb_ppms.astype(np.int32), 0, 2200)
            ta_idx = np.clip(ta_ppms.astype(np.int32), 0, 2200)
            comp = 1.0 + 0.02 * (temps - 25.0)
            tb_vs = np.round(np.clip(v_grid[tb_idx] * comp, 0.0, 3.25), 4)
            ta_vs = np.round(np.clip(v_grid[ta_idx] * comp, 0.0, 3.25), 4)

            for i in range(n):
                ts = (t0 + timedelta(milliseconds=tick * 500)).isoformat(timespec="milliseconds")
                tick += 1
                w.writerow([
                    ts, "synthetic", sid, sname, lbl, alvl,
                    float(temps[i]), float(tb_vs[i]), float(tb_ppms[i]),
                    float(ta_vs[i]), float(ta_ppms[i]), float(rejs[i]),
                    float(deltas[i]), float(hzs[i]), float(lpms[i]),
                    int(flts[i]), float(phs[i]), float(bios[i]),
                ])
            counts[sname] = n

    size_mb = cfg.DATASET_CSV_PATH.stat().st_size / (1024 * 1024)
    print(f"[OK] Saved dataset : {cfg.DATASET_CSV_PATH} ({size_mb:.1f} MB)")
    print(f"[OK] Saved metadata: {cfg.META_PATH}")
    print(f"[OK] Saved calib   : {cfg.CAL_PATH}")
    print(f"Total rows: {sum(counts.values()):,} | Breakdown: {counts}")


if __name__ == "__main__":
    main()
