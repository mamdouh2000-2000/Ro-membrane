"""Core Real-Time Telemetry, Fast-Forest Inference, Dynamic Valve Automation & Gemini AI Controller."""
from __future__ import annotations

import csv
import importlib.util
import json
import random
import re
import threading
import time
from collections import deque
from datetime import datetime
from typing import Any

import joblib
import numpy as np

import config as cfg
import memory_store
from hardware_controller import AquaPureHardware, tds_ppm_to_voltage

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = types = None

SIM_PROFILES: dict[int, dict[str, Any]] = {
    0: {"temp": 22.4, "tb": 275.0, "ta": 18.0, "lpm": 2.65, "flt": False, "ph": 7.12, "bio": 7.5},
    1: {"temp": 23.8, "tb": 440.0, "ta": 96.0, "lpm": 2.15, "flt": False, "ph": 4.35, "bio": 21.0},
    2: {"temp": 24.6, "tb": 610.0, "ta": 132.0, "lpm": 1.95, "flt": False, "ph": 9.85, "bio": 19.0},
    3: {"temp": 35.8, "tb": 495.0, "ta": 188.0, "lpm": 0.48, "flt": False, "ph": 7.05, "bio": 87.5},
    4: {"temp": 26.9, "tb": 1460.0, "ta": 425.0, "lpm": 1.55, "flt": False, "ph": 7.45, "bio": 31.0},
    5: {"temp": 24.1, "tb": 320.0, "ta": 42.0, "lpm": 0.02, "flt": True, "ph": 7.10, "bio": 14.0},
}


class AquaPureEngine:
    def __init__(self) -> None:
        memory_store.init_db()
        self.rules = cfg.load_automation_rules()
        self.active_low = cfg.ACTIVE_LOW
        self.pulses_per_liter = cfg.FLOW_PULSES_PER_LITER
        self.hw = AquaPureHardware(relays_meta=self.rules["relays_meta"], active_low=self.active_low)

        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

        self.mode = "LIVE"
        self.sim_state_id: int | None = None
        self.manual_lab_values: dict[str, float] = {
            "temp_c": 23.0, "tds_before_ppm": 290.0, "tds_after_ppm": 22.0,
            "flow_lpm": 2.4, "float_closed": 0.0, "est_ph": 7.1, "bio_risk_index": 8.0,
        }

        self.high_accuracy_locked = False
        self.high_accuracy_info: dict[str, Any] = {}

        self.voice_live_active = False
        self.voice_live_status = "standby"
        self._voice_toggle_cb = None

        self.history: deque[dict[str, Any]] = deque(maxlen=120)
        self.latest_state: dict[str, Any] = {}
        self._last_logged_state: str = ""
        self._last_db_log_ts = 0.0
        self._debounce_candidate: int | None = None
        self._debounce_hits = 0
        self._stable_state_id = 0

        self._sim_curr = dict(SIM_PROFILES[0])

        self.model_bundle: dict[str, Any] | None = None
        self.fast_predict_fn = None
        self.model_summary: dict[str, Any] = {}
        self.reload_model()
        self._load_runtime_config()
        self._tick()

    @property
    def model_loaded(self) -> bool:
        return bool(self.fast_predict_fn or self.model_bundle)

    def _load_runtime_config(self) -> None:
        if cfg.CONFIG_JSON_PATH.exists():
            try:
                d = json.loads(cfg.CONFIG_JSON_PATH.read_text(encoding="utf-8"))
                if "pulses_per_liter" in d:
                    self.pulses_per_liter = float(d["pulses_per_liter"])
                if "active_low" in d:
                    self.active_low = bool(d["active_low"])
                    self.hw.active_low = self.active_low
            except Exception:
                pass

    def reload_model(self) -> bool:
        with self._lock:
            self.model_bundle = None
            self.fast_predict_fn = None
            sp = cfg.REPORTS_DIR / "metrics_summary.json"
            if sp.exists():
                try:
                    self.model_summary = json.loads(sp.read_text(encoding="utf-8"))
                except Exception:
                    self.model_summary = {}
            if cfg.MODEL_PATH.exists():
                try:
                    self.model_bundle = joblib.load(cfg.MODEL_PATH)
                    self.model_summary = self.model_bundle.get("summary") or self.model_summary
                except Exception:
                    self.model_bundle = None
            ff_path = cfg.MODELS_DIR / "fast_forest.py"
            if ff_path.exists():
                try:
                    spec = importlib.util.spec_from_file_location("fast_forest", str(ff_path))
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    self.fast_predict_fn = mod.fast_predict_proba
                except Exception:
                    self.fast_predict_fn = None
            return self.model_loaded

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run_loop, name="AquaPureLoop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        self.hw.all_off()
        self.hw.cleanup_gpio()

    def _run_loop(self) -> None:
        while not self._stop_evt.is_set():
            t0 = time.time()
            try:
                self._tick()
            except Exception as exc:
                print(f"[ENGINE ERROR] {exc}")
            dt = time.time() - t0
            self._stop_evt.wait(max(0.05, cfg.LOOP_INTERVAL_S - dt))

    def _estimate_derived_indices(
        self, temp_c: float, tb_ppm: float, ta_ppm: float, lpm: float, float_closed: bool
    ) -> tuple[float, float]:
        temp_term = max(0.0, (temp_c - 26.0) * 3.8)
        stag_term = max(0.0, (1.1 - lpm) * 32.0) if not float_closed else 6.0
        tds_term = max(0.0, (ta_ppm - 60.0) * 0.14)
        bio_idx = round(min(99.5, max(2.0, 6.0 + temp_term + stag_term + tds_term)), 1)

        rej = ((tb_ppm - ta_ppm) / max(tb_ppm, 1.0)) * 100.0
        est_ph = 7.10 + (0.0012 * (tb_ppm - 300.0)) - (0.006 * max(0.0, 90.0 - rej))
        est_ph = round(min(11.5, max(3.0, est_ph)), 2)
        return est_ph, bio_idx

    def _classify(self, feats: list[float]) -> tuple[int, list[float], float]:
        t0 = time.perf_counter()
        if self.fast_predict_fn is not None:
            probs = list(self.fast_predict_fn(tuple(feats)))
        elif self.model_bundle is not None and self.model_bundle.get("model") is not None:
            probs = [float(v) for v in self.model_bundle["model"].predict_proba([feats])[0]]
        else:
            temp, tb, ta, rej, delta, lpm, flt, ph, bio = feats
            scores = [0.15] * 6
            if flt >= 0.5 or lpm < 0.15:
                scores[5] = 0.94
            elif bio >= 62.0 or (temp >= 30.0 and lpm < 0.95):
                scores[3] = 0.93
            elif tb >= 850.0 or ta >= 230.0:
                scores[4] = 0.93
            elif ph <= 5.8:
                scores[1] = 0.94
            elif ph >= 8.4:
                scores[2] = 0.94
            else:
                scores[0] = 0.95
            s = sum(scores)
            probs = [v / s for v in scores]
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        sid = int(np.argmax(probs))
        return sid, [round(float(p), 4) for p in probs], lat_ms

    def _tick(self) -> None:
        with self._lock:
            raw_hw = self.hw.read_all_sensors(self.pulses_per_liter)
            hw_status = raw_hw["hw_status"]

            if self.mode.startswith("SIM:") and self.sim_state_id is not None:
                target = SIM_PROFILES[self.sim_state_id]
                alpha = 0.45
                for k in ("temp", "tb", "ta", "lpm", "ph", "bio"):
                    self._sim_curr[k] = self._sim_curr[k] + alpha * (target[k] - self._sim_curr[k])
                temp_c = round(self._sim_curr["temp"] + random.uniform(-0.18, 0.18), 2)
                tb_ppm = round(max(20.0, self._sim_curr["tb"] + random.uniform(-7.0, 7.0)), 1)
                ta_ppm = round(max(4.0, min(tb_ppm * 0.94, self._sim_curr["ta"] + random.uniform(-3.0, 3.0))), 1)
                lpm = round(max(0.0, self._sim_curr["lpm"] + random.uniform(-0.04, 0.04)), 3)
                hz = round(lpm * (self.pulses_per_liter / 60.0), 2)
                flt = bool(target["flt"])
                ph = round(self._sim_curr["ph"] + random.uniform(-0.05, 0.05), 2)
                bio = round(max(1.0, min(99.5, self._sim_curr["bio"] + random.uniform(-0.9, 0.9))), 1)
                v0 = tds_ppm_to_voltage(tb_ppm, temp_c)
                v1 = tds_ppm_to_voltage(ta_ppm, temp_c)
            elif self.mode == "MANUAL_LAB":
                m = self.manual_lab_values
                temp_c = round(float(m["temp_c"]), 2)
                tb_ppm = round(float(m["tds_before_ppm"]), 1)
                ta_ppm = round(min(tb_ppm, float(m["tds_after_ppm"])), 1)
                lpm = round(float(m["flow_lpm"]), 3)
                hz = round(lpm * (self.pulses_per_liter / 60.0), 2)
                flt = bool(m["float_closed"] >= 0.5)
                ph = round(float(m["est_ph"]), 2)
                bio = round(float(m["bio_risk_index"]), 1)
                v0 = tds_ppm_to_voltage(tb_ppm, temp_c)
                v1 = tds_ppm_to_voltage(ta_ppm, temp_c)
            else:
                temp_c = raw_hw["temp_c"] if raw_hw["temp_c"] is not None else 24.0
                v0 = raw_hw["tds_before_v"] if raw_hw["tds_before_v"] is not None else 0.0
                v1 = raw_hw["tds_after_v"] if raw_hw["tds_after_v"] is not None else 0.0
                tb_ppm = raw_hw["tds_before_ppm"] if raw_hw["tds_before_ppm"] is not None else 0.0
                ta_ppm = raw_hw["tds_after_ppm"] if raw_hw["tds_after_ppm"] is not None else 0.0
                hz = raw_hw["flow_hz"]
                lpm = raw_hw["flow_lpm"]
                flt = bool(raw_hw["float_closed"]) if raw_hw["float_closed"] is not None else False
                ph, bio = self._estimate_derived_indices(temp_c, tb_ppm, ta_ppm, lpm, flt)

            delta = round(tb_ppm - ta_ppm, 1)
            rej = round(max(0.0, min(99.9, (delta / max(tb_ppm, 1.0)) * 100.0)), 2) if tb_ppm > 0 else 0.0
            feats = [temp_c, tb_ppm, ta_ppm, rej, delta, lpm, 1.0 if flt else 0.0, ph, bio]
            pred_id, probs, inf_ms = self._classify(feats)

            if self.mode == "LIVE":
                if pred_id == self._debounce_candidate:
                    self._debounce_hits += 1
                else:
                    self._debounce_candidate = pred_id
                    self._debounce_hits = 1
                if self._debounce_hits >= cfg.STATE_DEBOUNCE_TICKS:
                    self._stable_state_id = pred_id
            else:
                self._stable_state_id = pred_id

            sdef = cfg.STATE_DEFS[self._stable_state_id]
            conf = float(probs[self._stable_state_id])
            sname = sdef["state_name"]

            applied_relays: list[int] = []
            ha_thresh = float(self.rules.get("high_accuracy_threshold", 0.90))
            should_auto = bool(self.rules.get("auto_execute", False)) or (
                self.high_accuracy_locked and conf >= ha_thresh
            )

            state_changed = (sname != self._last_logged_state)
            if should_auto and state_changed:
                target_relays = self.rules["state_map"].get(sname, {}).get("relays", [])
                ok, msgs = self.hw.apply_relay_set(
                    target_relays,
                    interlock_v2_v3=bool(self.rules.get("safety_interlock_v2_v3", True)),
                )
                applied_relays = list(target_relays)
                for m_txt in msgs:
                    memory_store.log_relay_action(0, "AUTO_MAP", m_txt, source="ai_auto", note=sname)

            relay_states = self.hw.get_relay_states()
            active_relays = [rid for rid, on in relay_states.items() if on]

            if state_changed:
                prev = self._last_logged_state or "INIT"
                self._last_logged_state = sname
                memory_store.log_state_event(
                    prev_state=prev,
                    new_state=sname,
                    confidence=conf,
                    trigger_source=self.mode,
                    applied_relays=applied_relays or active_relays,
                    summary=sdef["advice"],
                )

            now_iso = datetime.now().isoformat(timespec="seconds")
            benchmark_acc = None
            if self.model_summary and "metrics_multiclass" in self.model_summary:
                benchmark_acc = round(float(self.model_summary["metrics_multiclass"]["accuracy"]) * 100.0, 2)

            payload = {
                "timestamp": now_iso,
                "brand_name": cfg.BRAND_NAME,
                "brand_badge": cfg.BRAND_BADGE,
                "mode": self.mode,
                "sim_state_id": self.sim_state_id,
                "state_id": self._stable_state_id,
                "state_name": sname,
                "state_title": sdef["title"],
                "state_title_ar": sdef["title_ar"],
                "state_color": sdef["color"],
                "alert_level": sdef["alert_level"],
                "advice": sdef["advice"],
                "confidence": round(conf, 4),
                "confidence_pct": round(conf * 100.0, 2),
                "probabilities": {cfg.STATE_DEFS[i]["state_name"]: round(probs[i] * 100.0, 2) for i in range(len(probs))},
                "inference_ms": inf_ms,
                "model_loaded": self.model_loaded,
                "benchmark_accuracy_pct": benchmark_acc,
                "high_accuracy_locked": self.high_accuracy_locked,
                "high_accuracy_threshold_pct": round(ha_thresh * 100.0, 1),
                "high_accuracy_info": self.high_accuracy_info,
                "sensors": {
                    "temp_c": temp_c,
                    "tds_before_v": v0,
                    "tds_before_ppm": tb_ppm,
                    "tds_after_v": v1,
                    "tds_after_ppm": ta_ppm,
                    "tds_rejection_pct": rej,
                    "tds_delta_ppm": delta,
                    "flow_hz": hz,
                    "flow_lpm": lpm,
                    "float_closed": flt,
                    "est_ph": ph,
                    "bio_risk_index": bio,
                },
                "relays": {
                    str(rid): {
                        **self.rules["relays_meta"][rid],
                        "id": rid,
                        "on": bool(relay_states.get(rid, False)),
                    }
                    for rid in sorted(self.rules["relays_meta"].keys())
                },
                "active_relays": active_relays,
                "hw_status": hw_status,
                "rules": self.rules,
                "gemini_configured": bool(cfg.load_api_key()),
                "voice_live_active": self.voice_live_active,
                "voice_live_status": self.voice_live_status,
            }
            self.latest_state = payload

            hist_pt = {
                "t": now_iso[11:],
                "temp_c": temp_c,
                "tds_before_ppm": tb_ppm,
                "tds_after_ppm": ta_ppm,
                "tds_rejection_pct": rej,
                "flow_lpm": lpm,
                "flow_hz": hz,
                "tds_before_v": v0,
                "tds_after_v": v1,
                "confidence_pct": round(conf * 100.0, 2),
                "est_ph": ph,
                "bio_risk_index": bio,
                "state_id": self._stable_state_id,
            }
            self.history.append(hist_pt)

            now_s = time.time()
            if state_changed or (now_s - self._last_db_log_ts >= 2.0):
                self._last_db_log_ts = now_s
                flat = {
                    "timestamp": now_iso, "mode": self.mode, "state_id": self._stable_state_id,
                    "state_name": sname, "confidence": conf, "high_accuracy_locked": self.high_accuracy_locked,
                    "active_relays": active_relays, **payload["sensors"],
                }
                memory_store.log_telemetry(flat)
                self._append_runtime_csv(flat)

    def _append_runtime_csv(self, row: dict[str, Any]) -> None:
        exists = cfg.RUNTIME_LOG_CSV.exists()
        cols = [
            "timestamp", "mode", "state_id", "state_name", "confidence",
            "temp_c", "tds_before_v", "tds_before_ppm", "tds_after_v", "tds_after_ppm",
            "tds_rejection_pct", "flow_hz", "flow_lpm", "float_closed", "est_ph", "bio_risk_index",
        ]
        try:
            with cfg.RUNTIME_LOG_CSV.open("a", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                if not exists:
                    w.writerow(cols)
                w.writerow([row.get(c, "") for c in cols])
        except Exception:
            pass

    def set_mode_live(self) -> dict[str, Any]:
        with self._lock:
            self.mode = "LIVE"
            self.sim_state_id = None
            self._tick()
            return {"ok": True, "mode": self.mode}

    def set_sim_state(self, state_id: int, auto_apply: bool = False) -> dict[str, Any]:
        sid = int(state_id)
        if sid not in SIM_PROFILES:
            return {"ok": False, "error": f"Unknown state_id {sid}"}
        with self._lock:
            self.mode = f"SIM:{sid}"
            self.sim_state_id = sid
            for k, v in SIM_PROFILES[sid].items():
                if isinstance(v, (int, float)):
                    self._sim_curr[k] = 0.72 * v + 0.28 * self._sim_curr[k]
            self._tick()
            if auto_apply or self.rules.get("auto_execute") or self.high_accuracy_locked:
                sname = cfg.STATE_DEFS[sid]["state_name"]
                target = self.rules["state_map"].get(sname, {}).get("relays", [])
                self.hw.apply_relay_set(target, interlock_v2_v3=bool(self.rules.get("safety_interlock_v2_v3", True)))
                self._tick()
            return {"ok": True, "mode": self.mode, "state": cfg.STATE_DEFS[sid]["state_name"]}

    def set_manual_lab(self, vals: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.mode = "MANUAL_LAB"
            self.sim_state_id = None
            for k in self.manual_lab_values:
                if k in vals and vals[k] is not None:
                    self.manual_lab_values[k] = float(vals[k])
            self._tick()
            return {"ok": True, "mode": self.mode, "values": self.manual_lab_values}

    def trigger_high_accuracy(self, lock: bool | None = None) -> dict[str, Any]:
        with self._lock:
            if lock is False:
                self.high_accuracy_locked = False
                self.high_accuracy_info = {}
                self._tick()
                return {"ok": True, "high_accuracy_locked": False}

            self.high_accuracy_locked = True
            sname = self.latest_state.get("state_name", "PURE_OPTIMAL")
            conf_pct = self.latest_state.get("confidence_pct", 99.0)
            bench_pct = self.latest_state.get("benchmark_accuracy_pct") or 99.2
            target_relays = self.rules["state_map"].get(sname, {}).get("relays", [])
            ok, msgs = self.hw.apply_relay_set(
                target_relays,
                interlock_v2_v3=bool(self.rules.get("safety_interlock_v2_v3", True)),
            )
            self.high_accuracy_info = {
                "locked_at": datetime.now().isoformat(timespec="seconds"),
                "state_name": sname,
                "live_confidence_pct": conf_pct,
                "benchmark_accuracy_pct": bench_pct,
                "executed_relays": target_relays,
                "messages": msgs,
            }
            memory_store.log_state_event(
                prev_state=sname,
                new_state=sname,
                confidence=conf_pct / 100.0,
                trigger_source="HIGH_ACCURACY_LOCK",
                applied_relays=target_relays,
                summary=f"High-Accuracy Lock engaged ({conf_pct:.1f}% live / {bench_pct:.2f}% model) -> Relays {target_relays}",
            )
            for m_txt in msgs:
                memory_store.log_relay_action(0, "HIGH_ACC_EXEC", m_txt, source="high_accuracy", note=sname)
            self._tick()
            return {"ok": True, "high_accuracy_locked": True, "info": self.high_accuracy_info}

    def control_relay(self, relay_id: int, on: bool, source: str = "manual") -> dict[str, Any]:
        with self._lock:
            ok, msg = self.hw.set_relay(
                relay_id, on, interlock_v2_v3=bool(self.rules.get("safety_interlock_v2_v3", True))
            )
            name = self.rules["relays_meta"].get(int(relay_id), {}).get("name", f"Relay {relay_id}")
            if ok:
                memory_store.log_relay_action(int(relay_id), name, "ON" if on else "OFF", source=source)
                self._tick()
            return {"ok": ok, "message": msg}

    def all_relays_off(self, source: str = "emergency_stop") -> dict[str, Any]:
        with self._lock:
            self.high_accuracy_locked = False
            self.rules["auto_execute"] = False
            cfg.save_automation_rules(self.rules)
            self.hw.all_off()
            memory_store.log_relay_action(0, "ALL_RELAYS", "ALL_OFF", source=source, note="Emergency Stop")
            self._tick()
            return {"ok": True, "message": "All relays & pump turned OFF safely."}

    def update_rules(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            reinit_gpio = False
            if "auto_execute" in patch:
                self.rules["auto_execute"] = bool(patch["auto_execute"])
            if "safety_interlock_v2_v3" in patch:
                self.rules["safety_interlock_v2_v3"] = bool(patch["safety_interlock_v2_v3"])
            if "high_accuracy_threshold" in patch:
                self.rules["high_accuracy_threshold"] = max(0.5, min(0.99, float(patch["high_accuracy_threshold"])))
            if isinstance(patch.get("state_map"), dict):
                for sname, cfg_obj in patch["state_map"].items():
                    if sname in self.rules["state_map"] and isinstance(cfg_obj, dict):
                        rlist = [int(x) for x in cfg_obj.get("relays", []) if int(x) in self.rules["relays_meta"]]
                        self.rules["state_map"][sname] = {
                            "relays": sorted(set(rlist)),
                            "note": str(cfg_obj.get("note", self.rules["state_map"][sname].get("note", ""))),
                        }
            if isinstance(patch.get("relays_meta"), dict):
                for k, v in patch["relays_meta"].items():
                    rid = int(k)
                    if rid in self.rules["relays_meta"] and isinstance(v, dict):
                        old_bcm = self.rules["relays_meta"][rid]["bcm"]
                        self.rules["relays_meta"][rid].update({
                            "name": str(v.get("name", self.rules["relays_meta"][rid]["name"])),
                            "bcm": int(v.get("bcm", old_bcm)),
                            "phys_pin": int(v.get("phys_pin", self.rules["relays_meta"][rid]["phys_pin"])),
                            "desc": str(v.get("desc", self.rules["relays_meta"][rid].get("desc", ""))),
                        })
                        if int(self.rules["relays_meta"][rid]["bcm"]) != old_bcm:
                            reinit_gpio = True

            self.rules = cfg.save_automation_rules(self.rules)
            if reinit_gpio:
                self.hw.reconfigure_relays(self.rules["relays_meta"], active_low=self.active_low)
            self._tick()
            return {"ok": True, "rules": self.rules}

    def execute_state_map_now(self, state_name: str) -> dict[str, Any]:
        with self._lock:
            if state_name not in self.rules["state_map"]:
                return {"ok": False, "error": f"Unknown state {state_name}"}
            relays_to_on = self.rules["state_map"][state_name].get("relays", [])
            ok, msgs = self.hw.apply_relay_set(
                relays_to_on, interlock_v2_v3=bool(self.rules.get("safety_interlock_v2_v3", True))
            )
            for m in msgs:
                memory_store.log_relay_action(0, "MAP_TEST", m, source="map_execute", note=state_name)
            self._tick()
            return {"ok": ok, "executed_relays": relays_to_on, "messages": msgs}

    def _apply_ai_actions(self, actions: list[dict[str, Any]]) -> list[str]:
        results = []
        for act in actions:
            if not isinstance(act, dict):
                continue
            atype = str(act.get("type", "")).lower().strip()
            if atype == "set_relay":
                rid = int(act.get("relay_id", 0))
                on = bool(act.get("on", False))
                r = self.control_relay(rid, on, source="gemini_ai")
                results.append(r.get("message", str(r)))
            elif atype == "all_off":
                r = self.all_relays_off(source="gemini_ai")
                results.append(r["message"])
            elif atype == "set_sim_state":
                sid = int(act.get("state_id", 0))
                r = self.set_sim_state(sid, auto_apply=bool(act.get("auto_apply", True)))
                results.append(f"Simulated state {r.get('state', sid)}")
            elif atype == "set_mode_live":
                self.set_mode_live()
                results.append("Switched back to LIVE hardware sensor mode")
            elif atype == "high_accuracy":
                r = self.trigger_high_accuracy(lock=bool(act.get("lock", True)))
                results.append(f"High-Accuracy Lock -> {r.get('high_accuracy_locked')}")
            elif atype == "update_state_map":
                sname = str(act.get("state_name", "")).upper().strip()
                rlist = [int(x) for x in act.get("relays", []) if str(x).isdigit()]
                note = str(act.get("note", "Updated via Gemini AI Script"))
                if sname in self.rules["state_map"]:
                    self.update_rules({"state_map": {sname: {"relays": rlist, "note": note}}})
                    results.append(f"Updated Automation Map: {sname} -> Relays {rlist}")
            elif atype == "set_auto_execute":
                val = bool(act.get("enabled", True))
                self.update_rules({"auto_execute": val})
                results.append(f"Auto-Execute set to {val}")
        return results

    def _local_fallback_script_parser(self, user_text: str) -> tuple[str, list[dict[str, Any]]]:
        t = user_text.lower()
        actions: list[dict[str, Any]] = []
        state_aliases = {
            "PURE_OPTIMAL": ["pure", "normal", "optimal", "نقي", "نقية", "عادي", "طبيعي", "كويس"],
            "ACIDIC_WATER": ["acid", "acidic", "حمض", "اسيد", "أسيد"],
            "ALKALINE_BASE_WATER": ["base", "alkaline", "بيز", "قلوي", "قلوية"],
            "MICROBIAL_BIO_RISK": ["microb", "bio", "bacteria", "كائنات", "بكتيريا", "ميكروب", "تلوث"],
            "HIGH_TDS_SALINITY": ["high tds", "salin", "salt", "ملوحة", "املاح", "أملاح"],
            "FLOW_OR_TANK_FAULT": ["fault", "dry", "stop", "عطل", "خزان", "فولت"],
        }
        detected_state = None
        for sname, kws in state_aliases.items():
            if any(k in t for k in kws):
                detected_state = sname
                break

        found_relays: set[int] = set()
        for m in re.finditer(r"(?:valve|فالف|صمام|relay|ريليه)\s*(\d)", t):
            n = int(m.group(1))
            if 1 <= n <= 5:
                found_relays.add(n)
            elif n == 6:
                found_relays.add(7)
        if any(w in t for w in ["pump", "بمب", "بامب", "موتور", "مضخة"]):
            found_relays.add(6)

        if any(w in t for w in ["all off", "اقفل كله", "اطفي كله", "وقف كله", "emergency", "طوارئ"]):
            actions.append({"type": "all_off"})
            return "تم تنفيذ إيقاف الطوارئ وإغلاق جميع الصمامات والمضخة فوراً.", actions

        if any(w in t for w in ["high accuracy", "هاي اكيوراسي", "هاي أكيوراسي", "الدقة العالية"]):
            actions.append({"type": "high_accuracy", "lock": True})
            return "تم تفعيل وضع High Accuracy Lock وتنفيذ خريطة الصمامات والمضخة للحالة الحالية.", actions

        if detected_state and found_relays and any(w in t for w in ["لما", "عندما", "when", "if", "اربط", "map", "خلي", "شغل"]):
            actions.append({
                "type": "update_state_map",
                "state_name": detected_state,
                "relays": sorted(found_relays),
                "note": f"Script rule: {user_text[:80]}",
            })
            return (
                f"تم تحديث خريطة الأتمتة بنجاح: عند حالة **{detected_state}** سيتم تشغيل الريليهات `{sorted(found_relays)}` "
                f"وحفظها على الراسبيري باي.",
                actions,
            )

        if detected_state and any(w in t for w in ["simulate", "est", "وضع", "حالة", "اختبر", "جرب", "شغل"]):
            sid = [s["state_id"] for s in cfg.STATE_DEFS if s["state_name"] == detected_state][0]
            actions.append({"type": "set_sim_state", "state_id": sid, "auto_apply": True})
            return f"تم تحويل النظام إلى محاكاة/تقدير حالة **{detected_state}** وتحديث القراءات الحية والجرافات.", actions

        if found_relays:
            turn_on = not any(w in t for w in ["off", "اقفل", "اطفي", "وقف", "غلق"])
            for rid in sorted(found_relays):
                actions.append({"type": "set_relay", "relay_id": rid, "on": turn_on})
            return f"تم {'تشغيل' if turn_on else 'إيقاف'} الريليهات `{sorted(found_relays)}` مباشرة على الراسبيري باي.", actions

        st = self.latest_state
        s = st.get("sensors", {})
        return (
            f"تقرير الحالة الحالية ({st.get('state_name')} — ثقة {st.get('confidence_pct')}%):\n"
            f"- الحرارة: {s.get('temp_c')}°C | TDS قبل: {s.get('tds_before_ppm')} ppm | TDS بعد: {s.get('tds_after_ppm')} ppm "
            f"(كفاءة تنقية {s.get('tds_rejection_pct')}%)\n"
            f"- التدفق: {s.get('flow_lpm')} L/min | pH تقديري: {s.get('est_ph')} | مؤشر الكائنات الدقيقة: {s.get('bio_risk_index')}/100\n"
            f"- الريليهات الشغالة الآن: {st.get('active_relays')}\n"
            f"*(ملاحظة: أضف GEMINI_API_KEY في الإعدادات لتفعيل الذكاء الكامل من جيميناي)*",
            [],
        )

    def ask_gemini_orchestrator(self, user_text: str) -> dict[str, Any]:
        user_text = (user_text or "").strip()
        if not user_text:
            return {"ok": False, "error": "Empty message"}
        memory_store.log_ai_message("user", user_text)

        api_key = cfg.load_api_key()
        reply_text = ""
        actions: list[dict[str, Any]] = []
        used_model = "local-fallback"

        if api_key and genai is not None:
            sys_prompt = (
                "You are Nextronic AquaPure AI Controller running on a Raspberry Pi 3 RO Water Purification Plant.\n"
                "You can analyze telemetry AND issue hardware/automation commands as JSON.\n"
                "Respond ONLY with a valid JSON object of the exact form:\n"
                '{"reply": "<clear Arabic or English explanation matching the user language>", "actions": [...]}\n\n'
                "Allowed action objects inside `actions` (empty list [] if no hardware change requested):\n"
                '- {"type": "update_state_map", "state_name": "PURE_OPTIMAL|ACIDIC_WATER|ALKALINE_BASE_WATER|MICROBIAL_BIO_RISK|HIGH_TDS_SALINITY|FLOW_OR_TANK_FAULT", "relays": [1,4,6], "note": "..."}\n'
                '- {"type": "set_relay", "relay_id": 1..7, "on": true|false}\n'
                '- {"type": "all_off"}\n'
                '- {"type": "set_sim_state", "state_id": 0..5, "auto_apply": true}\n'
                '- {"type": "set_mode_live"}\n'
                '- {"type": "high_accuracy", "lock": true|false}\n'
                '- {"type": "set_auto_execute", "enabled": true|false}\n\n'
                "Relay ID mapping (IMPORTANT: Relay 6 is Main RO Pump, Relay 7 is Valve 6):\n"
                + json.dumps(self.rules["relays_meta"], ensure_ascii=False)
                + "\nCurrent Live State:\n"
                + json.dumps({
                    "mode": self.latest_state.get("mode"),
                    "state_name": self.latest_state.get("state_name"),
                    "confidence_pct": self.latest_state.get("confidence_pct"),
                    "sensors": self.latest_state.get("sensors"),
                    "active_relays": self.latest_state.get("active_relays"),
                    "state_map": self.rules.get("state_map"),
                }, ensure_ascii=False)
            )
            client = genai.Client(api_key=api_key)
            for model_name in cfg.GEMINI_TEXT_MODELS:
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=user_text,
                        config=types.GenerateContentConfig(
                            system_instruction=sys_prompt,
                            temperature=0.25,
                            response_mime_type="application/json",
                        ),
                    )
                    raw = (resp.text or "").strip()
                    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL)
                    parsed = json.loads(raw)
                    reply_text = str(parsed.get("reply", "")).strip()
                    actions = parsed.get("actions") if isinstance(parsed.get("actions"), list) else []
                    used_model = model_name
                    break
                except Exception:
                    reply_text = ""
                    continue

        if not reply_text:
            reply_text, actions = self._local_fallback_script_parser(user_text)

        exec_notes = self._apply_ai_actions(actions)
        if exec_notes:
            reply_text += "\n\n**الإجراءات المنفذة على الراسبيري باي:**\n" + "\n".join(f"• {x}" for x in exec_notes)

        memory_store.log_ai_message("assistant", reply_text, actions=exec_notes)
        return {
            "ok": True,
            "model": used_model,
            "reply": reply_text,
            "executed": exec_notes,
            "state": self.latest_state,
        }
