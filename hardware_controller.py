"""Raspberry Pi 3 Hardware Controller for Nextronic AquaPure AI.

Verified GPIO Wiring (BCM numbering):
  Valve 1 (Phys 11) -> BCM 17
  Valve 2 (Phys 15) -> BCM 22
  Valve 3 (Phys 16) -> BCM 23
  Valve 4 (Phys 37) -> BCM 26
  Valve 5 (Phys 38) -> BCM 20
  Pump    (Phys 36) -> BCM 16
  Valve 6 (Phys 13) -> BCM 27
  Flow Sensor       -> BCM 24
  Float Switch      -> BCM 25
  DS18B20 Temp      -> 1-Wire (/sys/bus/w1/devices/28-*/w1_slave)
  ADS1115 TDS       -> I2C Bus 1, 0x48 (AIN0 = TDS Before, AIN1 = TDS After)
"""
from __future__ import annotations

import glob
import threading
import time
from typing import Any

import config as cfg

try:
    from gpiozero import DigitalInputDevice, OutputDevice
except Exception:
    DigitalInputDevice = OutputDevice = None

try:
    from smbus2 import SMBus
except Exception:
    SMBus = None


def voltage_to_tds_ppm(voltage: float, temp_c: float = 25.0) -> float:
    """Standard Gravity/DFRobot TDS temperature-compensated cubic conversion."""
    v = max(0.0, min(3.3, float(voltage)))
    comp_coeff = 1.0 + 0.02 * (float(temp_c) - 25.0)
    comp_v = v / max(0.5, comp_coeff)
    tds = (133.42 * (comp_v ** 3) - 255.86 * (comp_v ** 2) + 857.39 * comp_v) * 0.5
    return round(max(0.0, tds), 2)


def tds_ppm_to_voltage(ppm: float, temp_c: float = 25.0) -> float:
    """Invert TDS formula via binary search for realistic simulation voltage."""
    target = max(0.0, float(ppm))
    lo, hi = 0.0, 2.8
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if voltage_to_tds_ppm(mid, temp_c) < target:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 4)


class AquaPureHardware:
    def __init__(self, relays_meta: dict[int, dict[str, Any]] | None = None, active_low: bool = cfg.ACTIVE_LOW):
        self.active_low = active_low
        self.relays_meta = relays_meta or {k: dict(v) for k, v in cfg.DEFAULT_RELAYS.items()}
        self._lock = threading.RLock()
        self._relays: dict[int, Any] = {}
        self._relay_states: dict[int, bool] = {k: False for k in self.relays_meta}
        self._flow_input = None
        self._float_input = None
        self._flow_pulses = 0
        self._flow_lock = threading.Lock()
        self._last_flow_ts = time.time()

        self.hw_status: dict[str, Any] = {
            "gpio_ready": False,
            "ds18b20_connected": False,
            "ads1115_connected": False,
            "flow_sensor_ready": False,
            "float_switch_ready": False,
            "mock_mode": False,
            "errors": [],
        }
        self.init_hardware()

    def _on_flow_pulse(self) -> None:
        with self._flow_lock:
            self._flow_pulses += 1

    def init_hardware(self) -> None:
        with self._lock:
            self.cleanup_gpio()
            self.hw_status["errors"] = []
            if OutputDevice is None or DigitalInputDevice is None:
                self.hw_status["mock_mode"] = True
                self.hw_status["errors"].append("gpiozero unavailable — running in virtual hardware mode")
                return

            try:
                for rid, meta in self.relays_meta.items():
                    pin = int(meta["bcm"])
                    self._relays[int(rid)] = OutputDevice(
                        pin,
                        active_high=not self.active_low,
                        initial_value=False,
                    )
                    self._relay_states[int(rid)] = False
                self.hw_status["gpio_ready"] = True
                self.hw_status["mock_mode"] = False
            except Exception as exc:
                self.hw_status["gpio_ready"] = False
                self.hw_status["mock_mode"] = True
                self.hw_status["errors"].append(f"GPIO Relay init error: {exc}")

            try:
                self._flow_input = DigitalInputDevice(cfg.FLOW_GPIO, pull_up=False)
                self._flow_input.when_activated = self._on_flow_pulse
                self.hw_status["flow_sensor_ready"] = True
            except Exception as exc:
                self.hw_status["flow_sensor_ready"] = False
                self.hw_status["errors"].append(f"Flow GPIO {cfg.FLOW_GPIO} error: {exc}")

            try:
                self._float_input = DigitalInputDevice(cfg.FLOAT_GPIO, pull_up=True)
                self.hw_status["float_switch_ready"] = True
            except Exception as exc:
                self.hw_status["float_switch_ready"] = False
                self.hw_status["errors"].append(f"Float GPIO {cfg.FLOAT_GPIO} error: {exc}")

    def reconfigure_relays(self, new_relays_meta: dict[int, dict[str, Any]], active_low: bool | None = None) -> None:
        with self._lock:
            if active_low is not None:
                self.active_low = bool(active_low)
            self.relays_meta = {int(k): dict(v) for k, v in new_relays_meta.items()}
            self.init_hardware()

    def set_relay(self, relay_id: int, state: bool, interlock_v2_v3: bool = True) -> tuple[bool, str]:
        rid = int(relay_id)
        with self._lock:
            if rid not in self._relay_states:
                return False, f"Invalid relay id: {rid}"
            if state and interlock_v2_v3:
                if rid == 2 and self._relay_states.get(3, False):
                    return False, "Safety Interlock: Valve 3 (Base) is ON — turn it OFF before Valve 2 (Acid)."
                if rid == 3 and self._relay_states.get(2, False):
                    return False, "Safety Interlock: Valve 2 (Acid) is ON — turn it OFF before Valve 3 (Base)."

            dev = self._relays.get(rid)
            if dev is not None:
                try:
                    if state:
                        dev.on()
                    else:
                        dev.off()
                except Exception as exc:
                    return False, f"GPIO error on relay {rid}: {exc}"
            self._relay_states[rid] = bool(state)
            name = self.relays_meta.get(rid, {}).get("name", f"Relay {rid}")
            return True, f"{name} -> {'ON' if state else 'OFF'}"

    def apply_relay_set(self, active_ids: list[int], interlock_v2_v3: bool = True) -> tuple[bool, list[str]]:
        """Atomically switch off non-requested relays first, then turn on requested relays."""
        desired = {int(x) for x in active_ids if int(x) in self._relay_states}
        if interlock_v2_v3 and (2 in desired and 3 in desired):
            desired.discard(3)
        msgs = []
        with self._lock:
            # First turn OFF all relays not in desired (ensures interlock never blocks transition)
            for rid in sorted(self._relay_states.keys()):
                if rid not in desired and self._relay_states[rid]:
                    ok, msg = self.set_relay(rid, False, interlock_v2_v3=False)
                    msgs.append(msg)
            # Turn ON valves before pump (relay 6)
            ordered = [r for r in sorted(desired) if r != 6] + ([6] if 6 in desired else [])
            for rid in ordered:
                if not self._relay_states[rid]:
                    ok, msg = self.set_relay(rid, True, interlock_v2_v3=interlock_v2_v3)
                    msgs.append(msg)
        return True, msgs

    def all_off(self) -> None:
        with self._lock:
            for rid in list(self._relay_states.keys()):
                self.set_relay(rid, False, interlock_v2_v3=False)

    def get_relay_states(self) -> dict[int, bool]:
        with self._lock:
            return dict(self._relay_states)

    def read_temperature(self) -> float | None:
        devices = glob.glob("/sys/bus/w1/devices/28-*/w1_slave")
        if not devices:
            self.hw_status["ds18b20_connected"] = False
            return None
        try:
            with open(devices[0], "r", encoding="utf-8") as f:
                lines = f.readlines()
            if len(lines) < 2 or "YES" not in lines[0]:
                self.hw_status["ds18b20_connected"] = False
                return None
            pos = lines[1].find("t=")
            if pos == -1:
                return None
            val = int(lines[1][pos + 2:]) / 1000.0
            self.hw_status["ds18b20_connected"] = True
            return round(val, 2)
        except Exception:
            self.hw_status["ds18b20_connected"] = False
            return None

    def _read_ads_channel(self, bus: Any, channel: int) -> float:
        mux = 0b100 + int(channel)
        config = (
            0x8000
            | (mux << 12)
            | (0b001 << 9)   # +/- 4.096V
            | (1 << 8)       # Single-shot
            | (0b100 << 5)   # 128 SPS
            | 0x0003
        )
        bus.write_word_data(cfg.ADS_ADDRESS, 0x01, ((config & 0xFF) << 8) | (config >> 8))
        time.sleep(0.014)
        raw = bus.read_word_data(cfg.ADS_ADDRESS, 0x00)
        raw = ((raw & 0xFF) << 8) | (raw >> 8)
        if raw & 0x8000:
            raw -= 65536
        return round(raw * 0.000125, 4)

    def read_tds_voltages(self) -> tuple[float | None, float | None]:
        if SMBus is None:
            self.hw_status["ads1115_connected"] = False
            return None, None
        try:
            with SMBus(cfg.I2C_BUS) as bus:
                v0 = self._read_ads_channel(bus, cfg.ADS_TDS_BEFORE_CH)
                v1 = self._read_ads_channel(bus, cfg.ADS_TDS_AFTER_CH)
            self.hw_status["ads1115_connected"] = True
            return v0, v1
        except Exception:
            self.hw_status["ads1115_connected"] = False
            return None, None

    def read_flow(self, pulses_per_liter: float = cfg.FLOW_PULSES_PER_LITER) -> tuple[float, float]:
        with self._flow_lock:
            pulses = self._flow_pulses
            self._flow_pulses = 0
        now = time.time()
        elapsed = max(0.05, now - self._last_flow_ts)
        self._last_flow_ts = now
        hz = pulses / elapsed
        lpm = (hz * 60.0) / max(1.0, float(pulses_per_liter))
        return round(hz, 2), round(lpm, 3)

    def read_float_switch(self) -> bool | None:
        if self._float_input is None:
            return None
        try:
            # pull_up=True -> value==0 means CLOSED (GPIO LOW)
            return bool(self._float_input.value == 0)
        except Exception:
            return None

    def read_all_sensors(self, pulses_per_liter: float = cfg.FLOW_PULSES_PER_LITER) -> dict[str, Any]:
        temp = self.read_temperature()
        v0, v1 = self.read_tds_voltages()
        hz, lpm = self.read_flow(pulses_per_liter)
        flt = self.read_float_switch()
        temp_eff = temp if temp is not None else 25.0
        tds_before = voltage_to_tds_ppm(v0, temp_eff) if v0 is not None else None
        tds_after = voltage_to_tds_ppm(v1, temp_eff) if v1 is not None else None
        return {
            "temp_c": temp,
            "tds_before_v": v0,
            "tds_before_ppm": tds_before,
            "tds_after_v": v1,
            "tds_after_ppm": tds_after,
            "flow_hz": hz,
            "flow_lpm": lpm,
            "float_closed": flt,
            "hw_status": dict(self.hw_status),
        }

    def cleanup_gpio(self) -> None:
        for dev in self._relays.values():
            try:
                dev.off()
                dev.close()
            except Exception:
                pass
        self._relays.clear()
        for inp in (self._flow_input, self._float_input):
            if inp is not None:
                try:
                    inp.close()
                except Exception:
                    pass
        self._flow_input = None
        self._float_input = None
