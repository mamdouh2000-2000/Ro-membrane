#!/usr/bin/env python3
"""RO membrane sensor logger for Raspberry Pi 4.

BCM pins:
  DS18B20 DATA: GPIO4 (1-Wire)
  Flow signal: GPIO24 (physical pin 18; assumes open-collector/NPN YF-S201 output)
  Float switch: GPIO25 (physical pin 22; one contact to GND)
  ADS1115 I2C-1 address 0x48; TDS board analog outputs on A0/A1.

This program NEVER operates relays or valves.
TDS values are recorded in VOLTS, not ppm, until each TDS board is calibrated.
"""
from __future__ import annotations
import argparse, csv, glob, os, signal, sys, time
from datetime import datetime
from threading import Lock

ADS_ADDRESS = 0x48
I2C_BUS = 1
FLOW_GPIO = 24
FLOAT_GPIO = 25
FLOW_K_HZ_PER_LPM = 7.5  # nominal YF-S201 estimate; calibrate physically
SAMPLE_SECONDS = 1.0
flow_count = 0
flow_lock = Lock()
running = True


def stop_handler(_signum, _frame):
    global running
    running = False


def read_ds18b20() -> float | None:
    paths = glob.glob('/sys/bus/w1/devices/28-*/w1_slave')
    if not paths:
        return None
    try:
        lines = open(paths[0], 'r', encoding='utf-8').read().splitlines()
        if len(lines) < 2 or not lines[0].rstrip().endswith('YES') or 't=' not in lines[1]:
            return None
        return int(lines[1].split('t=', 1)[1]) / 1000.0
    except (OSError, ValueError, IndexError):
        return None


def read_ads1115_voltage(bus, channel: int) -> float:
    if channel not in (0, 1, 2, 3):
        raise ValueError('ADS1115 channel must be 0..3')
    # Single-shot, AINx-to-GND, PGA +/-4.096 V, 128 SPS.
    config = (0x8000 | ((0b100 + channel) << 12) | (0b001 << 9)
              | (1 << 8) | (0b100 << 5) | 0b11)
    bus.write_i2c_block_data(ADS_ADDRESS, 0x01, [(config >> 8) & 0xFF, config & 0xFF])
    time.sleep(0.012)
    data = bus.read_i2c_block_data(ADS_ADDRESS, 0x00, 2)
    raw = (data[0] << 8) | data[1]
    if raw & 0x8000:
        raw -= 0x10000
    return raw * 4.096 / 32768.0


def make_features(row: dict) -> list[float] | None:
    """Same feature order is used by training and live AI inference."""
    keys = ('tds1_voltage_v', 'tds2_voltage_v', 'temperature_c', 'flow_lpm_est_yfs201')
    try:
        vals = [float(row[k]) for k in keys]
    except (KeyError, TypeError, ValueError):
        return None
    if not all(map(lambda x: x == x and abs(x) != float('inf'), vals)):
        return None
    t1, t2, temp, flow = vals
    return [t1, t2, temp, flow, t2 - t1]


def main() -> int:
    global flow_count
    parser = argparse.ArgumentParser(description='Read RO project sensors and save CSV. No relay control.')
    parser.add_argument('--model', default='', help='Optional trained model .joblib file for live anomaly display')
    parser.add_argument('--csv', default='data/sensor_log.csv', help='CSV output path')
    parser.add_argument('--flow-gpio', type=int, default=FLOW_GPIO, help='BCM GPIO for flow pulse signal (default: 24 / physical pin 18)')
    parser.add_argument('--float-gpio', type=int, default=FLOAT_GPIO, help='BCM GPIO for float switch (default: 25 / physical pin 22)')
    args = parser.parse_args()

    try:
        from smbus2 import SMBus
        from gpiozero import Button, Device
        from gpiozero.pins.lgpio import LGPIOFactory
    except ImportError as exc:
        print(f'Missing dependency: {exc}')
        return 2

    model_pack = None
    if args.model:
        try:
            import joblib
            model_pack = joblib.load(args.model)
            print(f"AI model loaded: {args.model}")
        except Exception as exc:
            print(f'Could not load AI model: {exc}')
            return 2

    try:
        Device.pin_factory = LGPIOFactory(chip=0)
    except Exception as exc:
        print(f'GPIO initialization failed: {exc}')
        return 2

    try:
        bus = SMBus(I2C_BUS)
    except Exception as exc:
        print(f'I2C open failed: {exc}. Enable I2C and check ADS1115 wiring/address.')
        return 2

    def flow_pulse():
        global flow_count
        with flow_lock:
            flow_count += 1

    flow = float_switch = None
    try:
        # Button detects low-going pulses from a compatible open-collector sensor.
        flow = Button(args.flow_gpio, pull_up=True, bounce_time=0.001)
        flow.when_pressed = flow_pulse
        float_switch = Button(args.float_gpio, pull_up=True, bounce_time=0.02)
    except Exception as exc:
        print(f'GPIO input initialization failed: {exc}')
        bus.close()
        return 2

    os.makedirs(os.path.dirname(args.csv) or '.', exist_ok=True)
    fields = ['timestamp', 'tds1_voltage_v', 'tds2_voltage_v', 'temperature_c',
              'flow_pulses_1s', 'flow_hz', 'flow_lpm_est_yfs201', 'float_contact_closed_to_gnd']
    new_file = not os.path.exists(args.csv) or os.path.getsize(args.csv) == 0
    if not new_file:
        try:
            with open(args.csv, newline='', encoding='utf-8') as check:
                old_fields = next(csv.reader(check), [])
            if old_fields != fields:
                root, ext = os.path.splitext(args.csv)
                args.csv = f'{root}_{datetime.now().strftime("%Y%m%d_%H%M%S")}{ext or ".csv"}'
                new_file = True
                print(f'Existing CSV header differs; writing new file: {args.csv}')
        except OSError:
            pass

    signal.signal(signal.SIGINT, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)
    w1_present = bool(glob.glob('/sys/bus/w1/devices/28-*'))

    print('\nRO MEMBRANE - SENSOR LOGGER')
    print('--------------------------')
    print(f'CSV: {args.csv}')
    print('ADS1115 0x48: A0/A1 raw volts (not ppm).')
    print('DS18B20: GPIO4 1-Wire:', 'device found' if w1_present else 'NOT FOUND (check 1-Wire setup/wiring)')
    print(f'Flow: BCM GPIO{args.flow_gpio} (physical pin 18 when GPIO24); Float: BCM GPIO{args.float_gpio} (physical pin 22 when GPIO25).')
    print('Relay outputs are NOT initialized and no valve can be activated by this script.')
    if model_pack:
        print('AI inference enabled. It detects deviations from the learned NORMAL baseline only.')
    print('Press Ctrl+C to stop.\n')

    try:
        with open(args.csv, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if new_file:
                writer.writeheader(); f.flush()
            while running:
                window_start = time.monotonic()
                with flow_lock:
                    count_start = flow_count
                tds1 = tds2 = None
                ads_error = ''
                try:
                    tds1 = read_ads1115_voltage(bus, 0)
                    tds2 = read_ads1115_voltage(bus, 1)
                except Exception as exc:
                    ads_error = str(exc)
                temp_c = read_ds18b20()
                float_closed = bool(float_switch.is_pressed)

                # Important: keep counting for the FULL one-second window.
                remaining = SAMPLE_SECONDS - (time.monotonic() - window_start)
                if remaining > 0:
                    time.sleep(remaining)
                elapsed = max(time.monotonic() - window_start, 0.001)
                with flow_lock:
                    count_end = flow_count
                pulses = count_end - count_start
                flow_hz = pulses / elapsed
                flow_lpm = flow_hz / FLOW_K_HZ_PER_LPM
                ts = datetime.now().astimezone().isoformat(timespec='seconds')
                row = {
                    'timestamp': ts,
                    'tds1_voltage_v': '' if tds1 is None else f'{tds1:.5f}',
                    'tds2_voltage_v': '' if tds2 is None else f'{tds2:.5f}',
                    'temperature_c': '' if temp_c is None else f'{temp_c:.2f}',
                    'flow_pulses_1s': pulses,
                    'flow_hz': f'{flow_hz:.3f}',
                    'flow_lpm_est_yfs201': f'{flow_lpm:.4f}',
                    'float_contact_closed_to_gnd': int(float_closed),
                }
                writer.writerow(row); f.flush()
                line = (f"{ts} | TDS1={row['tds1_voltage_v'] or 'NO READ'} V | "
                        f"TDS2={row['tds2_voltage_v'] or 'NO READ'} V | "
                        f"Temp={row['temperature_c'] or 'NO READ'} C | "
                        f"Flow={flow_hz:.2f} Hz ({flow_lpm:.3f} L/min EST) | "
                        f"Float contact={'CLOSED' if float_closed else 'OPEN'}")
                if ads_error:
                    line += f' | ADS ERROR: {ads_error}'
                if model_pack:
                    features = make_features(row)
                    if features is None:
                        ai_text = 'AI=NO DATA (missing sensor reading)'
                    else:
                        pred = int(model_pack['model'].predict([features])[0])
                        score = float(model_pack['model'].decision_function([features])[0])
                        ai_text = f"AI={'NORMAL' if pred == 1 else 'ANOMALY'} (score={score:.4f})"
                    line += ' | ' + ai_text
                print(line, flush=True)
    finally:
        try:
            flow.close(); float_switch.close()
        except Exception:
            pass
        bus.close()
        print(f'\nStopped. Data saved to {args.csv}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
