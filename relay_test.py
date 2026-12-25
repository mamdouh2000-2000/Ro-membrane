#!/usr/bin/env python3
"""Test relay channels 1-4 one by one, with NO LOADS connected.

Requires an explicit --active-low or --active-high selection.
Do not guess the trigger polarity. Check the relay-board marking/manual first.
BCM GPIO mapping: CH1=5, CH2=6, CH3=13, CH4=19.
"""

import argparse
import time

PINS = {1: 5, 2: 6, 3: 13, 4: 19}


def main():
    parser = argparse.ArgumentParser(description="Safe no-load relay test")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--active-low", action="store_true", help="INx LOW energizes relay")
    group.add_argument("--active-high", action="store_true", help="INx HIGH energizes relay")
    args = parser.parse_args()

    try:
        from gpiozero import Device, OutputDevice
        from gpiozero.pins.lgpio import LGPIOFactory
    except ImportError as exc:
        print(f"Missing dependency: {exc}")
        return 2

    print("WARNING: Disconnect all solenoid valves and other loads from relay contacts.")
    print("Only the relay board's correct rated logic/coil supply should be connected.")
    answer = input("Type NO-LOAD-TEST to continue: ").strip()
    if answer != "NO-LOAD-TEST":
        print("Cancelled.")
        return 1

    active_high = not args.active_low
    devices = {}
    try:
        Device.pin_factory = LGPIOFactory(chip=0)
        # initial_value=False means logical OFF; physical inactive level follows polarity.
        for channel, pin in PINS.items():
            devices[channel] = OutputDevice(pin, active_high=active_high, initial_value=False)

        print("All four outputs initialized to logical OFF.")
        for channel in PINS:
            answer = input(f"Type TEST {channel} to energize CH{channel} for 1 second, or Enter to skip: ").strip()
            if answer == f"TEST {channel}":
                print(f"CH{channel} ON")
                devices[channel].on()
                time.sleep(1.0)
                devices[channel].off()
                print(f"CH{channel} OFF")
            else:
                print(f"CH{channel} skipped")
        print("Relay test finished. All tested channels are OFF.")
    finally:
        for device in devices.values():
            device.off()
            device.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
