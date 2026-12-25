import os
import glob
import time
import threading

from gpiozero import OutputDevice, DigitalInputDevice
from smbus2 import SMBus

# ---------------- CONFIGURATION ----------------

# Relay GPIO pins (BCM numbering, mapped from physical pins 11, 15, 16, 37, 38, and 13)
# Pump (6) is kept at its existing working BCM pin (16).
RELAYS = {
    1: ("Valve 1 - Good Water", 17),   # Physical Pin 11 -> BCM 17
    2: ("Valve 2", 22),                # Physical Pin 15 -> BCM 22
    3: ("Valve 3", 23),                # Physical Pin 16 -> BCM 23
    4: ("Valve 4 - Water Inlet", 26),  # Physical Pin 37 -> BCM 26
    5: ("Valve 5", 20),                # Physical Pin 38 -> BCM 20
    6: ("pump", 16),                   # Existing working BCM pin 16
    7: ("valve 6", 27),                # Physical Pin 13 -> BCM 27
}

# Typical relay boards are active LOW.
# If the relay behaves in reverse, change this to False.
ACTIVE_LOW = True

ADS_ADDRESS = 0x48
I2C_BUS = 1

FLOW_GPIO = 24
FLOAT_GPIO = 25

# ------------------------------------------------

relays = {}
flow_pulses = 0
flow_lock = threading.Lock()


def flow_pulse():
    global flow_pulses
    with flow_lock:
        flow_pulses += 1


def read_temperature():
    devices = glob.glob("/sys/bus/w1/devices/28-*/w1_slave")

    if not devices:
        return None

    try:
        with open(devices[0], "r") as f:
            lines = f.readlines()

        if "YES" not in lines[0]:
            return None

        position = lines[1].find("t=")

        if position == -1:
            return None

        return int(lines[1][position + 2:]) / 1000.0

    except Exception:
        return None


def read_ads_channel(bus, channel):
    if channel not in (0, 1):
        raise ValueError("Invalid ADS channel")

    # Single-ended AIN0 or AIN1
    mux = 0b100 + channel

    # PGA: +/-4.096V
    # Single-shot mode, 128 SPS
    config = (
        0x8000
        | (mux << 12)
        | (0b001 << 9)
        | (1 << 8)
        | (0b100 << 5)
        | 0x0003
    )

    bus.write_word_data(
        ADS_ADDRESS,
        0x01,
        ((config & 0xFF) << 8) | (config >> 8)
    )

    time.sleep(0.015)

    raw = bus.read_word_data(ADS_ADDRESS, 0x00)
    raw = ((raw & 0xFF) << 8) | (raw >> 8)

    if raw & 0x8000:
        raw -= 65536

    voltage = raw * 0.000125
    return voltage


def sensor_test():
    global flow_pulses
    global flow_input

    print("\n========== SENSOR READINGS ==========")

    # Temperature
    temp = read_temperature()

    if temp is None:
        print("Temperature: ERROR / NOT FOUND")
    else:
        print(f"Temperature: {temp:.2f} C")

    # TDS sensors through ADS1115
    try:
        with SMBus(I2C_BUS) as bus:
            tds_before = read_ads_channel(bus, 0)
            tds_after = read_ads_channel(bus, 1)

        print(f"TDS Before - A0: {tds_before:.4f} V")
        print(f"TDS After  - A1: {tds_after:.4f} V")

    except Exception as e:
        print(f"ADS1115 ERROR: {e}")

    # Flow sensor
    with flow_lock:
        pulses = flow_pulses
        flow_pulses = 0

    elapsed = time.time() - sensor_test.last_time
    sensor_test.last_time = time.time()

    if elapsed > 0:
        frequency = pulses / elapsed
        print(f"Flow Frequency: {frequency:.2f} Hz")
        print("Flow L/min: Not calibrated - check sensor model")

    # Float switch
    if float_input.value == 0:
        print("Float Switch: CLOSED (GPIO LOW)")
    else:
        print("Float Switch: OPEN (GPIO HIGH)")

    print("=====================================\n")


sensor_test.last_time = time.time()

# ---------------- INITIALIZATION ----------------

print("\nInitializing hardware...")

try:
    for number, (name, pin) in RELAYS.items():
        relays[number] = OutputDevice(
            pin,
            active_high=not ACTIVE_LOW,
            initial_value=False
        )

    flow_input = DigitalInputDevice(
        FLOW_GPIO,
        pull_up=False
    )
    flow_input.when_activated = flow_pulse

    float_input = DigitalInputDevice(
        FLOAT_GPIO,
        pull_up=True
    )

    print("All relay outputs initialized OFF.")
    print("Flow sensor initialized.")
    print("Float switch initialized.")

except Exception as e:
    print(f"INITIALIZATION ERROR: {e}")
    raise SystemExit(1)


def show_menu():
    print("\n========== RO HARDWARE TEST ==========")
    print("1 - Valve 1")
    print("2 - Valve 2")
    print("3 - Valve 3")
    print("4 - Valve 4")
    print("5 - Valve 5")
    print("6 - pump")
    print("7 - valve 6")
    print("--------------------------------------")
    print("S - Read all sensors")
    print("A - Show relay states")
    print("X - Turn ALL relays OFF")
    print("Q - Exit")
    print("======================================")


def show_states():
    print("\nRelay States:")

    for number, (name, pin) in RELAYS.items():
        state = "ON" if relays[number].value else "OFF"
        print(f"{number}. {name}: {state}")


def control_relay(number):
    if number not in relays:
        print("Invalid relay number.")
        return

    name = RELAYS[number][0]

    print(f"\nSelected: {name}")
    print("1 - ON")
    print("0 - OFF")

    command = input("Choose action: ").strip()

    if command == "1":

        # Safety interlock: never allow acid and base together.
        if number == 1 and relays[2].value:
            print("ERROR: Base valve is ON. Turn it OFF first.")
            return

        if number == 2 and relays[1].value:
            print("ERROR: Acid valve is ON. Turn it OFF first.")
            return

        # Avoid switching on the pump during an isolated relay test
        if number == 7:
            print("WARNING: Make sure water is available and a safe")
            print("flow path is open before powering the pump.")
            confirm = input("Type YES to confirm: ").strip()

            if confirm != "YES":
                print("Pump activation cancelled.")
                return

        relays[number].on()
        print(f"{name}: ON")

    elif command == "0":
        relays[number].off()
        print(f"{name}: OFF")

    else:
        print("Invalid command. Use 1 or 0.")


# ---------------- MAIN LOOP ----------------

try:
    # Initial sensor reading
    sensor_test()

    while True:
        show_menu()

        choice = input("Select device or command: ").strip().upper()

        if choice in ("1", "2", "3", "4", "5", "6", "7"):
            control_relay(int(choice))

        elif choice == "S":
            sensor_test()

        elif choice == "A":
            show_states()

        elif choice == "X":
            for relay in relays.values():
                relay.off()
            print("All relays turned OFF.")

        elif choice == "Q":
            print("Exiting hardware test.")
            break

        else:
            print("Invalid selection.")

except KeyboardInterrupt:
    print("\nInterrupted by user.")

finally:
    print("\nTurning all relays OFF...")

    for relay in relays.values():
        relay.off()
        relay.close()

    flow_input.close()
    float_input.close()

    print("Hardware test stopped safely.")
