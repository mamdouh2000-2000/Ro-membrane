import csv
import random
import os
import argparse
from datetime import datetime, timedelta

parser = argparse.ArgumentParser()
parser.add_argument("--rows", type=int, default=600)
parser.add_argument("--out", default="data/synthetic_demo_only.csv")
args = parser.parse_args()

random.seed()

os.makedirs(os.path.dirname(args.out), exist_ok=True)

# Synthetic demonstration averages.
# These are NOT validated RO operating standards.
tds1 = 0.965
tds2 = 0.960
temperature = 25.50
flow_pulses = 6

start = datetime.now().astimezone().replace(microsecond=0)

fields = [
    "timestamp",
    "tds1_voltage_v",
    "tds2_voltage_v",
    "temperature_c",
    "flow_pulses_1s",
    "flow_hz",
    "flow_lpm_est_yfs201",
    "float_contact_closed_to_gnd",
    "data_source"
]

with open(args.out, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()

    for i in range(args.rows):

        # Smooth random variations around demonstration averages
        tds1 += 0.18 * (0.965 - tds1) + random.gauss(0, 0.002)
        tds2 += 0.18 * (0.960 - tds2) + random.gauss(0, 0.002)

        temperature += (
            0.15 * (25.50 - temperature)
            + random.gauss(0, 0.025)
        )

        # Simulated positive water flow
        flow_pulses += random.choice([-1, 0, 0, 1])
        flow_pulses = max(4, min(8, flow_pulses))

        flow_hz = float(flow_pulses)
        flow_lpm = flow_hz / 7.5

        row = {
            "timestamp": (
                start + timedelta(seconds=i)
            ).isoformat(),

            "tds1_voltage_v": f"{tds1:.5f}",
            "tds2_voltage_v": f"{tds2:.5f}",
            "temperature_c": f"{temperature:.2f}",

            "flow_pulses_1s": flow_pulses,
            "flow_hz": f"{flow_hz:.3f}",
            "flow_lpm_est_yfs201": f"{flow_lpm:.4f}",

            "float_contact_closed_to_gnd": 1,

            "data_source": "SIMULATED_NOT_REAL"
        }

        writer.writerow(row)

print("\nSYNTHETIC DATA GENERATED")
print("------------------------")
print("Rows:", args.rows)
print("File:", args.out)
print("TDS1 average target: 0.965 V")
print("TDS2 average target: 0.960 V")
print("Temperature target: 25.50 C")
print("Flow: simulated positive values")
print("Source: SIMULATED - NOT REAL SENSOR DATA")
