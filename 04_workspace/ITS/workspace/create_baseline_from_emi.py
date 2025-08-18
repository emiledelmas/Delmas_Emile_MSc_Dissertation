#!/usr/bin/env python3
"""
create_baseline_from_emitters.py
Turn *emitters.emi.xml into baseline_24h.json in seconds.
"""

import xml.etree.ElementTree as ET
import numpy as np
import matplotlib.pyplot as plt
import json, argparse, os

SLOT_MINUTES = 15
SLOTS = 24 * 60 // SLOT_MINUTES       # 96

def build_baseline(emi_path: str, out_json: str):
    print(f"📂 Reading {emi_path} …")
    tree = ET.parse(emi_path)
    dep_per_slot = np.zeros(SLOTS, dtype=int)
    dep_cars = np.zeros(SLOTS, dtype=int)
    dep_trucks = np.zeros(SLOTS, dtype=int)

    for veh in tree.iter('vehicle'):
        depart = float(veh.get('depart', 0.0))
        slot = int(depart // (SLOT_MINUTES * 60))
        if 0 <= slot < SLOTS:
            vtype = veh.get('type', 'PKW').upper()
            if vtype == 'LKW':
                dep_trucks[slot] += 1
            else:
                dep_cars[slot] += 1
            dep_per_slot[slot] += 1  # total

    variance = float(np.var(dep_per_slot))
    peak = int(np.argmax(dep_per_slot))
    peak_hour = f"{(peak * SLOT_MINUTES)//60:02d}:{(peak * SLOT_MINUTES)%60:02d}"

    baseline = {
        "departures_per_slot": dep_per_slot.tolist(),
        "total_departures": int(dep_per_slot.sum()),
        "demand_variance": variance,
        "departures_cars_per_slot": dep_cars.tolist(),
        "departures_trucks_per_slot": dep_trucks.tolist(),
        "slot_duration_minutes": SLOT_MINUTES,
        "num_slots": SLOTS,
        "peak_slot": peak,
        "peak_hour": peak_hour,
    }
    with open(out_json, "w") as f:
        json.dump(baseline, f, indent=2)

    # --- Plot departures ---
    hours = np.arange(SLOTS) * SLOT_MINUTES / 60
    plt.figure(figsize=(12, 5))
    plt.plot(hours, dep_per_slot, label="Total", color="black")
    plt.plot(hours, dep_cars, label="Cars (PKW)", color="steelblue")
    plt.plot(hours, dep_trucks, label="Trucks (LKW)", color="darkorange")
    plt.xlabel("Hour of Day")
    plt.ylabel("Departures per 15-min slot")
    plt.title("Departure Profile – Cars vs Trucks")
    plt.legend()
    plt.grid(True, alpha=0.3)

    png_path = os.path.splitext(out_json)[0] + ".png"
    plt.tight_layout()
    plt.savefig(png_path, dpi=120)
    plt.close()

    print(f"✅  Saved baseline  → {out_json}")
    print(f"📈  Plot           → {png_path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--emitters",  required=True, help="*.emi.xml file")
    p.add_argument("--output",    default="baseline_24h_from_emitters.json")
    args = p.parse_args()
    build_baseline(args.emitters, args.output)