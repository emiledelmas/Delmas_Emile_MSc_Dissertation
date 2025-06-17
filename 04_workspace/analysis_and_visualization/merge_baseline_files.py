#!/usr/bin/env python3
"""
Merge the original partial tripinfo file with the resume file to create complete 24h baseline.
"""

import os
import sys
import numpy as np
import json
import matplotlib.pyplot as plt
from generate_24h_baseline import extract_from_corrupted_file, save_baseline_data, plot_baseline_demand

def merge_trip_data(original_file, resume_file, cutoff_time=59323):
    """
    Merge trip data from original (corrupted) file and resume file.
    Use original data up to cutoff_time, then resume data after cutoff_time.
    """

    print(f"🔗 Merging trip data...")
    print(f"   Original file: {original_file}")
    print(f"   Resume file: {resume_file}")
    print(f"   Cutoff time: {cutoff_time} seconds ({cutoff_time/3600:.1f} hours)")

    # Extract data from original file (up to cutoff)
    print(f"📊 Extracting data from original file...")
    original_trips = []

    try:
        with open(original_file, 'r') as f:
            for line_num, line in enumerate(f):
                if '<tripinfo' in line and 'depart=' in line:
                    try:
                        # Extract departure time
                        depart_start = line.find('depart="') + 8
                        if depart_start > 7:
                            depart_end = line.find('"', depart_start)
                            if depart_end > depart_start:
                                depart_time = float(line[depart_start:depart_end])

                                # Only include trips before cutoff
                                if depart_time < cutoff_time:
                                    original_trips.append(depart_time)

                    except (ValueError, IndexError):
                        continue

                if line_num % 50000 == 0 and line_num > 0:
                    print(f"   Processed {line_num:,} lines from original...")

    except Exception as e:
        print(f"   ⚠️ Error reading original file: {e}")

    print(f"   ✅ Original trips (before {cutoff_time/3600:.1f}h): {len(original_trips):,}")

    # Extract data from resume file (after cutoff)
    print(f"📊 Extracting data from resume file...")
    resume_trips = []

    try:
        with open(resume_file, 'r') as f:
            for line_num, line in enumerate(f):
                if '<tripinfo' in line and 'depart=' in line:
                    try:
                        # Extract departure time
                        depart_start = line.find('depart="') + 8
                        if depart_start > 7:
                            depart_end = line.find('"', depart_start)
                            if depart_end > depart_start:
                                depart_time = float(line[depart_start:depart_end])

                                # Only include trips after cutoff
                                if depart_time >= cutoff_time:
                                    resume_trips.append(depart_time)

                    except (ValueError, IndexError):
                        continue

                if line_num % 25000 == 0 and line_num > 0:
                    print(f"   Processed {line_num:,} lines from resume...")

    except Exception as e:
        print(f"   ⚠️ Error reading resume file: {e}")

    print(f"   ✅ Resume trips (after {cutoff_time/3600:.1f}h): {len(resume_trips):,}")

    # Combine all trips
    all_trips = original_trips + resume_trips
    all_trips.sort()  # Sort by departure time

    print(f"   🎯 Total merged trips: {len(all_trips):,}")

    return all_trips

def create_merged_baseline(all_trips, slot_duration_minutes=15):
    """Create baseline data from merged trip list."""

    print(f"📊 Creating baseline from {len(all_trips):,} trips...")

    slot_duration_seconds = slot_duration_minutes * 60
    max_slots = (24 * 3600) // slot_duration_seconds  # 96 slots for 24 hours

    departures_per_slot = np.zeros(max_slots)

    for depart_time in all_trips:
        slot_index = int(depart_time // slot_duration_seconds)
        if 0 <= slot_index < max_slots:
            departures_per_slot[slot_index] += 1

    # Calculate statistics
    demand_variance = np.var(departures_per_slot)
    peak_slot = np.argmax(departures_per_slot)
    peak_hour = (peak_slot * slot_duration_minutes) // 60
    peak_minute = (peak_slot * slot_duration_minutes) % 60

    print(f"   📈 Peak traffic: {departures_per_slot[peak_slot]:.0f} vehicles at {peak_hour:02d}:{peak_minute:02d}")
    print(f"   📊 Demand variance: {demand_variance:.1f}")

    return {
        'departures_per_slot': departures_per_slot.tolist(),
        'total_departures': len(all_trips),
        'demand_variance': float(demand_variance),
        'slot_duration_minutes': slot_duration_minutes,
        'num_slots': max_slots,
        'peak_slot': int(peak_slot),
        'peak_hour': f"{peak_hour:02d}:{peak_minute:02d}"
    }

def main():
    workspace_path = os.path.abspath(".")

    # File paths
    original_file = os.path.join(workspace_path, "ITS", "workspace", "output", "tripinfo_full_24h.out.xml")
    resume_file = os.path.join(workspace_path, "ITS", "workspace", "output", "tripinfo_full_24h.out_resume_from_59323.xml")

    # Check files exist
    if not os.path.exists(original_file):
        print(f"❌ Original file not found: {original_file}")
        return 1

    if not os.path.exists(resume_file):
        print(f"❌ Resume file not found: {resume_file}")
        return 1

    print(f"🏗️ Merging 24-hour baseline data...")

    # Step 1: Merge trip data
    all_trips = merge_trip_data(original_file, resume_file)

    if not all_trips:
        print("❌ No trips found in merged data")
        return 1

    # Step 2: Create baseline
    baseline_data = create_merged_baseline(all_trips)

    # Step 3: Save merged baseline
    output_file = os.path.join(workspace_path, "baseline_24h_merged.json")
    save_baseline_data(baseline_data, output_file)

    # Step 4: Create plot
    plot_file = output_file.replace('.json', '.png')
    plot_baseline_demand(baseline_data, plot_file)

    print("\n" + "="*60)
    print("✅ MERGED 24-HOUR BASELINE COMPLETE!")
    print(f"   Baseline data: {output_file}")
    print(f"   Baseline plot: {plot_file}")
    print(f"   Total vehicles: {baseline_data['total_departures']:,}")
    print(f"   Peak time: {baseline_data['peak_hour']}")
    print(f"   Time coverage: 24.0 hours")
    print("="*60)

    return 0

if __name__ == "__main__":
    sys.exit(main())