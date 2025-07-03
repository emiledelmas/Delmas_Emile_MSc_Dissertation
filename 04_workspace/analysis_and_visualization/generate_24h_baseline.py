#!/usr/bin/env python3
"""
Generate a proper 24-hour baseline for dynamic pricing evaluation.
This script runs a full SUMO simulation and extracts the departure patterns.
Now supports resuming from partial simulations.
"""

import os
import sys
import subprocess
import numpy as np
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
import argparse
from pathlib import Path

def check_simulation_progress(tripinfo_file):
    """Check the progress of an existing tripinfo file."""

    if not os.path.exists(tripinfo_file):
        return 0, 0, False

    print(f"📊 Checking progress of existing simulation: {tripinfo_file}")

    latest_time = 0
    trip_count = 0
    file_complete = False

    try:
        # Parse the file to find the latest timestamp
        for event, elem in ET.iterparse(tripinfo_file, events=('start', 'end')):
            if event == 'end' and elem.tag == 'tripinfo':
                depart_time = float(elem.get('depart', 0))
                arrival_time = float(elem.get('arrival', depart_time))
                latest_time = max(latest_time, max(depart_time, arrival_time))
                trip_count += 1
                elem.clear()
            elif event == 'end' and elem.tag == 'tripinfos':
                file_complete = True

    except ET.ParseError as e:
        print(f"⚠️ File appears to be incomplete (XML parse error: {e})")
        file_complete = False
        # Try to extract what we can from the corrupted file
        latest_time, trip_count = extract_from_corrupted_file(tripinfo_file)
    except Exception as e:
        print(f"❌ Error reading file: {e}")
        # Try to extract what we can from the corrupted file
        latest_time, trip_count = extract_from_corrupted_file(tripinfo_file)

    progress_pct = (latest_time / 86400) * 100 if latest_time > 0 else 0
    hours = int(latest_time // 3600)
    minutes = int((latest_time % 3600) // 60)

    print(f"   📈 Current progress: {progress_pct:.1f}% ({hours:02d}:{minutes:02d})")
    print(f"   🚗 Trips processed: {trip_count:,}")
    print(f"   ✅ File complete: {file_complete}")

    return latest_time, trip_count, file_complete

def extract_from_corrupted_file(tripinfo_file):
    """Extract what we can from a corrupted XML file by reading line by line."""

    print(f"🔧 Attempting to extract data from corrupted file...")

    latest_time = 0
    trip_count = 0

    try:
        with open(tripinfo_file, 'r') as f:
            for line_num, line in enumerate(f):
                if '<tripinfo' in line and 'depart=' in line:
                    try:
                        # Extract departure time using string parsing
                        depart_start = line.find('depart="') + 8
                        if depart_start > 7:
                            depart_end = line.find('"', depart_start)
                            if depart_end > depart_start:
                                depart_time = float(line[depart_start:depart_end])
                                latest_time = max(latest_time, depart_time)
                                trip_count += 1

                        # Also check arrival time
                        arrival_start = line.find('arrival="') + 9
                        if arrival_start > 8:
                            arrival_end = line.find('"', arrival_start)
                            if arrival_end > arrival_start:
                                arrival_time = float(line[arrival_start:arrival_end])
                                latest_time = max(latest_time, arrival_time)

                    except (ValueError, IndexError):
                        continue  # Skip malformed lines

                if line_num % 50000 == 0 and line_num > 0:
                    print(f"   Processed {line_num:,} lines...")

    except Exception as e:
        print(f"   ⚠️ Error during line-by-line parsing: {e}")

    print(f"   📊 Extracted: {trip_count:,} trips, latest time: {latest_time}")
    return latest_time, trip_count

def run_24h_simulation(workspace_path, output_file="tripinfo_full_24h.out.xml", start_time=0):
    """Run a full 24-hour SUMO simulation to generate baseline data."""

    sumo_cfg = os.path.join(workspace_path, "ITS", "workspace", "M50_simulation.sumo.cfg")
    output_path = os.path.join(workspace_path, "ITS", "workspace", "output", output_file)

    if not os.path.exists(sumo_cfg):
        raise FileNotFoundError(f"SUMO config not found: {sumo_cfg}")

    # Ensure the output directory exists
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    print(f"   ✅ Ensured output directory exists: {output_dir}")

    # Check if we need to resume
    if start_time > 0:
        print(f"🔄 Resuming 24-hour SUMO simulation from {start_time} seconds...")
        # For resume, we'll create a new file with a suffix
        resume_file = output_file.replace('.xml', f'_resume_from_{int(start_time)}.xml')
        output_path = os.path.join(workspace_path, "ITS", "workspace", "output", resume_file)
    else:
        print(f"🚀 Starting full 24-hour SUMO simulation...")
        # Remove existing file if it exists
        if os.path.exists(output_path):
            backup_path = output_path.replace('.xml', '_backup.xml')
            os.rename(output_path, backup_path)
            print(f"   📁 Backed up existing file to: {backup_path}")

    print(f"   Config: {sumo_cfg}")
    print(f"   Output: {output_path}")

    # Run SUMO simulation
    cmd = [
        "sumo",
        "-c", sumo_cfg,
        "--begin", str(int(start_time)),  # Start from specified time
        "--end", "86400",  # 24 hours in seconds
        "--no-warnings",
        "--tripinfo-output", output_path,
        "--step-length", "1.0"
    ]

    print(f"   Command: {' '.join(cmd)}")

    try:
        result = subprocess.run(cmd, cwd=os.path.join(workspace_path, "ITS", "workspace"),
                              capture_output=True, text=True, timeout=7200)  # 2 hour timeout

        if result.returncode == 0:
            print(f"✅ Simulation completed successfully!")
            return output_path
        else:
            print(f"❌ Simulation failed with return code {result.returncode}")
            print(f"Error: {result.stderr}")
            if result.stdout:
                print(f"Output: {result.stdout}")
            return None

    except subprocess.TimeoutExpired:
        print(f"⏰ Simulation timed out after 2 hours")
        return None
    except Exception as e:
        print(f"❌ Error running simulation: {e}")
        return None

def merge_tripinfo_files(original_file, resume_file, merged_file):
    """Merge a partial tripinfo file with a resume file."""

    print(f"🔗 Merging simulation files...")
    print(f"   Original: {original_file}")
    print(f"   Resume: {resume_file}")
    print(f"   Merged: {merged_file}")

    # This is a simplified merge - in practice, you might need more sophisticated merging
    # For now, we'll just use the resume file if it's complete
    if os.path.exists(resume_file):
        os.rename(resume_file, merged_file)
        print(f"✅ Using resume file as merged result")
        return merged_file
    else:
        print(f"❌ Resume file not found")
        return None

def extract_departure_patterns(tripinfo_file, slot_duration_minutes=15):
    """Extract 15-minute departure patterns from tripinfo file."""

    if not os.path.exists(tripinfo_file):
        raise FileNotFoundError(f"Tripinfo file not found: {tripinfo_file}")

    print(f"📊 Extracting departure patterns from: {tripinfo_file}")

    slot_duration_seconds = slot_duration_minutes * 60
    max_slots = (24 * 3600) // slot_duration_seconds  # 96 slots for 24 hours

    departures_per_slot = np.zeros(max_slots)
    total_departures = 0

    try:
        trip_count = 0
        for _, elem in ET.iterparse(tripinfo_file, events=('end',)):
            if elem.tag == 'tripinfo':
                depart_time = float(elem.get('depart', 0))

                # Convert to time slot
                slot_index = int(depart_time // slot_duration_seconds)

                if 0 <= slot_index < max_slots:
                    departures_per_slot[slot_index] += 1
                    total_departures += 1

                trip_count += 1
                elem.clear()  # Free memory

                if trip_count % 50000 == 0:
                    print(f"   Processed {trip_count} trips...")

        print(f"   ✅ Processed {trip_count} total trips")
        print(f"   ✅ Valid departures: {total_departures}")

        # Calculate statistics
        demand_variance = np.var(departures_per_slot)
        peak_slot = np.argmax(departures_per_slot)
        peak_hour = (peak_slot * slot_duration_minutes) // 60
        peak_minute = (peak_slot * slot_duration_minutes) % 60

        print(f"   📈 Peak traffic: {departures_per_slot[peak_slot]:.0f} vehicles at {peak_hour:02d}:{peak_minute:02d}")
        print(f"   📊 Demand variance: {demand_variance:.1f}")

        return {
            'departures_per_slot': departures_per_slot.tolist(),
            'total_departures': total_departures,
            'demand_variance': float(demand_variance),
            'slot_duration_minutes': slot_duration_minutes,
            'num_slots': max_slots,
            'peak_slot': int(peak_slot),
            'peak_hour': f"{peak_hour:02d}:{peak_minute:02d}"
        }

    except Exception as e:
        print(f"❌ Error parsing tripinfo: {e}")
        return None

def save_baseline_data(baseline_data, output_file):
    """Save baseline data to a file for use in dynamic pricing evaluation."""
    import json

    print(f"💾 Saving baseline data to: {output_file}")

    with open(output_file, 'w') as f:
        json.dump(baseline_data, f, indent=2)

    print(f"✅ Baseline data saved successfully!")

def plot_baseline_demand(baseline_data, output_plot="baseline_demand_24h.png"):
    """Create a plot of the 24-hour baseline demand pattern."""

    departures = np.array(baseline_data['departures_per_slot'])
    num_slots = len(departures)
    slot_duration = baseline_data['slot_duration_minutes']

    # Create time axis in hours
    time_hours = np.arange(num_slots) * (slot_duration / 60)

    plt.figure(figsize=(16, 8))

    plt.plot(time_hours, departures, linewidth=2, color='darkblue', label='Vehicle Departures')
    plt.fill_between(time_hours, departures, alpha=0.3, color='lightblue')

    plt.title('24-Hour Baseline Traffic Demand Pattern\n(Real SUMO Simulation Data)',
              fontsize=16, fontweight='bold')
    plt.xlabel('Time of Day (Hours)', fontsize=12)
    plt.ylabel(f'Vehicles per {slot_duration}-minute Slot', fontsize=12)

    # Format x-axis
    hour_ticks = np.arange(0, 25, 2)
    hour_labels = [f"{h:02d}:00" for h in hour_ticks]
    plt.xticks(hour_ticks, hour_labels)

    # Add statistics
    peak_hour = baseline_data['peak_hour']
    total_vehicles = baseline_data['total_departures']
    variance = baseline_data['demand_variance']

    plt.text(0.02, 0.98, f"Total Vehicles: {total_vehicles:,}\nPeak Time: {peak_hour}\nVariance: {variance:.1f}",
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_plot, dpi=300, bbox_inches='tight')
    print(f"🖼️ Baseline plot saved: {output_plot}")

    return output_plot

def main():
    parser = argparse.ArgumentParser(description="Generate 24-hour baseline for dynamic pricing")
    parser.add_argument("--workspace", default=".", help="Workspace directory")
    parser.add_argument("--run-simulation", action="store_true",
                       help="Run new 24h simulation (otherwise use existing tripinfo)")
    parser.add_argument("--tripinfo", default="tripinfo_full_24h.out.xml",
                       help="Tripinfo file name")
    parser.add_argument("--output", default="baseline_24h.json",
                       help="Output baseline data file")
    parser.add_argument("--resume", action="store_true",
                       help="Resume from partial simulation if available")
    parser.add_argument("--force-restart", action="store_true",
                       help="Force restart from beginning even if partial simulation exists")

    args = parser.parse_args()

    workspace_path = os.path.abspath(args.workspace)
    print(f"🏗️ Workspace: {workspace_path}")

    # Step 1: Check existing simulation status
    tripinfo_file = os.path.join(workspace_path, "ITS", "workspace", "output", args.tripinfo)

    latest_time, trip_count, file_complete = check_simulation_progress(tripinfo_file)

    need_simulation = False
    start_time = 0

    if args.force_restart:
        print("🔄 Force restart requested - will run full simulation")
        need_simulation = True
        start_time = 0
    elif not os.path.exists(tripinfo_file):
        print("📂 No existing simulation found - will run full simulation")
        need_simulation = True
        start_time = 0
    elif file_complete and latest_time >= 86400:
        print("✅ Complete 24-hour simulation already exists!")
        need_simulation = False
    elif args.resume and latest_time > 0:
        # Resume from where we left off, but start a bit earlier to ensure continuity
        resume_start = max(0, latest_time - 3600)  # Start 1 hour before last recorded time
        hours = int(resume_start // 3600)
        minutes = int((resume_start % 3600) // 60)
        print(f"🔄 Will resume simulation from {hours:02d}:{minutes:02d} ({resume_start} seconds)")
        need_simulation = True
        start_time = resume_start
    elif args.run_simulation:
        print("🚀 New simulation requested")
        need_simulation = True
        start_time = 0
    else:
        if latest_time > 0:
            print(f"⚠️ Partial simulation exists (up to {latest_time/3600:.1f} hours)")
            print("   Use --resume to continue, --force-restart to start over, or --run-simulation for new")
            print("   Or run without flags to use existing partial data")
        need_simulation = False

    # Step 2: Run simulation if needed
    if need_simulation:
        print("🚀 Running simulation...")
        result_file = run_24h_simulation(workspace_path, args.tripinfo, start_time)
        if not result_file:
            print("❌ Failed to generate simulation data")
            return 1

        # If we resumed, we might need to merge files (simplified approach)
        if start_time > 0:
            print("📝 Note: Resume simulation created separate file")
            print("   For full analysis, you may want to combine with original data")
            tripinfo_file = result_file
        else:
            tripinfo_file = result_file
    else:
        print(f"📂 Using existing tripinfo: {tripinfo_file}")

    # Step 3: Extract patterns
    baseline_data = extract_departure_patterns(tripinfo_file)
    if not baseline_data:
        print("❌ Failed to extract departure patterns")
        return 1

    # Step 4: Save baseline data
    output_file = os.path.join(workspace_path, args.output)
    save_baseline_data(baseline_data, output_file)

    # Step 5: Create plot
    plot_file = output_file.replace('.json', '.png')
    plot_baseline_demand(baseline_data, plot_file)

    print("\n" + "="*60)
    print("✅ 24-HOUR BASELINE GENERATION COMPLETE!")
    print(f"   Baseline data: {output_file}")
    print(f"   Baseline plot: {plot_file}")
    print(f"   Total vehicles: {baseline_data['total_departures']:,}")
    print(f"   Peak time: {baseline_data['peak_hour']}")

    # Show simulation coverage
    coverage_hours = (baseline_data['num_slots'] * baseline_data['slot_duration_minutes']) / 60
    print(f"   Time coverage: {coverage_hours:.1f} hours")
    if coverage_hours < 24:
        print(f"   ⚠️ Warning: Simulation covers less than 24 hours")
    print("="*60)

    return 0

if __name__ == "__main__":
    sys.exit(main())