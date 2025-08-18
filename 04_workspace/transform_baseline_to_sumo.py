#!/usr/bin/env python3
"""
Transform average_baseline_data.csv into SUMO dfrouter compatible format.

This script:
1. Reads the 15-minute interval baseline data
2. Interpolates to 5-minute intervals (300 seconds) as expected by SUMO
3. Creates the proper CSV format for dfrouter
4. Maps vehicle types: Average_Cars -> qPKW, Average_HGVs -> qLKW
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def time_to_seconds(time_str):
    """Convert HH:MM:SS to seconds since midnight."""
    time_obj = datetime.strptime(time_str, "%H:%M:%S")
    return time_obj.hour * 3600 + time_obj.minute * 60 + time_obj.second

def seconds_to_time(seconds):
    """Convert seconds since midnight to HH:MM:SS."""
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    seconds = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

def interpolate_to_5min_intervals(df):
    """
    Interpolate 15-minute data to 5-minute intervals.
    SUMO dfrouter expects 300-second (5-minute) intervals.
    """
    print("📊 Interpolating from 15-minute to 5-minute intervals...")

    # Convert time to seconds
    df['Time_Seconds'] = df['Time'].apply(time_to_seconds)

    # Create new 5-minute interval time points (0 to 86400 seconds, step 300)
    new_times = np.arange(0, 86400, 300)  # 288 intervals (24 hours * 12 intervals per hour)

    # Interpolate car and HGV data
    cars_interpolated = np.interp(new_times, df['Time_Seconds'], df['Average_Cars'])
    hgvs_interpolated = np.interp(new_times, df['Time_Seconds'], df['Average_HGVs'])

    # Create new dataframe
    new_df = pd.DataFrame({
        'Time_Seconds': new_times,
        'Time': [seconds_to_time(t) for t in new_times],
        'Average_Cars': np.round(cars_interpolated).astype(int),
        'Average_HGVs': np.round(hgvs_interpolated).astype(int)
    })

    print(f"   ✅ Interpolated to {len(new_df)} intervals (5-minute)")
    return new_df

def create_detector_flows_csv(df, detector_name="M50_BASELINE", output_file="M50_Flows_baseline.csv"):
    """
    Create the flows CSV file in the format expected by dfrouter.

    Format: Detector;Time;qPKW;qLKW;vPKW;vLKW
    - Detector: detector identifier
    - Time: time in seconds
    - qPKW: flow of passenger cars (vehicles per time interval)
    - qLKW: flow of trucks (vehicles per time interval)
    - vPKW/vLKW: speeds (set to 0 as in original file)
    """
    print(f"🚗 Creating dfrouter flows CSV: {output_file}")

    flows_data = []

    for _, row in df.iterrows():
        flows_data.append({
            'Detector': detector_name,
            'Time': int(row['Time_Seconds']),
            'qPKW': int(row['Average_Cars']),
            'qLKW': int(row['Average_HGVs']),
            'vPKW': 0,  # Speed data not available, set to 0 like in original
            'vLKW': 0   # Speed data not available, set to 0 like in original
        })

    # Create DataFrame and save
    flows_df = pd.DataFrame(flows_data)

    # Save with semicolon separator as expected by dfrouter
    flows_df.to_csv(output_file, sep=';', index=False)

    print(f"   ✅ Created {output_file} with {len(flows_df)} data points")
    print(f"   📊 Total Cars: {flows_df['qPKW'].sum():,}")
    print(f"   🚛 Total HGVs: {flows_df['qLKW'].sum():,}")

    return flows_df

def create_detector_definition_xml(detector_name="M50_BASELINE", edge_id="106130759", output_file="M50_detectors_baseline.det.xml"):
    """
    Create a simple detector definition XML file for dfrouter.
    This defines where the virtual detector is located on the network.
    """
    print(f"📍 Creating detector definition: {output_file}")

    xml_content = f'''<?xml version="1.0" encoding="UTF-8"?>
<detectors xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/detectors_file.xsd">
    <detectorDefinition id="{detector_name}" lane="{edge_id}_0" pos="50" type="source"/>
</detectors>
'''

    with open(output_file, 'w') as f:
        f.write(xml_content)

    print(f"   ✅ Created detector definition at edge {edge_id}")
    return output_file

def analyze_data(original_df, interpolated_df):
    """Analyze the transformation results."""
    print("\n📈 DATA ANALYSIS")
    print("=" * 50)

    # Original data stats
    orig_cars_total = original_df['Average_Cars'].sum()
    orig_hgvs_total = original_df['Average_HGVs'].sum()
    orig_cars_peak = original_df['Average_Cars'].max()
    orig_hgvs_peak = original_df['Average_HGVs'].max()

    # Interpolated data stats
    interp_cars_total = interpolated_df['Average_Cars'].sum()
    interp_hgvs_total = interpolated_df['Average_HGVs'].sum()
    interp_cars_peak = interpolated_df['Average_Cars'].max()
    interp_hgvs_peak = interpolated_df['Average_HGVs'].max()

    print("ORIGINAL DATA (15-min intervals):")
    print(f"  📊 Total Cars: {orig_cars_total:,}")
    print(f"  🚛 Total HGVs: {orig_hgvs_total:,}")
    print(f"  📈 Peak Cars: {orig_cars_peak:,}")
    print(f"  📈 Peak HGVs: {orig_hgvs_peak:,}")

    print("\nINTERPOLATED DATA (5-min intervals):")
    print(f"  📊 Total Cars: {interp_cars_total:,}")
    print(f"  🚛 Total HGVs: {interp_hgvs_total:,}")
    print(f"  📈 Peak Cars: {interp_cars_peak:,}")
    print(f"  📈 Peak HGVs: {interp_hgvs_peak:,}")

    # Calculate scaling factors (should be close to 3x since we went from 96 to 288 intervals)
    cars_scale = interp_cars_total / orig_cars_total if orig_cars_total > 0 else 0
    hgvs_scale = interp_hgvs_total / orig_hgvs_total if orig_hgvs_total > 0 else 0

    print(f"\nSCALING FACTORS:")
    print(f"  🔢 Cars scaling: {cars_scale:.2f}x (should be ~3x)")
    print(f"  🔢 HGVs scaling: {hgvs_scale:.2f}x (should be ~3x)")

def main():
    """Main transformation process."""
    input_file = "new_baseline/average_baseline_data.csv"

    print("🔄 BASELINE DATA TRANSFORMATION FOR SUMO")
    print("=" * 55)
    print(f"📂 Input file: {input_file}")

    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"❌ Error: Input file {input_file} not found!")
        return

    # Step 1: Read original data
    print(f"\n📖 Reading baseline data...")
    original_df = pd.read_csv(input_file)
    print(f"   ✅ Loaded {len(original_df)} time intervals (15-minute)")
    print(f"   📊 Cars range: {original_df['Average_Cars'].min()} - {original_df['Average_Cars'].max()}")
    print(f"   🚛 HGVs range: {original_df['Average_HGVs'].min()} - {original_df['Average_HGVs'].max()}")

    # Step 2: Interpolate to 5-minute intervals
    interpolated_df = interpolate_to_5min_intervals(original_df)

    # Step 3: Create flows CSV for dfrouter
    flows_df = create_detector_flows_csv(interpolated_df,
                                       detector_name="M50_BASELINE",
                                       output_file="M50_Flows_baseline.csv")

    # Step 4: Create detector definition XML
    detector_file = create_detector_definition_xml(detector_name="M50_BASELINE",
                                                 edge_id="106130759",  # Main M50 edge
                                                 output_file="M50_detectors_baseline.det.xml")

    # Step 5: Analyze results
    analyze_data(original_df, interpolated_df)

    print(f"\n✅ TRANSFORMATION COMPLETE!")
    print("=" * 40)
    print("📁 OUTPUT FILES:")
    print(f"  🚗 Flows data: M50_Flows_baseline.csv")
    print(f"  📍 Detector def: M50_detectors_baseline.det.xml")

    print(f"\n📋 NEXT STEPS:")
    print(f"  1. Use these files with dfrouter to generate routes")
    print(f"  2. Update your SUMO configuration to use the new flows")
    print(f"  3. Test the simulation with the new baseline data")

if __name__ == "__main__":
    main()