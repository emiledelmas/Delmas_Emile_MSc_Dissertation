#!/usr/bin/env python3
"""
Investigation script to understand the late night travel time peak.
This will help us determine if it's just end-of-simulation artifacts or something more.
"""

import sys
import os
sys.path.append(os.getcwd())

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import xml.etree.ElementTree as ET

def analyze_late_night_phenomenon():
    """
    Deep dive analysis of the late night travel time peak to understand its cause.
    """
    tripinfo_file = os.path.join("ITS", "workspace", "output", "tripinfo.out.xml")

    if not os.path.exists(tripinfo_file):
        print(f"❌ Tripinfo file not found: {tripinfo_file}")
        return None

    print("🔍 Investigating Late Night Travel Time Peak")
    print("=" * 60)
    print(f"📊 Analyzing: {tripinfo_file}")

    # Collect ALL trip data without any filtering
    trips_data = []
    trip_count = 0

    for _, elem in ET.iterparse(tripinfo_file, events=('end',)):
        if elem.tag == 'tripinfo':
            depart_time = float(elem.get('depart'))
            arrival_time = float(elem.get('arrival'))
            duration = float(elem.get('duration'))

            if arrival_time > 0:  # Only completed trips
                trips_data.append({
                    "depart_time": depart_time,
                    "arrival_time": arrival_time,
                    "duration": duration
                })

            trip_count += 1
            elem.clear()

            if trip_count % 50000 == 0:
                print(f"   Processed {trip_count} trips...")

    df = pd.DataFrame(trips_data)
    df['depart_hour'] = (df['depart_time'] // 3600).astype(int)
    df['arrival_hour'] = (df['arrival_time'] // 3600).astype(int)
    df['duration_minutes'] = df['duration'] / 60

    print(f"\n📈 Total trips analyzed: {len(df):,}")
    print(f"   Simulation time range: {df['depart_time'].min():.0f}s to {df['arrival_time'].max():.0f}s")
    print(f"   Duration range: {df['duration'].min():.1f}s to {df['duration'].max():.1f}s")

    # 1. INVESTIGATION: What's the actual simulation end time?
    max_arrival = df['arrival_time'].max()
    simulation_end = 86400  # Expected
    print(f"\n🕐 TIMING ANALYSIS:")
    print(f"   Expected simulation end: {simulation_end}s (24:00)")
    print(f"   Actual max arrival time: {max_arrival:.0f}s ({max_arrival/3600:.2f} hours)")
    print(f"   Difference: {max_arrival - simulation_end:.0f}s")

    # 2. INVESTIGATION: How many trips finish at exactly the simulation end?
    trips_at_end = df[df['arrival_time'] >= simulation_end - 1]  # Within 1 second of end
    print(f"\n🚨 TRIPS FINISHING AT SIMULATION END:")
    print(f"   Trips finishing at/near end time: {len(trips_at_end):,}")
    print(f"   Percentage of total trips: {len(trips_at_end)/len(df)*100:.2f}%")

    if len(trips_at_end) > 0:
        print(f"   Their departure time range: {trips_at_end['depart_time'].min()/3600:.2f}h to {trips_at_end['depart_time'].max()/3600:.2f}h")
        print(f"   Their duration range: {trips_at_end['duration_minutes'].min():.1f}min to {trips_at_end['duration_minutes'].max():.1f}min")

    # 3. INVESTIGATION: Analyze travel times by arrival hour for the last few hours
    print(f"\n⏰ LATE EVENING ANALYSIS (Last 6 hours):")
    for hour in range(18, 24):
        hour_trips = df[df['arrival_hour'] == hour]
        if len(hour_trips) > 0:
            mean_tt = hour_trips['duration_minutes'].mean()
            median_tt = hour_trips['duration_minutes'].median()
            std_tt = hour_trips['duration_minutes'].std()
            max_tt = hour_trips['duration_minutes'].max()
            count = len(hour_trips)

            print(f"   Hour {hour:02d}: {count:6,} trips | Mean: {mean_tt:6.2f}min | Median: {median_tt:6.2f}min | Max: {max_tt:6.1f}min | Std: {std_tt:6.2f}")

    # 4. INVESTIGATION: Look at the distribution of very long trips
    long_trips = df[df['duration_minutes'] > 30]  # Trips longer than 30 minutes
    print(f"\n🐌 VERY LONG TRIPS (>30 minutes):")
    print(f"   Number of trips >30min: {len(long_trips):,}")
    print(f"   Percentage: {len(long_trips)/len(df)*100:.2f}%")

    if len(long_trips) > 0:
        print(f"   Departure hour distribution:")
        for hour in sorted(long_trips['depart_hour'].unique()):
            count = len(long_trips[long_trips['depart_hour'] == hour])
            print(f"     Hour {hour:02d}: {count:,} long trips")

    # 5. INVESTIGATION: Check for patterns in departure vs arrival times
    evening_rush = df[(df['depart_hour'] >= 16) & (df['depart_hour'] <= 19)]
    print(f"\n🚗 EVENING RUSH HOUR ANALYSIS (16:00-19:59 departures):")
    print(f"   Total evening rush departures: {len(evening_rush):,}")

    if len(evening_rush) > 0:
        arrival_distribution = evening_rush['arrival_hour'].value_counts().sort_index()
        print(f"   Where these trips actually arrive:")
        for hour, count in arrival_distribution.items():
            if hour >= 20:  # Focus on late arrivals
                pct = count / len(evening_rush) * 100
                print(f"     Hour {hour:02d}: {count:,} trips ({pct:.1f}%)")

    # 6. VISUALIZATION: Create diagnostic plots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Plot 1: Histogram of all trip durations
    axes[0,0].hist(df['duration_minutes'], bins=100, alpha=0.7, edgecolor='black')
    axes[0,0].set_title('Distribution of All Trip Durations')
    axes[0,0].set_xlabel('Duration (minutes)')
    axes[0,0].set_ylabel('Number of Trips')
    axes[0,0].axvline(30, color='red', linestyle='--', label='30 min threshold')
    axes[0,0].legend()

    # Plot 2: Arrival time vs Duration (scatter plot for long trips)
    long_sample = long_trips.sample(n=min(len(long_trips), 5000), random_state=42) if len(long_trips) > 0 else long_trips
    if len(long_sample) > 0:
        axes[0,1].scatter(long_sample['arrival_time']/3600, long_sample['duration_minutes'],
                         alpha=0.6, s=10, c='red')
        axes[0,1].set_title('Long Trips: Arrival Time vs Duration')
        axes[0,1].set_xlabel('Arrival Time (hours)')
        axes[0,1].set_ylabel('Duration (minutes)')
        axes[0,1].axvline(24, color='black', linestyle='--', label='Simulation End')
        axes[0,1].legend()

    # Plot 3: Number of arrivals per hour (focus on evening)
    hourly_arrivals = df['arrival_hour'].value_counts().sort_index()
    axes[1,0].bar(hourly_arrivals.index, hourly_arrivals.values, alpha=0.7)
    axes[1,0].set_title('Number of Trip Arrivals by Hour')
    axes[1,0].set_xlabel('Hour of Day')
    axes[1,0].set_ylabel('Number of Arrivals')
    axes[1,0].set_xticks(range(0, 24, 2))

    # Plot 4: Mean travel time by arrival hour
    hourly_mean_tt = df.groupby('arrival_hour')['duration_minutes'].mean()
    hourly_median_tt = df.groupby('arrival_hour')['duration_minutes'].median()
    axes[1,1].plot(hourly_mean_tt.index, hourly_mean_tt.values, 'ro-', label='Mean', linewidth=2)
    axes[1,1].plot(hourly_median_tt.index, hourly_median_tt.values, 'bo--', label='Median', linewidth=2)
    axes[1,1].set_title('Travel Time by Arrival Hour')
    axes[1,1].set_xlabel('Arrival Hour')
    axes[1,1].set_ylabel('Travel Time (minutes)')
    axes[1,1].legend()
    axes[1,1].set_xticks(range(0, 24, 2))

    plt.tight_layout()
    plt.savefig('late_night_investigation.png', dpi=300, bbox_inches='tight')
    print(f"\n🖼️ Diagnostic plots saved to: late_night_investigation.png")
    plt.show()

    # 7. FINAL ASSESSMENT
    print(f"\n🎯 ASSESSMENT:")

    end_time_threshold = simulation_end - 300  # 5 minutes before end
    very_late_arrivals = df[df['arrival_time'] >= end_time_threshold]

    if len(very_late_arrivals) > len(trips_at_end) * 2:
        print(f"   ⚠️  This appears to be MORE than just end-of-simulation artifacts.")
        print(f"   ⚠️  There are {len(very_late_arrivals):,} trips arriving in the last 5 minutes.")
        print(f"   ⚠️  This suggests genuine late-night congestion or traffic patterns.")
    else:
        print(f"   ✅ This appears to be primarily end-of-simulation artifacts.")
        print(f"   ✅ Only {len(very_late_arrivals):,} trips in the last 5 minutes.")

    return df

if __name__ == "__main__":
    analyze_late_night_phenomenon()