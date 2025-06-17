#!/usr/bin/env python3
"""
Investigation script to understand the counter-intuitive pattern:
Why do travel times INCREASE when demand DECREASES at 23:00?
"""

import sys
import os
sys.path.append(os.getcwd())

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import xml.etree.ElementTree as ET

def investigate_capacity_paradox():
    """
    Investigate why travel times spike when demand drops at 23:00
    """
    tripinfo_file = os.path.join("ITS", "workspace", "output", "tripinfo.out.xml")

    print("🔍 Investigating the Capacity Paradox (23:00 Anomaly)")
    print("=" * 60)

    # Load trip data
    trips_data = []
    for _, elem in ET.iterparse(tripinfo_file, events=('end',)):
        if elem.tag == 'tripinfo':
            depart_time = float(elem.get('depart'))
            arrival_time = float(elem.get('arrival'))
            duration = float(elem.get('duration'))

            if arrival_time > 0:
                trips_data.append({
                    "depart_time": depart_time,
                    "arrival_time": arrival_time,
                    "duration": duration
                })
            elem.clear()

    df = pd.DataFrame(trips_data)
    df['depart_hour'] = (df['depart_time'] // 3600).astype(int)
    df['arrival_hour'] = (df['arrival_time'] // 3600).astype(int)
    df['duration_minutes'] = df['duration'] / 60

    print(f"📊 Analyzing {len(df):,} trips")

    # 1. Calculate hourly metrics
    hourly_stats = {}
    for hour in range(20, 24):  # Focus on evening hours
        hour_departed = df[df['depart_hour'] == hour]
        hour_arrived = df[df['arrival_hour'] == hour]

        if len(hour_departed) > 0 and len(hour_arrived) > 0:
            hourly_stats[hour] = {
                'departures': len(hour_departed),
                'arrivals': len(hour_arrived),
                'avg_travel_time': hour_arrived['duration_minutes'].mean(),
                'median_travel_time': hour_arrived['duration_minutes'].median(),
                'std_travel_time': hour_arrived['duration_minutes'].std(),
                'throughput_ratio': len(hour_arrived) / len(hour_departed) if len(hour_departed) > 0 else 0
            }

    # 2. Print the paradox clearly
    print(f"\n📈 THE CAPACITY PARADOX:")
    print(f"{'Hour':<6} {'Departures':<12} {'Arrivals':<10} {'Avg TT (min)':<12} {'Efficiency':<12}")
    print("-" * 60)

    for hour in sorted(hourly_stats.keys()):
        stats = hourly_stats[hour]
        efficiency = stats['arrivals'] / stats['departures'] * 100
        print(f"{hour:02d}:00  {stats['departures']:8,}     {stats['arrivals']:8,}   {stats['avg_travel_time']:8.2f}      {efficiency:6.1f}%")

    # 3. Check if vehicles are getting "stuck" or taking much longer routes
    print(f"\n🚗 DETAILED ANALYSIS:")

    # Compare 22:00 vs 23:00 departures - where do they end up?
    hour_22_departures = df[df['depart_hour'] == 22]
    hour_23_departures = df[df['depart_hour'] == 23]

    print(f"\n22:00 Departures ({len(hour_22_departures):,} trips):")
    arrival_dist_22 = hour_22_departures['arrival_hour'].value_counts().sort_index()
    for arr_hour, count in arrival_dist_22.items():
        pct = count / len(hour_22_departures) * 100
        avg_duration = hour_22_departures[hour_22_departures['arrival_hour'] == arr_hour]['duration_minutes'].mean()
        print(f"  Arrive at {arr_hour:02d}:00: {count:5,} trips ({pct:4.1f}%) - Avg: {avg_duration:5.1f} min")

    print(f"\n23:00 Departures ({len(hour_23_departures):,} trips):")
    arrival_dist_23 = hour_23_departures['arrival_hour'].value_counts().sort_index()
    for arr_hour, count in arrival_dist_23.items():
        pct = count / len(hour_23_departures) * 100
        avg_duration = hour_23_departures[hour_23_departures['arrival_hour'] == arr_hour]['duration_minutes'].mean()
        print(f"  Arrive at {arr_hour:02d}:00: {count:5,} trips ({pct:4.1f}%) - Avg: {avg_duration:5.1f} min")

    # 4. Look for evidence of system breakdown
    print(f"\n🔍 SYSTEM BREAKDOWN INDICATORS:")

    # Check if 23:00 departures are taking unusually long to complete
    long_trips_22 = hour_22_departures[hour_22_departures['duration_minutes'] > 20]
    long_trips_23 = hour_23_departures[hour_23_departures['duration_minutes'] > 20]

    print(f"Trips >20 minutes:")
    print(f"  22:00 departures: {len(long_trips_22):,} ({len(long_trips_22)/len(hour_22_departures)*100:.1f}%)")
    print(f"  23:00 departures: {len(long_trips_23):,} ({len(long_trips_23)/len(hour_23_departures)*100:.1f}%)")

    # 5. Check for "spillover" effects
    print(f"\n🌊 SPILLOVER ANALYSIS:")
    print(f"Are 23:00 departures affected by leftover congestion from earlier?")

    # Look at when 16:00-19:00 rush hour trips actually finish
    evening_rush = df[(df['depart_hour'] >= 16) & (df['depart_hour'] <= 19)]
    late_arrivals = evening_rush[evening_rush['arrival_hour'] >= 22]

    print(f"\nEvening rush trips (16:00-19:59 departures) arriving late:")
    for arr_hour in sorted(late_arrivals['arrival_hour'].unique()):
        if arr_hour >= 22:
            count = len(late_arrivals[late_arrivals['arrival_hour'] == arr_hour])
            avg_duration = late_arrivals[late_arrivals['arrival_hour'] == arr_hour]['duration_minutes'].mean()
            print(f"  Arriving at {arr_hour:02d}:00: {count:,} trips (avg: {avg_duration:.1f} min)")

    # 6. Visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Plot 1: Demand vs Travel Time
    hours = sorted(hourly_stats.keys())
    departures = [hourly_stats[h]['departures'] for h in hours]
    travel_times = [hourly_stats[h]['avg_travel_time'] for h in hours]

    ax1 = axes[0,0]
    ax1_twin = ax1.twinx()

    line1 = ax1.plot(hours, departures, 'bo-', linewidth=3, markersize=8, label='Departures')
    line2 = ax1_twin.plot(hours, travel_times, 'ro-', linewidth=3, markersize=8, label='Avg Travel Time')

    ax1.set_xlabel('Hour of Day')
    ax1.set_ylabel('Number of Departures', color='blue')
    ax1_twin.set_ylabel('Average Travel Time (min)', color='red')
    ax1.set_title('THE PARADOX: Demand ↓ but Travel Time ↑')
    ax1.grid(True, alpha=0.3)

    # Highlight the paradox
    ax1.annotate('Demand drops but\ntravel time spikes!',
                xy=(23, departures[-1]), xytext=(22.5, departures[-1] + 500),
                arrowprops=dict(arrowstyle='->', color='red', lw=2),
                fontsize=12, color='red', weight='bold')

    # Plot 2: Distribution comparison 22:00 vs 23:00
    axes[0,1].hist(hour_22_departures['duration_minutes'], bins=50, alpha=0.6,
                   label='22:00 departures', color='blue', density=True)
    axes[0,1].hist(hour_23_departures['duration_minutes'], bins=50, alpha=0.6,
                   label='23:00 departures', color='red', density=True)
    axes[0,1].set_xlabel('Trip Duration (minutes)')
    axes[0,1].set_ylabel('Density')
    axes[0,1].set_title('Trip Duration Distributions')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)

    # Plot 3: Efficiency over time
    efficiency = [hourly_stats[h]['throughput_ratio'] * 100 for h in hours]
    axes[1,0].plot(hours, efficiency, 'go-', linewidth=3, markersize=8)
    axes[1,0].set_xlabel('Hour of Day')
    axes[1,0].set_ylabel('Throughput Efficiency (%)')
    axes[1,0].set_title('System Efficiency (Arrivals/Departures)')
    axes[1,0].grid(True, alpha=0.3)
    axes[1,0].axhline(y=100, color='red', linestyle='--', alpha=0.5, label='100% (steady state)')
    axes[1,0].legend()

    # Plot 4: Travel time variability
    std_times = [hourly_stats[h]['std_travel_time'] for h in hours]
    axes[1,1].plot(hours, std_times, 'mo-', linewidth=3, markersize=8)
    axes[1,1].set_xlabel('Hour of Day')
    axes[1,1].set_ylabel('Travel Time Std Dev (min)')
    axes[1,1].set_title('Travel Time Variability')
    axes[1,1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('capacity_paradox_analysis.png', dpi=300, bbox_inches='tight')
    print(f"\n🖼️ Analysis plots saved to: capacity_paradox_analysis.png")
    plt.show()

    # 7. Conclusions
    print(f"\n🎯 POSSIBLE EXPLANATIONS:")

    # Calculate key metrics
    demand_change = ((departures[-1] - departures[-2]) / departures[-2]) * 100
    tt_change = ((travel_times[-1] - travel_times[-2]) / travel_times[-2]) * 100

    print(f"1. DEMAND: {demand_change:+.1f}% change from 22:00 to 23:00")
    print(f"2. TRAVEL TIME: {tt_change:+.1f}% change from 22:00 to 23:00")
    print(f"3. This violates normal traffic flow theory!")

    print(f"\nMost likely causes:")
    print(f"  🚧 Infrastructure constraints (lane closures, maintenance)")
    print(f"  🚦 Different traffic signal timing at night")
    print(f"  🛤️  Route restrictions (some roads close at night)")
    print(f"  🔄 Spillover from earlier congestion still clearing")
    print(f"  🎯 Concentrated destinations (everything funnels to fewer locations)")

if __name__ == "__main__":
    investigate_capacity_paradox()