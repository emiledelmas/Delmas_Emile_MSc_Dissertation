#!/usr/bin/env python3
"""
Enhanced demand analysis script with checkpointing and existing data analysis capabilities.
Can analyze existing SUMO output files or run simulation with checkpoints.
"""

import sys
import os
sys.path.append(os.getcwd())

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import xml.etree.ElementTree as ET
# Removed sumo_env import to avoid gymnasium dependency
import argparse
import pickle
import json
from datetime import datetime, timedelta
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter

class DemandAnalyzer:
    def __init__(self, workspace_root=None):
        self.workspace_root = workspace_root or os.getcwd()
        self.sumo_cfg_file = os.path.join(self.workspace_root, "ITS", "workspace", "M50_simulation.sumo.cfg")
        self.output_dir = os.path.join(self.workspace_root, "ITS", "workspace", "output")

    def analyze_existing_tripinfo(self, tripinfo_file=None):
        """
        Analyze existing tripinfo.out.xml file to extract both demand
        and travel time patterns. This is much faster than re-running the simulation.

        Returns:
            pd.DataFrame: A DataFrame with columns ['depart_time', 'arrival_time', 'duration']
                          or None if the file cannot be processed.
        """
        if tripinfo_file is None:
            tripinfo_file = os.path.join(self.output_dir, "tripinfo.out.xml")

        if not os.path.exists(tripinfo_file):
            print(f"❌ Tripinfo file not found: {tripinfo_file}")
            return None

        print(f"📊 Analyzing existing tripinfo data for demand and travel times: {tripinfo_file}")

        try:
            trips_data = []
            trip_count = 0
            for _, elem in ET.iterparse(tripinfo_file, events=('end',)):
                if elem.tag == 'tripinfo':
                    depart_time = float(elem.get('depart'))
                    arrival_time = float(elem.get('arrival'))
                    duration = float(elem.get('duration'))

                    if arrival_time > 0: # Only consider completed trips
                        trips_data.append({
                            "depart_time": depart_time,
                            "arrival_time": arrival_time,
                            "duration": duration
                        })

                    trip_count += 1
                    elem.clear()

                    if trip_count % 10000 == 0:
                        print(f"   Processed {trip_count} trips...")

            if not trips_data:
                print("   ⚠️ No completed trips found in the tripinfo file.")
                return None

            print(f"   ✅ Analyzed {len(trips_data)} completed trips out of {trip_count} total.")

            df = pd.DataFrame(trips_data)
            df = df.sort_values(by='depart_time').reset_index(drop=True)
            return df

        except Exception as e:
            print(f"❌ Error analyzing tripinfo: {e}")
            import traceback
            traceback.print_exc()
            return None

    def analyze_peak_hours(self, trip_df):
        """
        Analyze and identify peak and off-peak periods from trip data.
        """
        if trip_df is None or trip_df.empty:
            return None

        # Analyze demand
        trip_df['depart_hour'] = (trip_df['depart_time'] // 3600).astype(int)
        hourly_demand = trip_df.groupby('depart_hour').size().to_dict()

        # Find peak demand hours
        sorted_demand = sorted(hourly_demand.items(), key=lambda x: x[1], reverse=True)
        peak_demand_hours = sorted_demand[:3]

        # Analyze travel time
        trip_df['arrival_hour'] = (trip_df['arrival_time'] // 3600).astype(int)
        hourly_avg_travel_time = trip_df.groupby('arrival_hour')['duration'].mean().to_dict()

        sorted_travel_time = sorted(hourly_avg_travel_time.items(), key=lambda x: x[1], reverse=True)
        peak_travel_time_hours = sorted_travel_time[:3]

        analysis = {
            'hourly_demand': hourly_demand,
            'peak_demand_hours': peak_demand_hours,
            'hourly_avg_travel_time': hourly_avg_travel_time,
            'peak_travel_time_hours': peak_travel_time_hours,
            'total_vehicles': len(trip_df),
            'avg_travel_time': trip_df['duration'].mean(),
            'median_travel_time': trip_df['duration'].median(),
            'std_travel_time': trip_df['duration'].std()
        }

        return analysis

    def plot_demand_and_travel_time(self, trip_df, output_filename="demand_and_travel_time_plot.png",
                                  title_suffix=""):
        """
        Create comprehensive visualization of demand and travel time with proper time formatting.
        """
        if trip_df is None or trip_df.empty:
            print("⚠️ No trip data to plot.")
            return

        # --- Data Preparation ---
        # 1. Demand data (vehicles per minute)
        demand_bins = np.arange(0, trip_df['depart_time'].max() + 60, 60)
        demand_counts, _ = np.histogram(trip_df['depart_time'], bins=demand_bins)
        demand_times_min = demand_bins[:-1] / 60

        # 2. Travel time data (mean and median travel time per 5-minute window)
        tt_bins = np.arange(0, trip_df['arrival_time'].max() + 300, 300)
        trip_df['arrival_bin'] = pd.cut(trip_df['arrival_time'], bins=tt_bins, labels=tt_bins[:-1], right=False)
        avg_tt_per_bin = trip_df.groupby('arrival_bin')['duration'].mean()
        median_tt_per_bin = trip_df.groupby('arrival_bin')['duration'].median()

        # --- Helper function for time formatting ---
        def format_time_axis(ax, max_time_hours):
            """Format x-axis to show time in HH:MM format"""
            # Create time ticks every hour
            hour_ticks = np.arange(0, max_time_hours + 1, 1)
            time_labels = [f"{int(h):02d}:00" for h in hour_ticks]

            ax.set_xticks(hour_ticks)
            ax.set_xticklabels(time_labels)
            ax.set_xlim(0, max_time_hours)

        # Calculate the maximum time for consistent axis formatting
        max_time_hours = max(trip_df['depart_time'].max(), trip_df['arrival_time'].max()) / 3600

        # --- Plotting ---
        fig, axes = plt.subplots(3, 1, figsize=(15, 18))

        # Plot 1: Departures per Minute (Demand)
        axes[0].plot(demand_times_min / 60, demand_counts, linewidth=1.5, color='royalblue', label='Departures per Minute')
        axes[0].set_title(f'Traffic Demand Over Time{title_suffix}')
        axes[0].set_xlabel('Time of Day')
        axes[0].set_ylabel('Vehicles per Minute')
        axes[0].grid(True, which='both', linestyle='--', linewidth=0.5)
        axes[0].legend()
        format_time_axis(axes[0], max_time_hours)

        # Plot 2: Mean and Median Travel Time
        ax2 = axes[1]
        ax2.plot(avg_tt_per_bin.index.astype(float) / 3600, avg_tt_per_bin.values / 60,
                color='crimson', marker='.', linestyle='-', linewidth=2, label='Mean Travel Time (5-min windows)')
        ax2.plot(median_tt_per_bin.index.astype(float) / 3600, median_tt_per_bin.values / 60,
                color='darkblue', marker='o', linestyle='--', linewidth=2, markersize=3, label='Median Travel Time (5-min windows)')
        ax2.set_title(f'Travel Time Over Time{title_suffix}')
        ax2.set_xlabel('Time of Day')
        ax2.set_ylabel('Travel Time (minutes)')
        ax2.grid(True, which='both', linestyle='--', linewidth=0.5)
        ax2.legend()
        format_time_axis(ax2, max_time_hours)

        # Add a secondary axis for cumulative vehicles
        ax2b = ax2.twinx()
        cumulative_vehicles = np.arange(1, len(trip_df) + 1)
        ax2b.plot(trip_df['arrival_time'] / 3600, cumulative_vehicles, color='darkorange', linestyle='--', alpha=0.6, label='Cumulative Arrived Vehicles')
        ax2b.set_ylabel('Total Arrived Vehicles')
        ax2b.legend(loc='lower right')

        # Plot 3: Box plots of Trip Duration by Departure Hour
        ax3 = axes[2]

        # Group trips by departure hour for box plots
        trip_df['depart_hour'] = (trip_df['depart_time'] // 3600).astype(int)

        # Create box plot data - only include hours that have trips
        hours_with_data = sorted(trip_df['depart_hour'].unique())
        box_data = []
        box_labels = []

        for hour in hours_with_data:
            hour_trips = trip_df[trip_df['depart_hour'] == hour]['duration'] / 60  # Convert to minutes
            if len(hour_trips) >= 5:  # Only include hours with at least 5 trips for meaningful statistics
                box_data.append(hour_trips.values)
                box_labels.append(f"{hour:02d}:00")

        if box_data:
            # Create box plots
            bp = ax3.boxplot(box_data, labels=box_labels, patch_artist=True,
                           showfliers=True, flierprops={'markersize': 3, 'alpha': 0.6})

            # Color the boxes based on median travel time (blue=fast, red=slow)
            medians = [np.median(data) for data in box_data]
            max_median = max(medians)
            min_median = min(medians)

            for patch, median in zip(bp['boxes'], medians):
                # Normalize median to [0,1] and map to color
                if max_median > min_median:
                    normalized = (median - min_median) / (max_median - min_median)
                else:
                    normalized = 0
                # Blue (fast) to Red (slow)
                color = plt.cm.RdYlBu_r(normalized)
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

        ax3.set_title('Trip Duration Distribution by Departure Hour')
        ax3.set_xlabel('Departure Time of Day')
        ax3.set_ylabel('Trip Duration (minutes)')
        ax3.grid(True, which='both', linestyle='--', linewidth=0.5, axis='y')

        # Rotate x-axis labels for better readability
        ax3.tick_params(axis='x', rotation=45)

        plt.tight_layout(rect=[0, 0, 1, 0.97])
        fig.suptitle('Comprehensive Traffic Analysis', fontsize=20, weight='bold')
        plt.savefig(output_filename, dpi=300, bbox_inches='tight')
        print(f"🖼️ Enhanced plot saved: {output_filename}")
        plt.show()

        # --- Print Analysis Summary ---
        analysis = self.analyze_peak_hours(trip_df)
        if analysis:
            print("\n" + "="*25 + " ANALYSIS SUMMARY " + "="*25)
            print(f"Total Completed Trips: {analysis['total_vehicles']:,}")
            print(f"Overall Avg. Travel Time: {analysis['avg_travel_time']/60:.2f} minutes")
            print(f"Median Travel Time: {analysis['median_travel_time']/60:.2f} minutes")
            print("\n--- Peak Demand Hours (by vehicle count) ---")
            for i, (hour, count) in enumerate(analysis['peak_demand_hours'], 1):
                print(f"  {i}. Hour {hour:02d}:00 : {count:,} vehicles departing")

            print("\n--- Peak Congestion Hours (by avg. travel time) ---")
            for i, (hour, duration) in enumerate(analysis['peak_travel_time_hours'], 1):
                 print(f"  {i}. Hour {hour:02d}:00 : {duration/60:.2f} min avg. travel time")
            print("="*70)

def main():
    parser = argparse.ArgumentParser(description="Enhanced demand analysis with checkpointing")
    parser.add_argument("--mode", choices=['existing', 'quick', 'full', 'resume'],
                       default='existing', help="Analysis mode")
    parser.add_argument("--duration", type=int, default=86400,
                       help="Simulation duration in seconds")
    parser.add_argument("--checkpoint", type=str,
                       help="Checkpoint file to resume from")
    parser.add_argument("--quick-hours", type=int, default=6,
                       help="Hours for quick analysis mode")
    parser.add_argument("--output", type=str, default="enhanced_demand_analysis.png",
                       help="Output filename")

    args = parser.parse_args()

    print("🔍 Enhanced Demand Analysis")
    print("=" * 50)

    analyzer = DemandAnalyzer()

    if args.mode == 'existing':
        print("📊 Analyzing existing tripinfo data...")
        trip_df = analyzer.analyze_existing_tripinfo()
        if trip_df is not None and not trip_df.empty:
            analyzer.plot_demand_and_travel_time(trip_df, args.output, " (from existing data)")
        else:
            print("❌ No valid trip data found. Try running a simulation with --mode quick.")

if __name__ == "__main__":
    main()