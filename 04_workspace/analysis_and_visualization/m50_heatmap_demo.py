#!/usr/bin/env python3
"""
M50 Traffic Heatmap Demo

Quick demo script to generate a sample M50 traffic congestion heatmap
using the available SUMO simulation data.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from xml.sax.handler import ContentHandler
import xml.sax

class SimpleTrafficReader(ContentHandler):
    """Simple reader for SUMO edge data"""

    def __init__(self):
        self.data = []
        self.current_interval = None

    def startElement(self, name, attrs):
        if name == 'interval':
            self.current_interval = {
                'begin': float(attrs['begin']),
                'end': float(attrs['end'])
            }
        elif name == 'edge' and self.current_interval:
            # Extract key metrics
            edge_data = {
                'edge_id': attrs['id'],
                'time_hours': self.current_interval['begin'] / 3600,
                'density': float(attrs.get('density', 0)),
                'occupancy': float(attrs.get('occupancy', 0)),
                'speed': float(attrs.get('speed', 0)),
                'waitingTime': float(attrs.get('waitingTime', 0))
            }
            self.data.append(edge_data)

def create_demo_heatmap():
    """Create a demo M50 congestion heatmap"""

    # Set up paths
    base_dir = "../ITS/ITSC2020_CAV_impact-master/Motorway/Results/Scenario A"
    data_file = os.path.join(base_dir, "edgedata.out.xml")
    output_dir = "../generated_outputs/m50_demo"

    if not os.path.exists(data_file):
        print(f"❌ Data file not found: {data_file}")
        return False

    print("🚗 Loading M50 traffic data...")

    # Load data
    reader = SimpleTrafficReader()
    xml.sax.parse(data_file, reader)

    df = pd.DataFrame(reader.data)
    print(f"✅ Loaded {len(df)} traffic records")

    # Filter to key motorway segments (top 30 by traffic volume)
    edge_density = df.groupby('edge_id')['density'].mean().nlargest(30)
    df_filtered = df[df['edge_id'].isin(edge_density.index)].copy()

    # Calculate congestion score
    df_filtered['speed_normalized'] = 1 - (df_filtered['speed'] / df_filtered['speed'].max())
    df_filtered['density_normalized'] = df_filtered['density'] / df_filtered['density'].max()
    df_filtered['occupancy_normalized'] = df_filtered['occupancy'] / df_filtered['occupancy'].max()

    df_filtered['congestion_score'] = (
        0.4 * df_filtered['density_normalized'] +
        0.3 * df_filtered['speed_normalized'] +
        0.3 * df_filtered['occupancy_normalized']
    )

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Create heatmap
    print("📊 Generating heatmap...")

    # Pivot data for heatmap
    heatmap_data = df_filtered.pivot_table(
        index='edge_id',
        columns='time_hours',
        values='congestion_score',
        aggfunc='mean',
        fill_value=0
    )

    # Create the visualization
    plt.figure(figsize=(16, 10))

    # Custom colormap: Green (free flow) to Red (congestion)
    colors = ['#2E8B57', '#90EE90', '#FFD700', '#FF8C00', '#FF4500', '#DC143C']
    cmap = mcolors.LinearSegmentedColormap.from_list('traffic', colors, N=100)

    # Create heatmap
    sns.heatmap(heatmap_data,
                cmap=cmap,
                cbar_kws={
                    'label': 'Congestion Level\n(0=Free Flow → 1=Heavy Congestion)',
                    'shrink': 0.8
                },
                xticklabels=[f"{int(h):02d}:00" for h in heatmap_data.columns[::2]],
                yticklabels=[f"Segment {i+1}" for i in range(len(heatmap_data.index))])

    plt.title('M50 Motorway Traffic Congestion Heatmap\n' +
              'Red = Heavy Congestion, Green = Free Flow',
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Time of Day (Hours)', fontsize=12)
    plt.ylabel('M50 Road Segments', fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0, fontsize=10)

    # Add grid for better readability
    plt.grid(True, alpha=0.3, color='white', linewidth=0.5)

    plt.tight_layout()

    # Save heatmap
    output_file = os.path.join(output_dir, 'M50_congestion_heatmap_demo.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"💾 Saved heatmap: {output_file}")

    # Create summary chart
    plt.figure(figsize=(12, 6))

    # Calculate hourly congestion averages
    hourly_congestion = df_filtered.groupby('time_hours')['congestion_score'].mean()

    plt.plot(hourly_congestion.index, hourly_congestion.values,
             linewidth=3, marker='o', markersize=6, color='#DC143C')
    plt.fill_between(hourly_congestion.index, hourly_congestion.values,
                     alpha=0.3, color='#DC143C')

    plt.title('M50 Average Congestion Level Throughout the Day',
              fontsize=14, fontweight='bold')
    plt.xlabel('Time of Day (Hours)', fontsize=12)
    plt.ylabel('Average Congestion Score', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 24)

    # Add peak hours annotation
    peak_hour = hourly_congestion.idxmax()
    peak_value = hourly_congestion.max()
    plt.annotate(f'Peak Congestion\n{peak_hour:.0f}:00 ({peak_value:.2f})',
                xy=(peak_hour, peak_value),
                xytext=(peak_hour + 2, peak_value + 0.1),
                arrowprops=dict(arrowstyle='->', color='red', lw=2),
                fontsize=10, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))

    plt.tight_layout()

    # Save summary chart
    summary_file = os.path.join(output_dir, 'M50_daily_congestion_summary.png')
    plt.savefig(summary_file, dpi=300, bbox_inches='tight')
    print(f"💾 Saved summary: {summary_file}")

    # Generate quick statistics
    stats_file = os.path.join(output_dir, 'M50_congestion_stats.txt')
    with open(stats_file, 'w') as f:
        f.write("M50 TRAFFIC CONGESTION ANALYSIS - DEMO RESULTS\n")
        f.write("="*50 + "\n\n")
        f.write(f"Analysis Period: {df_filtered['time_hours'].min():.1f}h to {df_filtered['time_hours'].max():.1f}h\n")
        f.write(f"Road Segments Analyzed: {len(heatmap_data.index)}\n")
        f.write(f"Average Congestion Score: {df_filtered['congestion_score'].mean():.3f}\n")
        f.write(f"Peak Congestion Time: {peak_hour:.0f}:00\n")
        f.write(f"Peak Congestion Level: {peak_value:.3f}\n\n")

        f.write("TOP 5 MOST CONGESTED SEGMENTS:\n")
        top_segments = df_filtered.groupby('edge_id')['congestion_score'].mean().nlargest(5)
        for i, (segment, score) in enumerate(top_segments.items(), 1):
            f.write(f"{i}. {segment}: {score:.3f}\n")

        f.write("\nCONGESTION LEGEND:\n")
        f.write("0.0-0.2: Free Flow (Green)\n")
        f.write("0.2-0.4: Light Traffic (Yellow-Green)\n")
        f.write("0.4-0.6: Moderate Congestion (Yellow)\n")
        f.write("0.6-0.8: Heavy Congestion (Orange)\n")
        f.write("0.8-1.0: Severe Congestion (Red)\n")

    print(f"💾 Saved statistics: {stats_file}")

    plt.show()  # Display the plots

    return True

def main():
    """Main demo function"""
    print("🚗 M50 Traffic Heatmap Demo")
    print("="*40)

    try:
        # Check if required packages are available
        import numpy, pandas, matplotlib, seaborn
        print("✅ Required packages available")

        if create_demo_heatmap():
            print("\n✅ Demo completed successfully!")
            print("\n📊 Results Summary:")
            print("="*30)
            print("🔴 Red areas: Heavy congestion - avoid these times/segments")
            print("🟡 Yellow areas: Moderate traffic - plan accordingly")
            print("🟢 Green areas: Free flow - optimal travel conditions")
            print("\n📁 Check the generated files in: 04_workspace/generated_outputs/m50_demo/")
            print("  • M50_congestion_heatmap_demo.png - Main heatmap visualization")
            print("  • M50_daily_congestion_summary.png - Daily congestion pattern")
            print("  • M50_congestion_stats.txt - Numerical analysis")

        else:
            print("❌ Demo failed. Please check the data files.")

    except ImportError as e:
        print(f"❌ Missing required package: {e}")
        print("Please install: pip install numpy pandas matplotlib seaborn")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

    return True

if __name__ == "__main__":
    main()