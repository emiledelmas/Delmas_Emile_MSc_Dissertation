#!/usr/bin/env python3
"""
M50 Traffic Heatmap Generator

This script creates a comprehensive heatmap visualization of the M50 motorway
to identify lanes with congestion and traffic patterns using SUMO simulation data.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
import seaborn as sns
from xml.sax.handler import ContentHandler
import xml.sax
from collections import defaultdict
import argparse

# Add SUMO tools to path if available
if 'SUMO_HOME' in os.environ:
    sys.path.append(os.path.join(os.environ['SUMO_HOME'], 'tools'))
    import sumolib
else:
    print("Warning: SUMO_HOME not set. Some features may not work.")
    sumolib = None

class TrafficDataReader(ContentHandler):
    """Reads SUMO edge data XML files and extracts traffic metrics"""

    def __init__(self):
        self.data = []
        self.current_interval = None

    def startElement(self, name, attrs):
        if name == 'interval':
            self.current_interval = {
                'begin': float(attrs['begin']),
                'end': float(attrs['end']),
                'id': attrs['id']
            }
        elif name == 'edge' and self.current_interval:
            edge_data = dict(attrs)
            edge_data['interval_begin'] = self.current_interval['begin']
            edge_data['interval_end'] = self.current_interval['end']

            # Convert numeric fields
            numeric_fields = ['sampledSeconds', 'traveltime', 'overlapTraveltime',
                            'density', 'occupancy', 'waitingTime', 'speed',
                            'departed', 'arrived', 'entered', 'left',
                            'laneChangedFrom', 'laneChangedTo']

            for field in numeric_fields:
                if field in edge_data:
                    try:
                        edge_data[field] = float(edge_data[field])
                    except ValueError:
                        edge_data[field] = 0.0

            self.data.append(edge_data)

class NetworkReader(ContentHandler):
    """Reads SUMO network XML files and extracts road geometry"""

    def __init__(self):
        self.edges = {}
        self.current_edge = None
        self.lanes = {}

    def startElement(self, name, attrs):
        if name == 'edge' and 'id' in attrs:
            self.current_edge = attrs['id']
            self.edges[self.current_edge] = {
                'id': attrs['id'],
                'from': attrs.get('from', ''),
                'to': attrs.get('to', ''),
                'type': attrs.get('type', ''),
                'lanes': []
            }
        elif name == 'lane' and self.current_edge:
            lane_info = {
                'id': attrs['id'],
                'index': int(attrs['index']),
                'speed': float(attrs['speed']),
                'length': float(attrs['length']),
                'shape': attrs.get('shape', ''),
                'allow': attrs.get('allow', ''),
                'disallow': attrs.get('disallow', '')
            }
            self.edges[self.current_edge]['lanes'].append(lane_info)
            self.lanes[attrs['id']] = lane_info

def load_traffic_data(data_file):
    """Load traffic data from SUMO edge data XML file"""
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Traffic data file not found: {data_file}")

    reader = TrafficDataReader()
    xml.sax.parse(data_file, reader)

    df = pd.DataFrame(reader.data)
    print(f"Loaded {len(df)} edge records from {data_file}")
    return df

def load_network_data(network_file):
    """Load network structure from SUMO network XML file"""
    if not os.path.exists(network_file):
        raise FileNotFoundError(f"Network file not found: {network_file}")

    reader = NetworkReader()
    xml.sax.parse(network_file, reader)

    print(f"Loaded {len(reader.edges)} edges and {len(reader.lanes)} lanes from {network_file}")
    return reader.edges, reader.lanes

def analyze_congestion_metrics(df):
    """Analyze various congestion metrics and create composite scores"""

    # Define congestion indicators
    df['congestion_density'] = df['density'].fillna(0)
    df['congestion_occupancy'] = df['occupancy'].fillna(0)
    df['congestion_speed_ratio'] = np.where(df['speed'] > 0,
                                          1 - (df['speed'] / df['speed'].max()),
                                          1.0)
    df['congestion_waiting'] = df['waitingTime'].fillna(0)

    # Normalize metrics to 0-1 scale
    metrics = ['congestion_density', 'congestion_occupancy',
               'congestion_speed_ratio', 'congestion_waiting']

    for metric in metrics:
        if df[metric].max() > 0:
            df[f'{metric}_norm'] = df[metric] / df[metric].max()
        else:
            df[f'{metric}_norm'] = 0

    # Create composite congestion score
    df['congestion_score'] = (
        0.3 * df['congestion_density_norm'] +
        0.3 * df['congestion_occupancy_norm'] +
        0.25 * df['congestion_speed_ratio_norm'] +
        0.15 * df['congestion_waiting_norm']
    )

    return df

def filter_motorway_edges(df, edges):
    """Filter to include only M50 motorway edges"""
    motorway_edges = []

    for edge_id in df['id'].unique():
        if edge_id in edges:
            edge_info = edges[edge_id]
            # Check if it's a motorway type or M50 related
            if ('highway.motorway' in edge_info.get('type', '') or
                'M50' in edge_id or
                any('M50' in lane.get('shape', '') for lane in edge_info.get('lanes', []))):
                motorway_edges.append(edge_id)

    # If we don't find explicit M50 edges, include all motorway-type edges
    if not motorway_edges:
        for edge_id in df['id'].unique():
            if edge_id in edges:
                edge_info = edges[edge_id]
                if 'motorway' in edge_info.get('type', '').lower():
                    motorway_edges.append(edge_id)

    # If still no specific motorway edges, use all main road edges
    if not motorway_edges:
        print("No specific motorway edges found. Using all available edges.")
        motorway_edges = df['id'].unique().tolist()

    filtered_df = df[df['id'].isin(motorway_edges)].copy()
    print(f"Filtered to {len(motorway_edges)} M50/motorway edges")
    return filtered_df

def create_heatmap_visualization(df, output_dir, scenario_name="M50"):
    """Create comprehensive heatmap visualizations"""

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Group data by time intervals
    time_intervals = sorted(df['interval_begin'].unique())

    # Create pivot table for heatmap
    heatmap_data = df.pivot_table(
        index='id',
        columns='interval_begin',
        values='congestion_score',
        aggfunc='mean',
        fill_value=0
    )

    # Create main heatmap
    plt.figure(figsize=(16, 12))

    # Use a custom colormap that emphasizes congestion
    colors = ['#2E8B57', '#FFD700', '#FF8C00', '#FF4500', '#DC143C']  # Green to Red
    n_bins = 100
    cmap = mcolors.LinearSegmentedColormap.from_list('congestion', colors, N=n_bins)

    sns.heatmap(heatmap_data,
                cmap=cmap,
                cbar_kws={'label': 'Congestion Score (0=Free Flow, 1=Heavy Congestion)'},
                xticklabels=[f"{int(t/3600):02d}:{int((t%3600)/60):02d}" for t in time_intervals],
                yticklabels=True)

    plt.title(f'{scenario_name} Traffic Congestion Heatmap\nRed = Heavy Congestion, Green = Free Flow',
              fontsize=16, fontweight='bold')
    plt.xlabel('Time (HH:MM)', fontsize=12)
    plt.ylabel('Road Segments (Edge IDs)', fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    output_file = os.path.join(output_dir, f'{scenario_name}_congestion_heatmap.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved heatmap: {output_file}")
    plt.close()

    # Create summary statistics heatmap
    plt.figure(figsize=(14, 10))

    # Calculate summary statistics by edge
    summary_stats = df.groupby('id').agg({
        'congestion_score': ['mean', 'max'],
        'density': 'mean',
        'speed': 'mean',
        'occupancy': 'mean'
    }).round(3)

    summary_stats.columns = ['Avg_Congestion', 'Max_Congestion', 'Avg_Density', 'Avg_Speed', 'Avg_Occupancy']

    sns.heatmap(summary_stats,
                annot=True,
                fmt='.3f',
                cmap='RdYlGn_r',
                cbar_kws={'label': 'Metric Values'})

    plt.title(f'{scenario_name} Traffic Metrics Summary by Road Segment',
              fontsize=14, fontweight='bold')
    plt.xlabel('Traffic Metrics', fontsize=12)
    plt.ylabel('Road Segments (Edge IDs)', fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    output_file = os.path.join(output_dir, f'{scenario_name}_summary_metrics.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved summary metrics: {output_file}")
    plt.close()

    # Create time-series congestion plot
    plt.figure(figsize=(14, 8))

    # Find top 10 most congested segments
    top_congested = df.groupby('id')['congestion_score'].mean().nlargest(10)

    for edge_id in top_congested.index:
        edge_data = df[df['id'] == edge_id].sort_values('interval_begin')
        plt.plot(edge_data['interval_begin']/3600,
                edge_data['congestion_score'],
                marker='o', linewidth=2, label=f"Edge {edge_id}")

    plt.xlabel('Time (hours)', fontsize=12)
    plt.ylabel('Congestion Score', fontsize=12)
    plt.title(f'{scenario_name} Top 10 Most Congested Segments Over Time',
              fontsize=14, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_file = os.path.join(output_dir, f'{scenario_name}_congestion_timeline.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved timeline plot: {output_file}")
    plt.close()

    return heatmap_data, summary_stats

def generate_congestion_report(df, summary_stats, output_dir, scenario_name):
    """Generate a text report of congestion analysis"""

    report_file = os.path.join(output_dir, f'{scenario_name}_congestion_report.txt')

    with open(report_file, 'w') as f:
        f.write(f"M50 TRAFFIC CONGESTION ANALYSIS REPORT\n")
        f.write(f"Scenario: {scenario_name}\n")
        f.write(f"Generated: {pd.Timestamp.now()}\n")
        f.write("="*60 + "\n\n")

        # Overall statistics
        f.write("OVERALL TRAFFIC STATISTICS:\n")
        f.write(f"Total road segments analyzed: {len(df['id'].unique())}\n")
        f.write(f"Time period: {df['interval_begin'].min()/3600:.1f}h to {df['interval_end'].max()/3600:.1f}h\n")
        f.write(f"Average congestion score: {df['congestion_score'].mean():.3f}\n")
        f.write(f"Maximum congestion score: {df['congestion_score'].max():.3f}\n\n")

        # Top congested segments
        f.write("TOP 10 MOST CONGESTED ROAD SEGMENTS:\n")
        top_congested = summary_stats.nlargest(10, 'Avg_Congestion')
        for i, (edge_id, row) in enumerate(top_congested.iterrows(), 1):
            f.write(f"{i:2d}. Edge {edge_id}: "
                   f"Congestion={row['Avg_Congestion']:.3f}, "
                   f"Density={row['Avg_Density']:.1f}, "
                   f"Speed={row['Avg_Speed']:.1f} km/h\n")

        f.write("\n" + "="*60 + "\n")
        f.write("CONGESTION LEVELS LEGEND:\n")
        f.write("0.0-0.2: Free Flow (Green)\n")
        f.write("0.2-0.4: Light Traffic (Yellow-Green)\n")
        f.write("0.4-0.6: Moderate Congestion (Yellow)\n")
        f.write("0.6-0.8: Heavy Congestion (Orange)\n")
        f.write("0.8-1.0: Severe Congestion (Red)\n")

    print(f"Saved report: {report_file}")

def main():
    """Main function to process M50 traffic data and generate heatmaps"""

    parser = argparse.ArgumentParser(description='Generate M50 traffic congestion heatmap')
    parser.add_argument('--scenario', '-s', default='Scenario A',
                       help='Scenario name (default: Scenario A)')
    parser.add_argument('--output-dir', '-o',
                       default='../generated_outputs/m50_heatmaps',
                       help='Output directory for heatmaps')

    args = parser.parse_args()

    # Define file paths
    base_dir = "../ITS/ITSC2020_CAV_impact-master/Motorway/Results"
    scenario_dir = os.path.join(base_dir, args.scenario)

    data_file = os.path.join(scenario_dir, "edgedata.out.xml")
    network_file = os.path.join(scenario_dir, "M50network.net.xml")

    print(f"Processing M50 traffic data for {args.scenario}")
    print(f"Data file: {data_file}")
    print(f"Network file: {network_file}")

    try:
        # Load data
        print("\n1. Loading traffic data...")
        df = load_traffic_data(data_file)

        print("\n2. Loading network structure...")
        edges, lanes = load_network_data(network_file)

        print("\n3. Filtering M50 motorway segments...")
        df = filter_motorway_edges(df, edges)

        print("\n4. Analyzing congestion metrics...")
        df = analyze_congestion_metrics(df)

        print("\n5. Creating heatmap visualizations...")
        heatmap_data, summary_stats = create_heatmap_visualization(
            df, args.output_dir, args.scenario.replace(' ', '_'))

        print("\n6. Generating congestion report...")
        generate_congestion_report(df, summary_stats, args.output_dir,
                                 args.scenario.replace(' ', '_'))

        print(f"\n✅ M50 heatmap analysis complete!")
        print(f"Output directory: {args.output_dir}")
        print(f"Files generated:")
        print(f"  - {args.scenario.replace(' ', '_')}_congestion_heatmap.png")
        print(f"  - {args.scenario.replace(' ', '_')}_summary_metrics.png")
        print(f"  - {args.scenario.replace(' ', '_')}_congestion_timeline.png")
        print(f"  - {args.scenario.replace(' ', '_')}_congestion_report.txt")

    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())