#!/usr/bin/env python3
"""
M50 Geographical Traffic Heatmap Generator

This script creates geographical visualizations of the M50 motorway
showing traffic congestion overlaid on the actual road network geometry.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
from matplotlib.collections import LineCollection
import seaborn as sns
from xml.sax.handler import ContentHandler
import xml.sax
from collections import defaultdict
import argparse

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
        if name == 'edge' and 'id' in attrs and not attrs['id'].startswith(':'):
            self.current_edge = attrs['id']
            self.edges[self.current_edge] = {
                'id': attrs['id'],
                'from': attrs.get('from', ''),
                'to': attrs.get('to', ''),
                'type': attrs.get('type', ''),
                'name': attrs.get('name', ''),
                'shape': attrs.get('shape', ''),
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

def parse_shape_coordinates(shape_string):
    """Parse SUMO shape coordinates into list of (x, y) tuples"""
    if not shape_string:
        return []

    coordinates = []
    points = shape_string.strip().split(' ')
    for point in points:
        if ',' in point:
            try:
                x, y = point.split(',')
                coordinates.append((float(x), float(y)))
            except ValueError:
                continue
    return coordinates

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
                'Western Parkway Motorway' in edge_info.get('name', '') or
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

def create_geographical_heatmap(df, edges, output_dir, scenario_name="M50", time_slice=None):
    """Create geographical visualization of traffic congestion"""

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # If time_slice is specified, filter to that time
    if time_slice is not None:
        df_time = df[df['interval_begin'] == time_slice].copy()
        time_label = f"at {int(time_slice/3600):02d}:{int((time_slice%3600)/60):02d}"
    else:
        # Use average congestion across all time periods
        df_time = df.groupby('id').agg({
            'congestion_score': 'mean',
            'density': 'mean',
            'speed': 'mean',
            'occupancy': 'mean'
        }).reset_index()
        time_label = "Average"

    # Create the plot
    fig, ax = plt.subplots(figsize=(16, 12))

    # Custom colormap for congestion (green to red)
    colors = ['#2E8B57', '#90EE90', '#FFD700', '#FF8C00', '#FF4500', '#DC143C']
    n_bins = 100
    cmap = mcolors.LinearSegmentedColormap.from_list('congestion', colors, N=n_bins)

    # Store all coordinates for setting plot bounds
    all_x, all_y = [], []
    line_segments = []
    congestion_values = []

    # Process each edge
    for _, row in df_time.iterrows():
        edge_id = row['id']
        congestion = row['congestion_score']

        if edge_id not in edges:
            continue

        edge_info = edges[edge_id]

        # Get coordinates from edge shape or first lane
        coordinates = []
        if edge_info['shape']:
            coordinates = parse_shape_coordinates(edge_info['shape'])
        elif edge_info['lanes']:
            # Use the shape from the first lane
            first_lane = edge_info['lanes'][0]
            if first_lane['shape']:
                coordinates = parse_shape_coordinates(first_lane['shape'])

        if len(coordinates) < 2:
            continue

        # Add coordinates to bounds calculation
        for x, y in coordinates:
            all_x.append(x)
            all_y.append(y)

        # Create line segments for this edge
        for i in range(len(coordinates) - 1):
            line_segments.append([coordinates[i], coordinates[i+1]])
            congestion_values.append(congestion)

    if not line_segments:
        print("No road segments found with valid coordinates")
        return None

    # Create line collection for all road segments
    lc = LineCollection(line_segments, linewidths=6, cmap=cmap, alpha=0.8)
    lc.set_array(np.array(congestion_values))
    lc.set_clim(0, 1)  # Set color limits from 0 to 1

    # Add to plot
    line = ax.add_collection(lc)

    # Set plot bounds with some padding
    margin = 200  # meters
    ax.set_xlim(min(all_x) - margin, max(all_x) + margin)
    ax.set_ylim(min(all_y) - margin, max(all_y) + margin)
    ax.set_aspect('equal')

    # Add colorbar
    cbar = plt.colorbar(line, ax=ax, shrink=0.8)
    cbar.set_label('Congestion Score\n(0=Free Flow, 1=Heavy Congestion)', fontsize=12)

    # Customize plot
    ax.set_title(f'{scenario_name} M50 Traffic Congestion Map\n{time_label}',
                fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('X Coordinate (meters)', fontsize=12)
    ax.set_ylabel('Y Coordinate (meters)', fontsize=12)
    ax.grid(True, alpha=0.3)

    # Add legend
    legend_elements = [
        plt.Line2D([0], [0], color='#2E8B57', lw=4, label='Free Flow'),
        plt.Line2D([0], [0], color='#FFD700', lw=4, label='Moderate Traffic'),
        plt.Line2D([0], [0], color='#FF4500', lw=4, label='Heavy Congestion'),
        plt.Line2D([0], [0], color='#DC143C', lw=4, label='Severe Congestion')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

    # Save the plot
    if time_slice is not None:
        output_file = os.path.join(output_dir, f'{scenario_name}_geographical_heatmap_{int(time_slice/3600):02d}h{int((time_slice%3600)/60):02d}m.png')
    else:
        output_file = os.path.join(output_dir, f'{scenario_name}_geographical_heatmap_average.png')

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved geographical heatmap: {output_file}")
    plt.close()

    return output_file

def create_animated_heatmap(df, edges, output_dir, scenario_name="M50"):
    """Create multiple time-slice geographical heatmaps"""

    time_intervals = sorted(df['interval_begin'].unique())
    output_files = []

    print(f"Creating geographical heatmaps for {len(time_intervals)} time intervals...")

    # Create average heatmap
    avg_file = create_geographical_heatmap(df, edges, output_dir, scenario_name, None)
    if avg_file:
        output_files.append(avg_file)

    # Create heatmaps for key time periods (every hour)
    hourly_intervals = [t for t in time_intervals if t % 3600 == 0]

    for time_interval in hourly_intervals[:12]:  # Limit to first 12 hours
        output_file = create_geographical_heatmap(df, edges, output_dir, scenario_name, time_interval)
        if output_file:
            output_files.append(output_file)

    return output_files

def create_congestion_hotspots_map(df, edges, output_dir, scenario_name="M50"):
    """Create a map highlighting the most congested road segments"""

    # Calculate average congestion per edge
    avg_congestion = df.groupby('id')['congestion_score'].mean().sort_values(ascending=False)
    top_congested = avg_congestion.head(20)  # Top 20 most congested segments

    # Create the plot
    fig, ax = plt.subplots(figsize=(16, 12))

    # Store all coordinates
    all_x, all_y = [], []

    # First, draw all edges in light gray
    for edge_id in df['id'].unique():
        if edge_id not in edges:
            continue

        edge_info = edges[edge_id]
        coordinates = []
        if edge_info['shape']:
            coordinates = parse_shape_coordinates(edge_info['shape'])
        elif edge_info['lanes']:
            first_lane = edge_info['lanes'][0]
            if first_lane['shape']:
                coordinates = parse_shape_coordinates(first_lane['shape'])

        if len(coordinates) < 2:
            continue

        for x, y in coordinates:
            all_x.append(x)
            all_y.append(y)

        # Draw background roads
        x_coords = [coord[0] for coord in coordinates]
        y_coords = [coord[1] for coord in coordinates]
        ax.plot(x_coords, y_coords, color='lightgray', linewidth=2, alpha=0.5)

    # Then highlight the most congested segments
    colors = plt.cm.Reds(np.linspace(0.3, 1.0, len(top_congested)))

    for i, (edge_id, congestion) in enumerate(top_congested.items()):
        if edge_id not in edges:
            continue

        edge_info = edges[edge_id]
        coordinates = []
        if edge_info['shape']:
            coordinates = parse_shape_coordinates(edge_info['shape'])
        elif edge_info['lanes']:
            first_lane = edge_info['lanes'][0]
            if first_lane['shape']:
                coordinates = parse_shape_coordinates(first_lane['shape'])

        if len(coordinates) < 2:
            continue

        x_coords = [coord[0] for coord in coordinates]
        y_coords = [coord[1] for coord in coordinates]

        # Draw congested segment
        ax.plot(x_coords, y_coords, color=colors[i], linewidth=8, alpha=0.8,
                label=f'Edge {edge_id}: {congestion:.3f}' if i < 5 else "")

    # Set plot bounds
    margin = 200
    ax.set_xlim(min(all_x) - margin, max(all_x) + margin)
    ax.set_ylim(min(all_y) - margin, max(all_y) + margin)
    ax.set_aspect('equal')

    # Customize plot
    ax.set_title(f'{scenario_name} M50 Congestion Hotspots\nTop 20 Most Congested Road Segments',
                fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('X Coordinate (meters)', fontsize=12)
    ax.set_ylabel('Y Coordinate (meters)', fontsize=12)
    ax.grid(True, alpha=0.3)

    # Add legend for top 5
    if len(top_congested) >= 5:
        ax.legend(loc='upper right', fontsize=8, title='Top 5 Congested Segments')

    # Save the plot
    output_file = os.path.join(output_dir, f'{scenario_name}_congestion_hotspots.png')
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved hotspots map: {output_file}")
    plt.close()

    return output_file

def main():
    """Main function to process M50 traffic data and generate geographical heatmaps"""

    parser = argparse.ArgumentParser(description='Generate M50 geographical traffic congestion heatmap')
    parser.add_argument('--scenario', '-s', default='Scenario A',
                       help='Scenario name (default: Scenario A)')
    parser.add_argument('--output-dir', '-o',
                       default='../generated_outputs/m50_geographical_heatmaps',
                       help='Output directory for heatmaps')
    parser.add_argument('--time-slice', '-t', type=float, default=None,
                       help='Specific time slice in seconds (e.g., 7200 for 2 hours)')

    args = parser.parse_args()

    # Define file paths
    base_dir = "../ITS/ITSC2020_CAV_impact-master/Motorway/Results"
    scenario_dir = os.path.join(base_dir, args.scenario)

    data_file = os.path.join(scenario_dir, "edgedata.out.xml")
    network_file = os.path.join(scenario_dir, "M50network.net.xml")

    print(f"Processing M50 geographical traffic data for {args.scenario}")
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

        print("\n5. Creating geographical heatmap visualizations...")
        scenario_clean = args.scenario.replace(' ', '_')

        if args.time_slice is not None:
            # Create single time slice heatmap
            create_geographical_heatmap(df, edges, args.output_dir, scenario_clean, args.time_slice)
        else:
            # Create multiple heatmaps
            output_files = create_animated_heatmap(df, edges, args.output_dir, scenario_clean)

            print("\n6. Creating congestion hotspots map...")
            hotspots_file = create_congestion_hotspots_map(df, edges, args.output_dir, scenario_clean)
            if hotspots_file:
                output_files.append(hotspots_file)

        print(f"\n✅ M50 geographical heatmap analysis complete!")
        print(f"Output directory: {args.output_dir}")
        print(f"Generated geographical visualizations showing traffic congestion on actual road network")

    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())