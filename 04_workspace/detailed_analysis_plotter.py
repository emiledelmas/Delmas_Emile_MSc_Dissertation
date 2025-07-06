#!/usr/bin/env python3
"""
Detailed Analysis Plotter

This script generates advanced plots for in-depth simulation analysis,
including speed, queue, and travel time distribution plots.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from typing import Dict, List

def plot_average_speed_comparison(baseline_speeds: Dict, agent_speeds: Dict, output_file: str):
    """Generate a plot comparing the average vehicle speed across all edges."""
    plt.style.use('ggplot')
    fig, ax = plt.subplots(figsize=(15, 7))

    def get_avg_speed_over_time(speed_data):
        # Aggregate speeds from all edges at each timestep
        all_speeds = {}
        for edge_id, speeds in speed_data.items():
            for time, speed in speeds:
                if time not in all_speeds:
                    all_speeds[time] = []
                all_speeds[time].append(speed)
        
        if not all_speeds:
            return [], []

        # Average the speeds at each timestep
        avg_speeds = {time: np.mean(vals) for time, vals in all_speeds.items()}
        sorted_times = sorted(avg_speeds.keys())
        return [avg_speeds[t] for t in sorted_times], sorted_times

    if baseline_speeds:
        baseline_avg_speeds, baseline_times = get_avg_speed_over_time(baseline_speeds)
        if baseline_times:
            ax.plot(baseline_times, baseline_avg_speeds, label='Baseline', color='#d62728', alpha=0.8)
    
    if agent_speeds:
        agent_avg_speeds, agent_times = get_avg_speed_over_time(agent_speeds)
        if agent_times:
            ax.plot(agent_times, agent_avg_speeds, label='Agent', color='#2ca02c', alpha=0.8)

    ax.set_title('24-Hour Average Vehicle Speed: Baseline vs. Agent', fontsize=16, fontweight='bold')
    ax.set_xlabel('Time of Day (seconds)')
    ax.set_ylabel('Average Speed (m/s)')
    ax.legend()
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"   ✅ Average speed plot saved to {output_file}")

def plot_queue_length_comparison(baseline_queues: Dict, agent_queues: Dict, output_file: str):
    """Generate a plot comparing the total queue length over time."""
    plt.style.use('ggplot')
    fig, ax = plt.subplots(figsize=(15, 7))

    def get_total_queue_over_time(queue_data):
        total_queues = {}
        for lane_id, queues in queue_data.items():
            for time, q_len in queues:
                if time not in total_queues:
                    total_queues[time] = 0
                total_queues[time] += q_len
        
        if not total_queues:
            return [], []
            
        sorted_times = sorted(total_queues.keys())
        return [total_queues[t] for t in sorted_times], sorted_times

    if baseline_queues:
        baseline_total_queues, baseline_times = get_total_queue_over_time(baseline_queues)
        if baseline_times:
            ax.plot(baseline_times, baseline_total_queues, label='Baseline', color='#d62728', alpha=0.8)

    if agent_queues:
        agent_total_queues, agent_times = get_total_queue_over_time(agent_queues)
        if agent_times:
            ax.plot(agent_times, agent_total_queues, label='Agent', color='#2ca02c', alpha=0.8)

    ax.set_title('24-Hour Total Queue Length: Baseline vs. Agent', fontsize=16, fontweight='bold')
    ax.set_xlabel('Time of Day (seconds)')
    ax.set_ylabel('Total Queue Length (meters)')
    ax.legend()
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"   ✅ Queue length plot saved to {output_file}")

def plot_travel_time_distribution(baseline_travel_times: List[float], agent_travel_times: List[float], output_file: str):
    """Generate a violin plot comparing the distribution of travel times."""
    plt.style.use('ggplot')
    fig, ax = plt.subplots(figsize=(10, 7))

    data = {
        'Baseline': baseline_travel_times,
        'Agent': agent_travel_times
    }
    
    sns.violinplot(data=pd.DataFrame(dict([(k,pd.Series(v)) for k,v in data.items()])), ax=ax)
    
    p95_baseline = np.percentile(baseline_travel_times, 95) if baseline_travel_times else 0
    p95_agent = np.percentile(agent_travel_times, 95) if agent_travel_times else 0

    ax.set_title('Travel Time Distribution: Baseline vs. Agent', fontsize=16, fontweight='bold')
    ax.set_ylabel('Travel Time (seconds)')
    ax.text(0.1, 0.9, f"95th Percentile (Baseline): {p95_baseline:.2f}s", transform=ax.transAxes)
    ax.text(0.1, 0.85, f"95th Percentile (Agent): {p95_agent:.2f}s", transform=ax.transAxes)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"   ✅ Travel time distribution plot saved to {output_file}")
