#!/usr/bin/env python3
"""
Plot Analysis from Simulation Data

This script loads simulation data from a CSV file and generates analysis plots.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from datetime import datetime
from typing import Tuple
from typing import Tuple


def calculate_revenue(departures: np.ndarray, pricing: np.ndarray) -> Tuple[float, np.ndarray]:
    """Calculate revenue from departures and pricing.
    Each vehicle pays only one toll per trip: revenue per slot = departures * avg_price_per_slot."""
    # Average price per slot (across all roads)
    avg_price_per_slot = np.mean(pricing, axis=1)
    revenue_per_slot = departures * avg_price_per_slot
    total_revenue = np.sum(revenue_per_slot)
    return total_revenue, revenue_per_slot


def create_comprehensive_analysis_plot(
    baseline_departures: np.ndarray,
    agent_departures: np.ndarray,
    baseline_pricing: np.ndarray,
    agent_revenue_per_slot: np.ndarray,
    agent_toll_profile: np.ndarray,
    output_file: str
):
    """Create comprehensive analysis plot with all requested metrics."""

    # Set up the plot style
    plt.style.use('ggplot')
    fig = plt.figure(figsize=(20, 16))

    # Create a complex grid layout
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1], width_ratios=[1, 1, 1])

    # Time axis should be dynamically sized based on the data length
    num_slots = len(baseline_departures)
    time_hours = np.arange(num_slots) * 0.25
    
    # Dynamic ticks based on number of slots
    if num_slots > 48: # More than 12 hours
        tick_interval = 16 # Every 4 hours
    else: # Less than 12 hours
        tick_interval = 4 # Every hour

    time_labels = [f"{int(h):02d}:{int((h % 1) * 60):02d}" for h in time_hours[::tick_interval]]
    tick_positions = np.arange(0, num_slots, tick_interval)

    # Color scheme
    baseline_color = '#d62728'  # Red
    agent_color = '#2ca02c'     # Green

    # 1. DEPARTURES COMPARISON (Top Left)
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(time_hours, baseline_departures, color=baseline_color, linewidth=2.5,
             label='Baseline', alpha=0.8)
    ax1.plot(time_hours, agent_departures, color=agent_color, linewidth=2.5,
             label='Agent (Optimized)', alpha=0.8)
    ax1.fill_between(time_hours, baseline_departures, alpha=0.3, color=baseline_color)
    ax1.fill_between(time_hours, agent_departures, alpha=0.3, color=agent_color)
    ax1.set_title('24-Hour Traffic Flow: Baseline vs Agent', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Time of Day')
    ax1.set_ylabel('Vehicles per 15-min slot')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels(time_labels)

    # Add improvement percentages
    total_baseline = np.sum(baseline_departures)
    total_agent = np.sum(agent_departures)
    improvement_pct = ((total_agent - total_baseline) / total_baseline) * 100
    ax1.text(0.02, 0.98, f'Total Vehicles: {total_agent:,.0f} vs {total_baseline:,.0f}\n'
                         f'Improvement: {improvement_pct:+.1f}%',
             transform=ax1.transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # 2. PERFORMANCE METRICS (Top Right)
    ax2 = fig.add_subplot(gs[0, 2])

    # Calculate metrics
    baseline_variance = np.var(baseline_departures)
    agent_variance = np.var(agent_departures)
    variance_improvement = ((baseline_variance - agent_variance) / baseline_variance) * 100

    baseline_peak = np.max(baseline_departures)
    agent_peak = np.max(agent_departures)
    peak_reduction = ((baseline_peak - agent_peak) / baseline_peak) * 100

    baseline_std = np.std(baseline_departures)
    agent_std = np.std(agent_departures)
    std_improvement = ((baseline_std - agent_std) / baseline_std) * 100

    # Coefficient of variation
    baseline_cv = baseline_std / np.mean(baseline_departures) if np.mean(baseline_departures) > 0 else 0
    agent_cv = agent_std / np.mean(agent_departures) if np.mean(agent_departures) > 0 else 0
    cv_improvement = ((baseline_cv - agent_cv) / baseline_cv) * 100 if baseline_cv > 0 else 0

    metrics = ['Variance\nReduction', 'Peak\nReduction', 'Std Dev\nReduction', 'CV\nImprovement']
    values = [variance_improvement, peak_reduction, std_improvement, cv_improvement]
    colors = [agent_color if v > 0 else baseline_color for v in values]

    bars = ax2.bar(metrics, values, color=colors, alpha=0.7, edgecolor='black', linewidth=1)
    ax2.set_title('Traffic Smoothing Metrics (%)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Improvement (%)')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)

    # Add value labels on bars
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + (1 if height > 0 else -3),
                f'{value:.1f}%', ha='center', va='bottom' if height > 0 else 'top', fontweight='bold')

    # 3. REVENUE COMPARISON (Second Row Left)
    ax3 = fig.add_subplot(gs[1, :2])

    baseline_total_revenue, baseline_revenue_per_slot = calculate_revenue(baseline_departures, baseline_pricing)
    agent_total_revenue = np.sum(agent_revenue_per_slot)

    ax3.plot(time_hours, baseline_revenue_per_slot, color=baseline_color, linewidth=2.5,
             label='Baseline Revenue', alpha=0.8)
    ax3.plot(time_hours, agent_revenue_per_slot, color=agent_color, linewidth=2.5,
             label='Agent Revenue', alpha=0.8)
    ax3.fill_between(time_hours, baseline_revenue_per_slot, alpha=0.3, color=baseline_color)
    ax3.fill_between(time_hours, agent_revenue_per_slot, alpha=0.3, color=agent_color)

    ax3.set_title('Revenue Comparison (€ per 15-min slot)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Time of Day')
    ax3.set_ylabel('Revenue (€)')
    ax3.legend(fontsize=11)
    ax3.grid(True, alpha=0.3)
    ax3.set_xticks(tick_positions)
    ax3.set_xticklabels(time_labels)

    # Add total revenue comparison
    revenue_improvement = ((agent_total_revenue - baseline_total_revenue) / baseline_total_revenue) * 100
    ax3.text(0.02, 0.98, f'Total Revenue: €{agent_total_revenue:,.0f} vs €{baseline_total_revenue:,.0f}\n'
                         f'Improvement: {revenue_improvement:+.1f}%',
             transform=ax3.transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

    # 4. PRICING STRATEGY (Second Row Right)
    ax4 = fig.add_subplot(gs[1, 2])

    # Average pricing across all toll roads
    baseline_avg_price = np.mean(baseline_pricing, axis=1)

    ax4.plot(time_hours, baseline_avg_price, color=baseline_color, linewidth=2.5,
             label='Baseline (€2.50)', alpha=0.8)

    if agent_toll_profile is not None:
        ax4.plot(time_hours, agent_toll_profile, color='blue', linewidth=3, linestyle='-',
                 label='Agent Actual Toll Profile', alpha=0.95)
        ax4.fill_between(time_hours, agent_toll_profile, alpha=0.15, color='blue')

    ax4.set_title('Toll Pricing Strategy (Actual vs Avg)', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Time of Day')
    ax4.set_ylabel('Toll Price (€)')
    ax4.legend(fontsize=11)
    ax4.grid(True, alpha=0.3)
    ax4.set_xticks(tick_positions)
    ax4.set_xticklabels(time_labels)

    # 5. CONGESTION REDUCTION (Second Row Center-Right)
    ax5 = fig.add_subplot(gs[2, 0])

    # Calculate congestion metrics
    baseline_peak_hours = baseline_departures[28:36] + baseline_departures[68:76]  # 7-9 AM, 17-19 PM
    agent_peak_hours = agent_departures[28:36] + agent_departures[68:76]

    baseline_off_peak = np.concatenate([baseline_departures[:28], baseline_departures[36:68], baseline_departures[76:]])
    agent_off_peak = np.concatenate([agent_departures[:28], agent_departures[36:68], agent_departures[76:]])

    baseline_peak_avg = np.mean(baseline_peak_hours)
    agent_peak_avg = np.mean(agent_peak_hours)
    baseline_off_peak_avg = np.mean(baseline_off_peak)
    agent_off_peak_avg = np.mean(agent_off_peak)

    periods = ['Peak Hours', 'Off-Peak Hours']
    baseline_congestion = [baseline_peak_avg, baseline_off_peak_avg]
    agent_congestion = [agent_peak_avg, agent_off_peak_avg]

    x = np.arange(len(periods))
    width = 0.35
    bars1 = ax5.bar(x - width/2, baseline_congestion, width, label='Baseline', color=baseline_color, alpha=0.7)
    bars2 = ax5.bar(x + width/2, agent_congestion, width, label='Agent', color=agent_color, alpha=0.7)

    ax5.set_title('Congestion Distribution', fontsize=14, fontweight='bold')
    ax5.set_ylabel('Avg Vehicles per slot')
    ax5.set_xticks(x)
    ax5.set_xticklabels(periods)
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height + 2,
                    f'{height:.0f}', ha='center', va='bottom', fontweight='bold')

    # 6. SUMMARY STATISTICS (Bottom Row)
    ax6 = fig.add_subplot(gs[2, 1:])
    ax6.axis('off')

    # Create summary statistics table
    summary_data = [
        ['Metric', 'Baseline', 'Agent', 'Improvement'],
        ['Total Vehicles', f'{total_baseline:,.0f}', f'{total_agent:,.0f}', f'{improvement_pct:+.1f}%'],
        ['Peak Flow (vehicles/slot)', f'{baseline_peak:.0f}', f'{agent_peak:.0f}', f'{peak_reduction:+.1f}%'],
        ['Traffic Variance', f'{baseline_variance:,.0f}', f'{agent_variance:,.0f}', f'{variance_improvement:+.1f}%'],
        ['Total Revenue (€)', f'{baseline_total_revenue:,.0f}', f'{agent_total_revenue:,.0f}', f'{revenue_improvement:+.1f}%'],
    ]

    # Create table
    table = ax6.table(cellText=summary_data[1:], colLabels=summary_data[0],
                     cellLoc='center', loc='center', bbox=[0.1, 0.1, 0.8, 0.8])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)

    # Style the table
    for i in range(len(summary_data[0])):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')

    for i in range(1, len(summary_data)):
        for j in range(len(summary_data[0])):
            if j == 3:  # Improvement column
                improvement_val = summary_data[i][j]
                if '+' in improvement_val:
                    table[(i, j)].set_facecolor('#E8F5E8')
                elif '-' in improvement_val:
                    table[(i, j)].set_facecolor('#FFE8E8')

    ax6.set_title('Performance Summary: 24-Hour Analysis', fontsize=16, fontweight='bold', pad=20)

    # Overall title
    fig.suptitle('Comprehensive 24-Hour Traffic Management Analysis: Baseline vs AI Agent',
                 fontsize=18, fontweight='bold', y=0.98)

    plt.tight_layout()
    plt.subplots_adjust(top=0.94)
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"   ✅ Comprehensive analysis plot saved: {output_file}")


def create_travel_time_comparison_plot(
    baseline_travel_times: np.ndarray,
    agent_travel_times: np.ndarray,
    output_file: str
):
    """Create a plot comparing baseline and agent average travel times."""
    plt.style.use('ggplot')
    fig, ax = plt.subplots(figsize=(15, 7))

    time_hours = np.arange(96) * 0.25
    baseline_color = '#d62728'  # Red
    agent_color = '#2ca02c'     # Green

    ax.plot(time_hours, baseline_travel_times, color=baseline_color, linewidth=2.5,
            label='Baseline', alpha=0.8)
    ax.plot(time_hours, agent_travel_times, color=agent_color, linewidth=2.5,
            label='Agent (Optimized)', alpha=0.8)

    ax.fill_between(time_hours, baseline_travel_times, alpha=0.3, color=baseline_color)
    ax.fill_between(time_hours, agent_travel_times, alpha=0.3, color=agent_color)

    ax.set_title('Average Travel Time: Baseline vs Agent', fontsize=16, fontweight='bold')
    ax.set_xlabel('Time of Day')
    ax.set_ylabel('Average Travel Time (seconds)')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(range(0, 25, 4))
    ax.set_xticklabels([f"{h}:00" for h in range(0, 25, 4)])

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"   ✅ Travel time comparison plot saved: {output_file}")


def create_persona_shift_analysis_plots(persona_decision_log_file: str, output_file: str):
    """Create a figure with two plots for persona shift analysis."""
    if not os.path.exists(persona_decision_log_file):
        print(f"   ⚠️ Persona decision log file not found: {persona_decision_log_file}")
        return

    persona_df = pd.read_csv(persona_decision_log_file)
    shifted_df = persona_df[persona_df['shifted']].copy()

    if shifted_df.empty:
        print("   ⚠️ No vehicles shifted, so no persona shift plot will be generated.")
        return

    # Use a categorical type for persona to ensure consistent ordering and color
    persona_types = sorted(shifted_df['persona'].unique())
    shifted_df['persona'] = pd.Categorical(shifted_df['persona'], categories=persona_types, ordered=True)

    # --- Create the figure and subplots ---
    plt.style.use('ggplot')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 14), gridspec_kw={'height_ratios': [2, 1]})
    fig.suptitle('Persona-Based Vehicle Shift Analysis', fontsize=20, fontweight='bold')

    # --- PLOT 1: Shifts by Persona Over 24 Hours ---

    # Group by time slot and persona to get shift counts
    shifts_by_slot_persona = shifted_df.groupby(['slot_idx', 'persona'], observed=True).size().unstack(fill_value=0)

    # Ensure all 96 slots are present, even if no shifts occurred
    all_slots = pd.DataFrame(index=range(96))
    if not shifts_by_slot_persona.empty:
        shifts_by_slot_persona = all_slots.join(shifts_by_slot_persona).fillna(0)
    else:
        # Create empty dataframe with all personas as columns if no shifts occurred
        shifts_by_slot_persona = pd.DataFrame(0, index=range(96), columns=persona_types)

    # Use a color palette
    colors = plt.colormaps.get_cmap('viridis').resampled(len(persona_types))
    shifts_by_slot_persona.plot(kind='bar', stacked=True, ax=ax1, width=0.8, colormap=colors)

    ax1.set_title('Vehicle Shifts by Persona Over 24 Hours', fontsize=16, fontweight='bold')
    ax1.set_xlabel('')  # Remove xlabel to avoid overlap
    ax1.set_ylabel('Number of Shifted Vehicles', fontsize=12)
    ax1.legend(title='Persona', bbox_to_anchor=(1.01, 1), loc='upper left')

    time_hours = np.arange(96) * 0.25
    ax1.set_xticks(range(0, 96, 4))
    ax1.set_xticklabels([f"{int(h):02d}:00" for h in time_hours[::4]], rotation=45, ha='right')
    ax1.tick_params(axis='x', labelsize=10)
    ax1.tick_params(axis='y', labelsize=10)
    ax1.grid(axis='y', linestyle='--', alpha=0.7)

    # --- PLOT 2: Toll Increase Sensitivity by Persona ---

    sns.boxplot(x='persona', y='toll_increase', data=shifted_df, ax=ax2, hue='persona', palette='viridis', legend=False)
    sns.stripplot(x='persona', y='toll_increase', data=shifted_df, ax=ax2, color=".25", size=3, alpha=0.5)

    ax2.set_title('Toll Increase Sensitivity Causing Shifts', fontsize=16, fontweight='bold')
    ax2.set_xlabel('Persona Type', fontsize=12)
    ax2.set_ylabel('Toll Increase (€)', fontsize=12)
    ax2.tick_params(axis='x', rotation=0)

    # Add mean line to boxplot
    means = shifted_df.groupby('persona', observed=True)['toll_increase'].mean()
    for i, persona in enumerate(persona_types):
        if persona in means:
            ax2.text(i, means[persona], f'{means[persona]:.2f}', ha='center', va='bottom',
                     fontweight='bold', color='white', bbox=dict(facecolor='red', alpha=0.7, boxstyle='round,pad=0.2'))

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])  # Adjust layout for suptitle
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"   ✅ Persona shift analysis plot saved: {output_file}")


import wandb
import argparse

def main():
    """Main function to run comprehensive 24-hour analysis."""
    parser = argparse.ArgumentParser(description="Generate and upload analysis plots to W&B.")
    parser.add_argument("--wandb_run_id", type=str, help="W&B run ID to upload artifacts to.")
    parser.add_argument("--wandb_project", type=str, help="W&B project name.")
    args = parser.parse_args()

    # Initialize W&B if run_id is provided
    if args.wandb_run_id and args.wandb_project:
        wandb.init(id=args.wandb_run_id, project=args.wandb_project, resume="must")
        print(f"🚀 Resumed W&B run {args.wandb_run_id} in project {args.wandb_project}")

    print("📊 PLOTTING ANALYSIS FROM SIMULATION DATA")
    print("=" * 60)

    # Find the latest simulation results file
    results_dir = "generated_outputs"
    simulation_files = [f for f in os.listdir(results_dir) if f.startswith("simulation_results")]
    if not simulation_files:
        print(f"❌ Error: No simulation results file found in {results_dir}")
        if args.wandb_run_id:
            wandb.finish()
        return
    latest_simulation_file = max(simulation_files, key=lambda f: os.path.getmtime(os.path.join(results_dir, f)))
    simulation_file_path = os.path.join(results_dir, latest_simulation_file)
    print(f"📂 Loading data from {simulation_file_path}")
    df = pd.read_csv(simulation_file_path)

    # Extract data from DataFrame
    baseline_departures = df['baseline_departures'].values
    agent_departures = df['agent_departures'].values
    baseline_travel_times = df['baseline_travel_times'].values
    agent_travel_times = df['agent_travel_times'].values
    agent_revenue_per_slot = df['agent_revenue_per_slot'].values
    agent_toll_profile = df['agent_toll_profile'].values

    # Calculate baseline pricing (fixed €2.50)
    baseline_pricing = np.full((96, 5), 2.50)  # 96 slots x 5 toll roads

    # Generate comprehensive analysis
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"generated_outputs/comprehensive_24h_analysis_{timestamp}.png"

    print(f"\n📈 Creating comprehensive analysis plot...")
    create_comprehensive_analysis_plot(
        baseline_departures,
        agent_departures,
        baseline_pricing,
        agent_revenue_per_slot,
        agent_toll_profile,
        output_file
    )

    # Generate travel time comparison plot
    travel_time_output_file = f"generated_outputs/travel_time_comparison_{timestamp}.png"
    create_travel_time_comparison_plot(
        baseline_travel_times,
        agent_travel_times,
        travel_time_output_file
    )

    # Find the latest persona decision log file
    persona_log_files = [f for f in os.listdir(results_dir) if f.startswith("persona_decision_log")]
    if persona_log_files:
        latest_persona_log_file = max(persona_log_files, key=lambda f: os.path.getmtime(os.path.join(results_dir, f)))
        persona_log_file_path = os.path.join(results_dir, latest_persona_log_file)
        persona_plot_output_file = f"generated_outputs/persona_shift_analysis_{timestamp}.png"
        create_persona_shift_analysis_plots(persona_log_file_path, persona_plot_output_file)
        if args.wandb_run_id:
            wandb.log({
                "Comprehensive Analysis": wandb.Image(output_file),
                "Travel Time Comparison": wandb.Image(travel_time_output_file),
                "Persona Shift Analysis": wandb.Image(persona_plot_output_file)
            })
            print("✅ Logged all plots to W&B.")
    elif args.wandb_run_id:
        wandb.log({
            "Comprehensive Analysis": wandb.Image(output_file),
            "Travel Time Comparison": wandb.Image(travel_time_output_file)
        })
        print("✅ Logged main plots to W&B. Persona log not found.")

    if args.wandb_run_id:
        wandb.finish()

    print(f"\n🎉 Analysis complete!")


if __name__ == "__main__":
    main()
