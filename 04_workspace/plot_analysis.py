#!/usr/bin/env python3
"""
Plot Analysis from Simulation Data

This script loads simulation data from a CSV file and generates analysis plots.
"""

import os
import numpy as np
import pandas as pd
import seaborn as sns
from datetime import datetime
from typing import Tuple
import argparse
import wandb

# --- FIX 1: Use the Agg backend for memory-efficient, non-interactive plotting ---
# This MUST be done before importing pyplot.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- FIX 2: Disable the Pillow Decompression Bomb check ---
# This prevents errors when wandb tries to open a legitimately large image.
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

# Define a constant for DPI for easy adjustment. 120 is a good balance.
DEFAULT_DPI = 120


def calculate_revenue(
    departures: np.ndarray, pricing: np.ndarray
) -> Tuple[float, np.ndarray]:
    """Calculate revenue from departures and pricing."""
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
    output_file: str,
):
    """Create comprehensive analysis plot with all requested metrics."""
    fig = None
    try:
        plt.style.use("ggplot")
        fig = plt.figure(figsize=(18, 15))

        gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1], width_ratios=[1, 1, 1])

        time_hours = np.arange(96) * 0.25
        baseline_color = "#d62728"
        agent_color = "#2ca02c"

        # 1. DEPARTURES COMPARISON (Top Left)
        ax1 = fig.add_subplot(gs[0, :2])
        ax1.plot(
            time_hours,
            baseline_departures,
            color=baseline_color,
            linewidth=2.5,
            label="Baseline",
            alpha=0.8,
        )
        ax1.plot(
            time_hours,
            agent_departures,
            color=agent_color,
            linewidth=2.5,
            label="Agent (Optimized)",
            alpha=0.8,
        )
        ax1.fill_between(
            time_hours, baseline_departures, alpha=0.3, color=baseline_color
        )
        ax1.fill_between(time_hours, agent_departures, alpha=0.3, color=agent_color)
        ax1.set_title(
            "24-Hour Traffic Flow: Baseline vs Agent", fontsize=14, fontweight="bold"
        )
        ax1.set_xlabel("Time of Day")
        ax1.set_ylabel("Vehicles per 15-min slot")
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.set_xticks(range(0, 25, 4))
        ax1.set_xticklabels([f"{h}:00" for h in range(0, 25, 4)])
        total_baseline = np.sum(baseline_departures)
        total_agent = np.sum(agent_departures)
        improvement_pct = ((total_agent - total_baseline) / total_baseline) * 100
        ax1.text(
            0.02,
            0.98,
            f"Total Vehicles: {total_agent:,.0f} vs {total_baseline:,.0f}\n"
            f"Improvement: {improvement_pct:+.1f}%",
            transform=ax1.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        )

        # 2. PERFORMANCE METRICS (Top Right)
        ax2 = fig.add_subplot(gs[0, 2])
        baseline_variance = np.var(baseline_departures)
        agent_variance = np.var(agent_departures)
        variance_improvement = (
            (baseline_variance - agent_variance) / baseline_variance
        ) * 100
        baseline_peak = np.max(baseline_departures)
        agent_peak = np.max(agent_departures)
        peak_reduction = ((baseline_peak - agent_peak) / baseline_peak) * 100
        baseline_std = np.std(baseline_departures)
        agent_std = np.std(agent_departures)
        std_improvement = ((baseline_std - agent_std) / baseline_std) * 100
        baseline_cv = (
            (baseline_std / np.mean(baseline_departures))
            if np.mean(baseline_departures) > 0
            else 0
        )
        agent_cv = (
            (agent_std / np.mean(agent_departures))
            if np.mean(agent_departures) > 0
            else 0
        )
        cv_improvement = (
            ((baseline_cv - agent_cv) / baseline_cv) * 100 if baseline_cv > 0 else 0
        )
        metrics = [
            "Variance\nReduction",
            "Peak\nReduction",
            "Std Dev\nReduction",
            "CV\nImprovement",
        ]
        values = [variance_improvement, peak_reduction, std_improvement, cv_improvement]
        colors = [agent_color if v > 0 else baseline_color for v in values]
        bars = ax2.bar(
            metrics, values, color=colors, alpha=0.7, edgecolor="black", linewidth=1
        )
        ax2.set_title("Traffic Smoothing Metrics (%)", fontsize=14, fontweight="bold")
        ax2.set_ylabel("Improvement (%)")
        ax2.grid(True, alpha=0.3, axis="y")
        ax2.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + (1 if height > 0 else -3),
                f"{value:.1f}%",
                ha="center",
                va="bottom" if height > 0 else "top",
                fontweight="bold",
            )

        # 3. REVENUE COMPARISON (Second Row Left)
        ax3 = fig.add_subplot(gs[1, :2])
        baseline_total_revenue, baseline_revenue_per_slot = calculate_revenue(
            baseline_departures, baseline_pricing
        )
        agent_total_revenue = np.sum(agent_revenue_per_slot)
        ax3.plot(
            time_hours,
            baseline_revenue_per_slot,
            color=baseline_color,
            linewidth=2.5,
            label="Baseline Revenue",
            alpha=0.8,
        )
        ax3.plot(
            time_hours,
            agent_revenue_per_slot,
            color=agent_color,
            linewidth=2.5,
            label="Agent Revenue",
            alpha=0.8,
        )
        ax3.fill_between(
            time_hours, baseline_revenue_per_slot, alpha=0.3, color=baseline_color
        )
        ax3.fill_between(
            time_hours, agent_revenue_per_slot, alpha=0.3, color=agent_color
        )
        ax3.set_title(
            "Revenue Comparison (€ per 15-min slot)", fontsize=14, fontweight="bold"
        )
        ax3.set_xlabel("Time of Day")
        ax3.set_ylabel("Revenue (€)")
        ax3.legend(fontsize=11)
        ax3.grid(True, alpha=0.3)
        ax3.set_xticks(range(0, 25, 4))
        ax3.set_xticklabels([f"{h}:00" for h in range(0, 25, 4)])
        revenue_improvement = (
            (agent_total_revenue - baseline_total_revenue) / baseline_total_revenue
        ) * 100
        ax3.text(
            0.02,
            0.98,
            f"Total Revenue: €{agent_total_revenue:,.0f} vs €{baseline_total_revenue:,.0f}\n"
            f"Improvement: {revenue_improvement:+.1f}%",
            transform=ax3.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.8),
        )

        # 4. PRICING STRATEGY (Second Row Right)
        ax4 = fig.add_subplot(gs[1, 2])
        baseline_avg_price = np.mean(baseline_pricing, axis=1)
        ax4.plot(
            time_hours,
            baseline_avg_price,
            color=baseline_color,
            linewidth=2.5,
            label="Baseline (€2.50)",
            alpha=0.8,
        )
        if agent_toll_profile is not None:
            ax4.plot(
                time_hours,
                agent_toll_profile,
                color="blue",
                linewidth=3,
                linestyle="-",
                label="Agent Actual Toll Profile",
                alpha=0.95,
            )
            ax4.fill_between(time_hours, agent_toll_profile, alpha=0.15, color="blue")
        ax4.set_title(
            "Toll Pricing Strategy (Actual vs Avg)", fontsize=14, fontweight="bold"
        )
        ax4.set_xlabel("Time of Day")
        ax4.set_ylabel("Toll Price (€)")
        ax4.legend(fontsize=11)
        ax4.grid(True, alpha=0.3)
        ax4.set_xticks(range(0, 25, 4))
        ax4.set_xticklabels([f"{h}:00" for h in range(0, 25, 4)])

        # 5. CONGESTION REDUCTION (Third Row Left)
        ax5 = fig.add_subplot(gs[2, 0])
        peak_slots = list(range(28, 36)) + list(range(68, 76))  # 7-9 AM & 5-7 PM
        off_peak_slots = [i for i in range(96) if i not in peak_slots]
        baseline_peak_avg = np.mean(baseline_departures[peak_slots])
        agent_peak_avg = np.mean(agent_departures[peak_slots])
        baseline_off_peak_avg = np.mean(baseline_departures[off_peak_slots])
        agent_off_peak_avg = np.mean(agent_departures[off_peak_slots])
        periods = ["Peak Hours", "Off-Peak Hours"]
        baseline_congestion = [baseline_peak_avg, baseline_off_peak_avg]
        agent_congestion = [agent_peak_avg, agent_off_peak_avg]
        x = np.arange(len(periods))
        width = 0.35
        bars1 = ax5.bar(
            x - width / 2,
            baseline_congestion,
            width,
            label="Baseline",
            color=baseline_color,
            alpha=0.7,
        )
        bars2 = ax5.bar(
            x + width / 2,
            agent_congestion,
            width,
            label="Agent",
            color=agent_color,
            alpha=0.7,
        )
        ax5.set_title("Congestion Distribution", fontsize=14, fontweight="bold")
        ax5.set_ylabel("Avg Vehicles per slot")
        ax5.set_xticks(x)
        ax5.set_xticklabels(periods)
        ax5.legend()
        ax5.grid(True, alpha=0.3, axis="y")
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax5.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + 2,
                    f"{height:.0f}",
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                )

        # 6. SUMMARY STATISTICS (Third Row Right)
        ax6 = fig.add_subplot(gs[2, 1:])
        ax6.axis("off")
        summary_data = [
            ["Metric", "Baseline", "Agent", "Improvement"],
            [
                "Total Vehicles",
                f"{total_baseline:,.0f}",
                f"{total_agent:,.0f}",
                f"{improvement_pct:+.1f}%",
            ],
            [
                "Peak Flow (vehicles/slot)",
                f"{baseline_peak:.0f}",
                f"{agent_peak:.0f}",
                f"{peak_reduction:+.1f}%",
            ],
            [
                "Traffic Variance",
                f"{baseline_variance:,.0f}",
                f"{agent_variance:,.0f}",
                f"{variance_improvement:+.1f}%",
            ],
            [
                "Total Revenue (€)",
                f"{baseline_total_revenue:,.0f}",
                f"{agent_total_revenue:,.0f}",
                f"{revenue_improvement:+.1f}%",
            ],
        ]
        table = ax6.table(
            cellText=summary_data[1:],
            colLabels=summary_data[0],
            cellLoc="center",
            loc="center",
            bbox=[0.1, 0.1, 0.8, 0.8],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2)
        for i in range(len(summary_data[0])):
            table[(0, i)].set_facecolor("#4CAF50")
            table[(0, i)].set_text_props(weight="bold", color="white")
        for i in range(1, len(summary_data)):
            for j in range(len(summary_data[0])):
                if j == 3:
                    improvement_val = summary_data[i][j]
                    if "+" in improvement_val:
                        table[(i, j)].set_facecolor("#E8F5E8")
                    elif "-" in improvement_val:
                        table[(i, j)].set_facecolor("#FFE8E8")
        ax6.set_title(
            "Performance Summary: 24-Hour Analysis",
            fontsize=16,
            fontweight="bold",
            pad=20,
        )

        fig.suptitle(
            "Comprehensive 24-Hour Traffic Management Analysis: Baseline vs AI Agent",
            fontsize=18,
            fontweight="bold",
        )

        # --- FIX 3: Replace tight_layout and bbox_inches with subplots_adjust ---
        # This provides stable, manual control over spacing and prevents layout errors.
        plt.subplots_adjust(
            top=0.92,  # Make space for the suptitle
            bottom=0.08,  # Add padding at the bottom
            left=0.08,  # Add padding on the left
            right=0.95,  # Add padding on the right
            hspace=0.4,  # Add horizontal space between plots
            wspace=0.3,  # Add vertical space between plots
        )
        # Save without bbox_inches="tight"
        plt.savefig(output_file, dpi=DEFAULT_DPI, facecolor="white")
        print(f"   ✅ Comprehensive analysis plot saved: {output_file}")

    finally:
        if fig:
            plt.close(fig)


def create_travel_time_comparison_plot(
    baseline_travel_times: np.ndarray, agent_travel_times: np.ndarray, output_file: str
):
    """Create a plot comparing baseline and agent average travel times."""
    fig = None
    try:
        plt.style.use("ggplot")
        fig, ax = plt.subplots(figsize=(15, 7))

        time_hours = np.arange(96) * 0.25
        baseline_color = "#d62728"
        agent_color = "#2ca02c"

        ax.plot(
            time_hours,
            baseline_travel_times,
            color=baseline_color,
            linewidth=2.5,
            label="Baseline",
            alpha=0.8,
        )
        ax.plot(
            time_hours,
            agent_travel_times,
            color=agent_color,
            linewidth=2.5,
            label="Agent (Optimized)",
            alpha=0.8,
        )
        ax.fill_between(
            time_hours, baseline_travel_times, alpha=0.3, color=baseline_color
        )
        ax.fill_between(time_hours, agent_travel_times, alpha=0.3, color=agent_color)
        ax.set_title(
            "Average Travel Time: Baseline vs Agent", fontsize=16, fontweight="bold"
        )
        ax.set_xlabel("Time of Day")
        ax.set_ylabel("Average Travel Time (seconds)")
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(range(0, 25, 4))
        ax.set_xticklabels([f"{h}:00" for h in range(0, 25, 4)])
        plt.tight_layout()
        plt.savefig(
            output_file, dpi=DEFAULT_DPI, bbox_inches="tight", facecolor="white"
        )
        print(f"   ✅ Travel time comparison plot saved: {output_file}")
    finally:
        if fig:
            plt.close(fig)


def create_persona_shift_analysis_plots(
    persona_decision_log_file: str, output_file: str
):
    """
    Create a figure with two plots for persona shift analysis.
    FIXED: Correctly sums 'num_shifted' instead of counting rows.
    FIXED: Calculates 'toll_increase' column before plotting.
    """
    if not os.path.exists(persona_decision_log_file):
        print(f"   ⚠️ Persona decision log file not found: {persona_decision_log_file}")
        return

    persona_df = pd.read_csv(persona_decision_log_file)
    shifted_df = persona_df[persona_df["shifted"]].copy()

    if shifted_df.empty:
        print("   ⚠️ No vehicles shifted, so no persona shift plot will be generated.")
        return

    # --- FIX #2: Calculate the missing 'toll_increase' column ---
    # This column is used by the second plot but doesn't exist in the raw data.
    shifted_df["toll_increase"] = (
        shifted_df["current_toll"] - shifted_df["next_slot_toll"]
    )

    persona_types = sorted(shifted_df["persona"].unique())
    shifted_df["persona"] = pd.Categorical(
        shifted_df["persona"], categories=persona_types, ordered=True
    )

    fig = None
    try:
        plt.style.use("ggplot")
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(18, 14), gridspec_kw={"height_ratios": [2, 1]}
        )
        fig.suptitle(
            "Persona-Based Vehicle Shift Analysis", fontsize=20, fontweight="bold"
        )

        # --- FIX #1: Use .sum() on the 'num_shifted' column instead of .size() ---
        # This will correctly plot the total number of vehicles shifted, not the number of decisions.
        shifts_by_slot_persona = (
            shifted_df.groupby(["slot_idx", "persona"], observed=True)["num_shifted"]
            .sum()
            .unstack(fill_value=0)
        )

        all_slots = pd.DataFrame(index=range(96))
        # Ensure all personas are present in columns, even if they had no shifts
        for persona in persona_types:
            if persona not in shifts_by_slot_persona.columns:
                shifts_by_slot_persona[persona] = 0

        shifts_by_slot_persona = all_slots.join(shifts_by_slot_persona).fillna(0)

        # Plotting logic for the bar chart (ax1) remains the same from here...
        colors = plt.colormaps.get_cmap("viridis").resampled(len(persona_types))
        shifts_by_slot_persona[persona_types].plot(  # Ensure correct column order
            kind="bar", stacked=True, ax=ax1, width=0.8, colormap=colors
        )
        ax1.set_title(
            "Vehicle Shifts by Persona Over 24 Hours", fontsize=16, fontweight="bold"
        )
        ax1.set_xlabel("")
        ax1.set_ylabel("Number of Shifted Vehicles", fontsize=12)
        ax1.legend(title="Persona", bbox_to_anchor=(1.01, 1), loc="upper left")
        time_hours = np.arange(96) * 0.25
        ax1.set_xticks(range(0, 96, 4))
        ax1.set_xticklabels(
            [f"{int(h):02d}:00" for h in time_hours[::4]], rotation=45, ha="right"
        )
        ax1.tick_params(axis="x", labelsize=10)
        ax1.tick_params(axis="y", labelsize=10)
        ax1.grid(axis="y", linestyle="--", alpha=0.7)

        # Plotting logic for the box plot (ax2) now works because 'toll_increase' exists
        sns.boxplot(
            x="persona",
            y="toll_increase",
            data=shifted_df,
            ax=ax2,
            hue="persona",
            palette="viridis",
            legend=False,
            order=persona_types,  # Ensure correct order
        )
        sns.stripplot(
            x="persona",
            y="toll_increase",
            data=shifted_df,
            ax=ax2,
            color=".25",
            size=3,
            alpha=0.5,
            order=persona_types,  # Ensure correct order
        )
        ax2.set_title(
            "Toll Difference Sensitivity Causing Shifts", fontsize=16, fontweight="bold"
        )
        ax2.set_xlabel("Persona Type", fontsize=12)
        ax2.set_ylabel(
            "Toll Difference (€)", fontsize=12
        )  # Changed label to be more accurate
        ax2.tick_params(axis="x", rotation=0)
        means = shifted_df.groupby("persona", observed=True)["toll_increase"].mean()
        for i, persona in enumerate(persona_types):
            if persona in means:
                ax2.text(
                    i,
                    means[persona],
                    f"{means[persona]:.2f}",
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                    color="white",
                    bbox=dict(facecolor="red", alpha=0.7, boxstyle="round,pad=0.2"),
                )

        fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        # Use a default DPI if not defined
        DEFAULT_DPI = 300
        plt.savefig(
            output_file, dpi=DEFAULT_DPI, bbox_inches="tight", facecolor="white"
        )
        print(f"   ✅ Persona shift analysis plot saved: {output_file}")
    finally:
        if fig:
            plt.close(fig)


def main():
    """Main function to run comprehensive 24-hour analysis."""
    parser = argparse.ArgumentParser(
        description="Generate and upload analysis plots to W&B."
    )
    parser.add_argument(
        "--wandb_run_id", type=str, help="W&B run ID to upload artifacts to."
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="optimized-rl-traffic-training",
        help="W&B project name.",
    )
    args = parser.parse_args()

    wandb_run = None
    if args.wandb_run_id and args.wandb_project:
        wandb_run = wandb.init(
            id=args.wandb_run_id, project=args.wandb_project, resume="must"
        )
        print(f"🚀 Resumed W&B run {args.wandb_run_id} in project {args.wandb_project}")

    print("📊 PLOTTING ANALYSIS FROM SIMULATION DATA")
    print("=" * 60)

    results_dir = "generated_outputs"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    simulation_files = [
        f for f in os.listdir(results_dir) if f.startswith("simulation_results")
    ]
    if not simulation_files:
        print(f"❌ Error: No simulation results file found in {results_dir}")
        if wandb_run:
            wandb.finish()
        return

    latest_simulation_file = max(
        simulation_files, key=lambda f: os.path.getmtime(os.path.join(results_dir, f))
    )
    simulation_file_path = os.path.join(results_dir, latest_simulation_file)
    print(f"📂 Loading data from {simulation_file_path}")

    required_cols = [
        "baseline_departures",
        "agent_departures",
        "baseline_travel_times",
        "agent_travel_times",
        "agent_revenue_per_slot",
        "agent_toll_profile",
    ]
    df = pd.read_csv(simulation_file_path, usecols=lambda c: c in required_cols)

    baseline_departures = df["baseline_departures"].values
    agent_departures = df["agent_departures"].values
    baseline_travel_times = df["baseline_travel_times"].values
    agent_travel_times = df["agent_travel_times"].values
    agent_revenue_per_slot = df["agent_revenue_per_slot"].values
    agent_toll_profile = df["agent_toll_profile"].values

    baseline_pricing = np.full((96, 5), 2.50)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_file_comprehensive = (
        f"{results_dir}/comprehensive_24h_analysis_{timestamp}.png"
    )
    output_file_travel_time = f"{results_dir}/travel_time_comparison_{timestamp}.png"
    output_file_persona = f"{results_dir}/persona_shift_analysis_{timestamp}.png"

    print(f"\n📈 Creating comprehensive analysis plot...")
    create_comprehensive_analysis_plot(
        baseline_departures,
        agent_departures,
        baseline_pricing,
        agent_revenue_per_slot,
        agent_toll_profile,
        output_file_comprehensive,
    )
    print(f"\n📈 Creating travel time comparison plot...")
    create_travel_time_comparison_plot(
        baseline_travel_times, agent_travel_times, output_file_travel_time
    )

    logs_to_wandb = {}
    if os.path.exists(output_file_comprehensive):
        logs_to_wandb["Comprehensive Analysis"] = wandb.Image(output_file_comprehensive)
    if os.path.exists(output_file_travel_time):
        logs_to_wandb["Travel Time Comparison"] = wandb.Image(output_file_travel_time)

    persona_log_files = [
        f for f in os.listdir(results_dir) if f.startswith("persona_decision_log")
    ]
    if persona_log_files:
        latest_persona_log_file = max(
            persona_log_files,
            key=lambda f: os.path.getmtime(os.path.join(results_dir, f)),
        )
        persona_log_file_path = os.path.join(results_dir, latest_persona_log_file)
        print(
            f"\n🎨 Creating persona shift analysis plot from {latest_persona_log_file}..."
        )
        create_persona_shift_analysis_plots(persona_log_file_path, output_file_persona)
        if os.path.exists(output_file_persona):
            logs_to_wandb["Persona Shift Analysis"] = wandb.Image(output_file_persona)
    else:
        print("\n🟡 Persona log not found, skipping persona shift plot.")

    if wandb_run and logs_to_wandb:
        print("\n⬆️  Logging plots to W&B...")
        wandb.log(logs_to_wandb)
        print("✅ Logged plots to W&B.")
        wandb.finish()

    print(f"\n🎉 Analysis complete!")


if __name__ == "__main__":
    main()
