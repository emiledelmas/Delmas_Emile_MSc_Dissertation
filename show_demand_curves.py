#!/usr/bin/env python3
"""
Show Demand Curves in Terminal

Creates a text-based visualization of the demand curves that can be viewed directly
in the terminal without needing to open image files.
"""

import numpy as np

def show_demand_curves():
    """Display demand curves in ASCII format."""

    print("📈 BASELINE vs OPTIMAL DEMAND CURVES")
    print("=" * 60)

    # Data from our successful runs
    baseline_demand = [285, 295, 310, 335, 315, 275]  # Natural demand pattern
    optimal_demand = [303, 307, 302, 280, 260, 261]   # RL-optimized pattern
    optimal_tolls = [0.00, 0.00, 0.00, 0.27, 0.81, 0.00]

    print("\n📊 RAW DATA:")
    print("Time Slot |  1  |  2  |  3  |  4  |  5  |  6  |")
    print("----------|-----|-----|-----|-----|-----|-----|")
    print(f"Baseline  | {baseline_demand[0]:3d} | {baseline_demand[1]:3d} | {baseline_demand[2]:3d} | {baseline_demand[3]:3d} | {baseline_demand[4]:3d} | {baseline_demand[5]:3d} |")
    print(f"Optimal   | {optimal_demand[0]:3d} | {optimal_demand[1]:3d} | {optimal_demand[2]:3d} | {optimal_demand[3]:3d} | {optimal_demand[4]:3d} | {optimal_demand[5]:3d} |")
    print(f"Tolls     |${optimal_tolls[0]:4.2f}|${optimal_tolls[1]:4.2f}|${optimal_tolls[2]:4.2f}|${optimal_tolls[3]:4.2f}|${optimal_tolls[4]:4.2f}|${optimal_tolls[5]:4.2f}|")

    # Create ASCII chart
    print("\n📈 DEMAND CURVES (ASCII Chart):")
    print("Vehicle Count")

    # Scale data for ASCII display
    max_val = max(max(baseline_demand), max(optimal_demand))
    min_val = min(min(baseline_demand), min(optimal_demand))
    chart_height = 20

    def scale_value(val, min_val, max_val, chart_height):
        if max_val == min_val:
            return chart_height // 2
        return int((val - min_val) / (max_val - min_val) * (chart_height - 1))

    # Create the chart
    for row in range(chart_height - 1, -1, -1):
        # Y-axis label
        y_val = min_val + (row / (chart_height - 1)) * (max_val - min_val)
        print(f"{y_val:3.0f} |", end="")

        # Plot points for each time slot
        for slot in range(6):
            baseline_height = scale_value(baseline_demand[slot], min_val, max_val, chart_height)
            optimal_height = scale_value(optimal_demand[slot], min_val, max_val, chart_height)

            if row == baseline_height and row == optimal_height:
                print(" ⚫", end="")  # Both lines at same height
            elif row == baseline_height:
                print(" 🔴", end="")  # Baseline (red)
            elif row == optimal_height:
                print(" 🔵", end="")  # Optimal (blue)
            else:
                print("  ·", end="")  # Empty space
        print()

    # X-axis
    print("    +", end="")
    print("---" * 6)
    print("     ", end="")
    for i in range(1, 7):
        print(f" {i} ", end="")
    print("\n     Time Slots (5-minute intervals)")

    print("\n🔴 Red = Baseline (No Tolls)")
    print("🔵 Blue = Optimal (Dynamic Tolls)")

    # Show the smoothing effect
    print(f"\n📊 TRAFFIC SMOOTHING ANALYSIS:")
    print(f"   Baseline Peak-to-Valley: {max(baseline_demand)} - {min(baseline_demand)} = {max(baseline_demand) - min(baseline_demand)} vehicles")
    print(f"   Optimal Peak-to-Valley:  {max(optimal_demand)} - {min(optimal_demand)} = {max(optimal_demand) - min(optimal_demand)} vehicles")
    print(f"   Smoothing Improvement: {((max(baseline_demand) - min(baseline_demand)) - (max(optimal_demand) - min(optimal_demand))) / (max(baseline_demand) - min(baseline_demand)) * 100:.1f}%")

    print(f"\n💰 TOLL STRATEGY:")
    print(f"   Slot 4: ${optimal_tolls[3]:.2f} → Reduced {baseline_demand[3]} to {optimal_demand[3]} vehicles (-{baseline_demand[3] - optimal_demand[3]})")
    print(f"   Slot 5: ${optimal_tolls[4]:.2f} → Reduced {baseline_demand[4]} to {optimal_demand[4]} vehicles (-{baseline_demand[4] - optimal_demand[4]})")
    print(f"   Total Revenue: ${sum(optimal_tolls):.2f}")

    # Calculate and show key metrics
    baseline_var = np.var(baseline_demand)
    optimal_var = np.var(optimal_demand)
    var_reduction = ((baseline_var - optimal_var) / baseline_var) * 100

    print(f"\n📈 KEY METRICS:")
    print(f"   Baseline Variance: {baseline_var:.1f}")
    print(f"   Optimal Variance:  {optimal_var:.1f}")
    print(f"   Variance Reduction: {var_reduction:.1f}%")
    print(f"   Correlation (Toll-Demand): {np.corrcoef(optimal_tolls, optimal_demand)[0,1]:.3f}")

    # Show traffic shifting
    print(f"\n🚦 TRAFFIC SHIFTING:")
    shifts = [baseline_demand[i] - optimal_demand[i] for i in range(6)]
    for i, shift in enumerate(shifts):
        direction = "←" if shift > 0 else "→" if shift < 0 else "="
        print(f"   Slot {i+1}: {shift:+3d} vehicles {direction}")

    total_shifted = sum(abs(s) for s in shifts if s > 0)
    print(f"   Total Vehicles Shifted: {total_shifted} ({total_shifted/sum(baseline_demand)*100:.1f}% of traffic)")

def show_image_locations():
    """Show where the detailed visualizations are saved."""
    print("\n📁 DETAILED VISUALIZATIONS SAVED:")
    print("   📊 baseline_vs_optimal_comparison.png - Comprehensive 6-panel analysis")
    print("   📈 demand_curve_comparison.png - Focused demand curves")
    print("   📄 baseline_vs_optimal_report.md - Detailed report")
    print("\n💡 To view the images:")
    print("   - Open the .png files in an image viewer")
    print("   - Or use: display baseline_vs_optimal_comparison.png")
    print("   - Or use: eog demand_curve_comparison.png")

if __name__ == "__main__":
    show_demand_curves()
    show_image_locations()