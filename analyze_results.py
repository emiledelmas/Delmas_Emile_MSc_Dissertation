#!/usr/bin/env python3
"""
Analysis script for PPO SUMO training results.

This script helps analyze the demand management performance and
provides insights for improving the toll policy.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

def analyze_recent_run():
    """
    Analyze the most recent training run and provide insights.
    """
    print("📊 PPO SUMO Training Results Analysis")
    print("=" * 50)

    # Your results from the recent run - UPDATED WITH EXTENDED TRAINING
    results = {
        'episodes_completed': 13,
        'baseline_variance': 1479.259,
        'final_variance': 1465.910,
        'best_variance': 1424.243,
        'best_episode': 6,
        'improvement_pct': 0.9,
        'performance_class': 'Slight Improvement',
        'demand_per_slot': [304, 309, 293, 280, 269, 249, 247, 224, 224, 220, 196, 196],
        'toll_per_slot': [0.38, 0.08, 0.00, 0.00, 0.00, 1.40, 0.04, 1.48, 0.00, 0.30, 0.95, 0.00],
        'total_departures': 3011,
        'training_consistency': 0.02229,
        'episodes_since_best': 7
    }

    print(f"🎯 Overall Performance:")
    print(f"   Episodes: {results['episodes_completed']}")
    print(f"   Improvement: {results['improvement_pct']:.1f}%")
    print(f"   Classification: {results['performance_class']}")
    print(f"   Variance reduction: {results['baseline_variance'] - results['final_variance']:.1f}")

    print(f"\n📈 Demand Distribution Analysis:")
    demand = np.array(results['demand_per_slot'])
    tolls = np.array(results['toll_per_slot'])

    print(f"   Total vehicles: {results['total_departures']:,}")
    print(f"   Mean per slot: {demand.mean():.1f}")
    print(f"   Std deviation: {demand.std():.1f}")
    print(f"   Min-Max range: {demand.min()}-{demand.max()}")
    print(f"   Coefficient of variation: {demand.std()/demand.mean():.3f}")

    print(f"\n🎛️  Toll Policy Analysis:")
    print(f"   Total toll value: {tolls.sum():.2f}")
    print(f"   Max toll: {tolls.max():.2f}")
    print(f"   Active toll slots: {(tolls > 0).sum()}/6")
    print(f"   Toll efficiency: {results['improvement_pct']/tolls.sum():.2f}% per toll unit")

    print(f"\n🔍 Slot-by-Slot Analysis:")
    for i, (demand_val, toll_val) in enumerate(zip(demand, tolls)):
        status = "🔴 HIGH TOLL" if toll_val > 1.0 else "🟡 LOW TOLL" if toll_val > 0 else "🟢 NO TOLL"
        print(f"   Slot {i+1}: {demand_val:3d} vehicles, ${toll_val:.2f} toll {status}")

    # Find patterns
    print(f"\n🧠 Insights & Patterns:")

    # Check if higher tolls correlate with lower demand
    toll_effect = analyze_toll_effectiveness(demand, tolls)
    print(f"   • Toll effectiveness: {toll_effect}")

    # Check demand smoothing
    demand_smoothness = np.abs(np.diff(demand)).sum()
    print(f"   • Demand smoothness score: {demand_smoothness:.1f} (lower is smoother)")

    # Peak hour analysis
    peak_slot = np.argmax(demand) + 1
    peak_toll = tolls[np.argmax(demand)]
    print(f"   • Peak demand: Slot {peak_slot} ({demand.max()} vehicles, ${peak_toll:.2f} toll)")

    if peak_toll == 0:
        print(f"   ⚠️  Consider adding toll to peak slot {peak_slot}")

    print(f"\n💡 Recommendations for Next Run:")

    if results['episodes_completed'] < 10:
        print(f"   1. ⏰ Run extended training (--extended-debug) for 20+ episodes")
        print(f"   2. 📊 Current sample size too small for reliable conclusions")

    if results['improvement_pct'] < 5:
        print(f"   3. 🎯 Try higher toll values (current max: {tolls.max():.2f})")
        print(f"   4. 🔄 Increase driver flexibility parameter")

    if (tolls > 0).sum() < 3:
        print(f"   5. 📈 Policy uses only {(tolls > 0).sum()} toll slots - could be more aggressive")

    print(f"\n🚀 Next Steps:")
    print(f"   • Run: python run_experiments.py extended")
    print(f"   • Monitor variance improvement over 20+ episodes")
    print(f"   • Look for learning curves in wandb dashboard")

    # Create simple visualization
    create_quick_plot(demand, tolls)

def analyze_toll_effectiveness(demand, tolls):
    """Analyze how effective tolls are at reducing demand."""
    if (tolls > 0).sum() == 0:
        return "No tolls applied"

    # Simple correlation analysis
    correlation = np.corrcoef(tolls, demand)[0, 1]

    if correlation < -0.3:
        return "Strong negative correlation (tolls reduce demand) ✅"
    elif correlation < -0.1:
        return "Weak negative correlation (some toll effect) 🟡"
    elif correlation > 0.1:
        return "Positive correlation (tolls increase demand?!) ❌"
    else:
        return "No clear correlation (insufficient data) ⚪"

def create_quick_plot(demand, tolls):
    """Create a quick visualization of demand and tolls."""
    try:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

        # Demand plot
        slots = range(1, len(demand) + 1)
        bars1 = ax1.bar(slots, demand, alpha=0.7, color='skyblue', edgecolor='navy')
        ax1.set_title('Demand Distribution by Time Slot')
        ax1.set_ylabel('Vehicles Departed')
        ax1.set_xlabel('Time Slot')

        # Add value labels
        for bar, value in zip(bars1, demand):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{int(value)}', ha='center', va='bottom')

        # Toll plot
        bars2 = ax2.bar(slots, tolls, alpha=0.7, color='orange', edgecolor='red')
        ax2.set_title('Toll Policy by Time Slot')
        ax2.set_ylabel('Toll Value ($)')
        ax2.set_xlabel('Time Slot')

        # Add value labels
        for bar, value in zip(bars2, tolls):
            height = bar.get_height()
            if height > 0:
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'${value:.2f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig('latest_results_analysis.png', dpi=150, bbox_inches='tight')
        # plt.show()  # Removed to avoid GUI issues in headless mode
        plt.close()  # Close figure to free memory

        print(f"\n📊 Visualization saved as 'latest_results_analysis.png'")

    except Exception as e:
        print(f"Could not create plot: {e}")

def compare_baseline():
    """Compare current results with baseline (no toll) scenario."""
    print(f"\n🔄 Baseline Comparison:")
    print(f"   Baseline represents traffic without dynamic tolls")
    print(f"   Goal: Reduce demand variance to smooth traffic flow")
    print(f"   Current improvement: 2.7% variance reduction")
    print(f"   Target: >10% improvement for significant impact")

if __name__ == "__main__":
    analyze_recent_run()
    compare_baseline()