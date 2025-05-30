"""
Experimental reward shaping for better temporal credit assignment.

This modifies the reward function to give immediate feedback when:
1. High tolls are applied to high-demand periods (GOOD)
2. Low/no tolls are applied to low-demand periods (GOOD)
3. Peak periods get appropriate tolling (BONUS)
"""

import numpy as np

def calculate_shaped_reward(departures_per_slot, toll_profile, baseline_variance=None):
    """
    Calculate a reward that provides immediate feedback for good toll timing.

    Args:
        departures_per_slot: Array of departures per time slot
        toll_profile: Array of toll values per time slot
        baseline_variance: Optional baseline for comparison

    Returns:
        tuple: (shaped_reward, variance_reward, timing_bonus)
    """

    # Original variance-based reward
    variance = np.var(departures_per_slot)
    if baseline_variance:
        variance_reward = -(variance - baseline_variance)  # Improvement from baseline
    else:
        variance_reward = -variance  # Raw variance minimization

    # NEW: Timing-based reward shaping
    timing_reward = 0.0

    # Find peak demand periods (top 25% of slots by demand)
    demand_threshold = np.percentile(departures_per_slot, 75)
    peak_slots = departures_per_slot >= demand_threshold

    # Find low demand periods (bottom 25% of slots by demand)
    low_demand_threshold = np.percentile(departures_per_slot, 25)
    low_demand_slots = departures_per_slot <= low_demand_threshold

    # REWARD: High tolls on peak demand slots
    peak_toll_bonus = np.sum(toll_profile[peak_slots]) * 10  # Bonus for tolling peaks

    # PENALTY: High tolls on low demand slots (wasteful)
    low_demand_penalty = -np.sum(toll_profile[low_demand_slots]) * 5  # Penalty for tolling low demand

    # BONUS: Demand smoothing effectiveness
    max_demand = np.max(departures_per_slot)
    min_demand = np.min(departures_per_slot)
    demand_range = max_demand - min_demand
    smoothness_bonus = -demand_range * 0.1  # Bonus for smaller range

    timing_reward = peak_toll_bonus + low_demand_penalty + smoothness_bonus

    # Combine rewards (timing reward is smaller to avoid overwhelming variance signal)
    total_reward = variance_reward + timing_reward * 0.1  # 10% weight on timing

    return total_reward, variance_reward, timing_reward

def analyze_toll_timing(departures_per_slot, toll_profile):
    """
    Analyze how well toll timing aligns with demand patterns.
    """
    print("🎯 Toll Timing Analysis:")

    # Sort slots by demand (highest to lowest)
    demand_order = np.argsort(departures_per_slot)[::-1]

    print("\n📊 Demand Ranking vs Toll Application:")
    for rank, slot_idx in enumerate(demand_order):
        demand = departures_per_slot[slot_idx]
        toll = toll_profile[slot_idx]

        if rank < 3:  # Top 3 demand slots
            status = "✅ GOOD" if toll > 0.5 else "❌ MISSED OPPORTUNITY"
        elif rank >= len(demand_order) - 3:  # Bottom 3 demand slots
            status = "❌ WASTEFUL" if toll > 0.5 else "✅ EFFICIENT"
        else:  # Middle slots
            status = "🟡 NEUTRAL"

        print(f"   Rank {rank+1}: Slot {slot_idx+1} ({demand:3d} vehicles, ${toll:.2f} toll) {status}")

    # Calculate timing score
    high_demand_slots = demand_order[:3]  # Top 3
    low_demand_slots = demand_order[-3:]  # Bottom 3

    high_demand_tolls = np.mean(toll_profile[high_demand_slots])
    low_demand_tolls = np.mean(toll_profile[low_demand_slots])

    timing_score = high_demand_tolls - low_demand_tolls  # Should be positive

    print(f"\n📈 Timing Effectiveness:")
    print(f"   Average toll on high-demand slots: ${high_demand_tolls:.2f}")
    print(f"   Average toll on low-demand slots: ${low_demand_tolls:.2f}")
    print(f"   Timing score: {timing_score:.2f} (higher is better)")

    if timing_score > 0.5:
        grade = "A (Excellent timing)"
    elif timing_score > 0:
        grade = "B (Good timing)"
    elif timing_score > -0.5:
        grade = "C (Poor timing)"
    else:
        grade = "F (Backwards timing)"

    print(f"   Overall grade: {grade}")

    return timing_score

# Test with your recent results
if __name__ == "__main__":
    # Your most recent results
    departures = np.array([302, 312, 296, 282, 258, 255, 245, 227, 227, 217, 201, 190])
    tolls = np.array([0.50, 0.00, 0.15, 0.00, 0.00, 1.36, 0.00, 1.70, 0.00, 0.39, 0.81, 0.00])
    baseline_var = 1515.609

    # Analyze timing
    timing_score = analyze_toll_timing(departures, tolls)

    # Calculate shaped reward
    total_reward, var_reward, timing_reward = calculate_shaped_reward(departures, tolls, baseline_var)

    print(f"\n💰 Reward Analysis:")
    print(f"   Variance reward: {var_reward:.2f}")
    print(f"   Timing reward: {timing_reward:.2f}")
    print(f"   Total shaped reward: {total_reward:.2f}")

    print(f"\n🎯 The issue: Agent gets {timing_score:.2f} timing score (should be > 0.5)")
    print(f"   Shaped reward could help by giving immediate feedback for good timing!")