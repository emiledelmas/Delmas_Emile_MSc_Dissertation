#!/usr/bin/env python3
"""
Test Toll Mechanism - Verify if tolls actually affect vehicle departure patterns
"""

import torch
import numpy as np
from sumo_env import SumoEnv
from ppo_components.ppo_agent import PPO
from smart_training_with_full_evaluation import create_training_environment, run_training_episode

def test_toll_mechanism():
    """Test if tolls actually affect vehicle departure patterns."""

    print("🔍 TESTING TOLL MECHANISM")
    print("=" * 50)

    # Test 1: No tolls (baseline)
    print("\n1️⃣ BASELINE TEST (No Tolls)")
    env = create_training_environment("morning_peak", 2.0)

    obs, _ = env.reset()
    total_reward = 0.0
    step_count = 0

    # Run with zero tolls
    while True:
        zero_action = np.zeros(env.action_space.shape)  # No tolls
        next_obs, reward, terminated, truncated, info = env.step(zero_action)

        total_reward += reward
        step_count += 1
        obs = next_obs

        if terminated or truncated:
            break

    # Get baseline results
    baseline_info = env.get_episode_info()
    baseline_departures = baseline_info['total_departures']
    baseline_variance = baseline_info['demand_variance']
    baseline_shifted = baseline_info['num_vehicles_shifted']

    print(f"   📊 Baseline Results:")
    print(f"      Total departures: {baseline_departures}")
    print(f"      Demand variance: {baseline_variance:.2f}")
    print(f"      Vehicles shifted: {baseline_shifted}")
    print(f"      Total reward: {total_reward:.3f}")

    env.close()

    # Test 2: High tolls
    print("\n2️⃣ HIGH TOLLS TEST")
    env = create_training_environment("morning_peak", 2.0)

    obs, _ = env.reset()
    total_reward = 0.0
    step_count = 0

    # Run with high tolls
    while True:
        # Apply high tolls to early slots to encourage shifting
        high_toll_action = np.zeros(env.action_space.shape)
        high_toll_action[0:4] = 8.0  # High tolls on first 4 slots
        high_toll_action[4:8] = 1.0  # Low tolls on next 4 slots

        next_obs, reward, terminated, truncated, info = env.step(high_toll_action)

        total_reward += reward
        step_count += 1
        obs = next_obs

        if terminated or truncated:
            break

    # Get high toll results
    toll_info = env.get_episode_info()
    toll_departures = toll_info['total_departures']
    toll_variance = toll_info['demand_variance']
    toll_shifted = toll_info['num_vehicles_shifted']
    toll_revenue = toll_info['total_revenue']

    print(f"   📊 High Toll Results:")
    print(f"      Total departures: {toll_departures}")
    print(f"      Demand variance: {toll_variance:.2f}")
    print(f"      Vehicles shifted: {toll_shifted}")
    print(f"      Total revenue: {toll_revenue:.2f}")
    print(f"      Total reward: {total_reward:.3f}")

    env.close()

    # Test 3: Check if environment has shifting capability
    print("\n3️⃣ ENVIRONMENT CAPABILITY CHECK")
    env = create_training_environment("morning_peak", 2.0)

    print(f"   Driver flexibility probability: {env.driver_flexibility_prob}")
    print(f"   Max toll value: {env.max_toll_value}")
    print(f"   Time slot duration: {env.time_slot_duration}")
    print(f"   Number of time slots: {env.num_time_slots}")
    print(f"   Toll edge IDs: {env.toll_edge_ids}")

    # Check if shifting queues exist
    if hasattr(env, 'shifted_vehicle_dispatch_queues'):
        print(f"   Shift queues initialized: ✅ ({len(env.shifted_vehicle_dispatch_queues)} slots)")
    else:
        print(f"   Shift queues initialized: ❌")

    # Check if demand shift effects tracking exists
    if hasattr(env, 'demand_shift_effects'):
        print(f"   Demand shift tracking: ✅")
    else:
        print(f"   Demand shift tracking: ❌ (will be created during simulation)")

    env.close()

    # Compare results
    print("\n📊 COMPARISON ANALYSIS:")

    departure_diff = toll_departures - baseline_departures
    variance_diff = toll_variance - baseline_variance

    print(f"   Departure difference: {departure_diff:+d} vehicles")
    print(f"   Variance difference: {variance_diff:+.2f}")
    print(f"   Vehicles shifted (high toll): {toll_shifted}")
    print(f"   Revenue generated: ${toll_revenue:.2f}")

    # Assessment
    if toll_shifted > 0:
        print("\n✅ TOLL MECHANISM IS WORKING!")
        print(f"   {toll_shifted} vehicles shifted due to tolls")
        if abs(variance_diff) > 1.0:
            print(f"   Variance changed by {variance_diff:+.2f} - tolls affecting demand pattern")
        else:
            print(f"   Variance change minimal ({variance_diff:+.2f}) - limited impact")
    else:
        print("\n❌ TOLL MECHANISM NOT WORKING!")
        print("   No vehicles shifted despite high tolls")
        print("   Possible issues:")
        print("   - Driver flexibility too low")
        print("   - Toll application not working")
        print("   - Vehicle generation timing issues")
        print("   - Shifting logic not triggered")

    # Additional diagnostics
    if toll_revenue > 0:
        print(f"\n💰 Revenue generated: ${toll_revenue:.2f} - tolls are being applied")
    else:
        print(f"\n💰 No revenue generated - tolls may not be applied to vehicles")

    print("\n" + "=" * 50)
    print("🎯 TOLL MECHANISM TEST COMPLETE")
    print("=" * 50)

if __name__ == "__main__":
    test_toll_mechanism()