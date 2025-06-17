#!/usr/bin/env python3
"""
Test the Fixed Reward Function
Tests that the agent can no longer cheat by eliminating traffic
"""

import numpy as np
import sys
import os

# Mock the SumoEnv reward calculation to test it
class MockSumoEnv:
    def __init__(self):
        self.sim_max_steps = 86400  # 24 hours
        self.num_time_slots = 96
        self.departed_vehicles_log = []

    def _calculate_reward(self):
        """
        The FIXED reward calculation that prevents traffic elimination
        """
        if not self.departed_vehicles_log:
            return 0.0

        # Aggregate departures per time slot for the entire episode
        departures_per_slot = np.zeros(self.num_time_slots)
        for _, count, slot_idx in self.departed_vehicles_log:
            if 0 <= slot_idx < self.num_time_slots:
                departures_per_slot[slot_idx] += count

        total_departures = np.sum(departures_per_slot)
        if total_departures < 10:  # Not enough vehicles to evaluate
            return 0.0

        # Calculate variance of departures across all time slots
        demand_variance = np.var(departures_per_slot)

        # FIXED: Balanced reward that prevents traffic elimination

        # Expected throughput based on sim duration (rough baseline)
        expected_departures = self.sim_max_steps / 10.0  # Expect ~1 departure per 10 seconds
        throughput_ratio = total_departures / expected_departures

        # Penalize heavily if throughput is too low (prevents traffic elimination)
        if throughput_ratio < 0.5:  # Less than 50% of expected traffic
            throughput_penalty = -1000.0 * (0.5 - throughput_ratio)  # Heavy penalty
        else:
            throughput_penalty = 0.0

        # Variance reward: only positive if we have reasonable throughput
        if throughput_ratio >= 0.5:
            variance_reward = 100.0 / (1.0 + demand_variance * 0.01)  # Reduced from 1000
        else:
            variance_reward = 0.0  # No variance reward if traffic is too low

        # Throughput bonus: reward maintaining traffic levels
        throughput_bonus = min(throughput_ratio * 100.0, 200.0)  # Up to 200 points for good throughput

        final_reward = variance_reward + throughput_bonus + throughput_penalty

        print(f"   📊 Test reward calculation:")
        print(f"      Demand variance: {demand_variance:.1f}")
        print(f"      Total departures: {total_departures}")
        print(f"      Expected departures: {expected_departures:.1f}")
        print(f"      Throughput ratio: {throughput_ratio:.3f}")
        print(f"      Variance reward: {variance_reward:.2f}")
        print(f"      Throughput bonus: {throughput_bonus:.2f}")
        print(f"      Throughput penalty: {throughput_penalty:.2f}")
        print(f"      Final reward: {final_reward:.2f}")

        return float(final_reward)

def test_scenarios():
    """Test different traffic scenarios"""

    env = MockSumoEnv()

    print("🧪 TESTING REWARD FUNCTION FIXES")
    print("=" * 60)

    # Scenario 1: The agent's current strategy (very few cars)
    print("\n❌ BAD SCENARIO: Traffic Elimination (Agent's Current Strategy)")
    print("-" * 60)
    env.departed_vehicles_log = []
    # Simulate very low traffic (like current agent: 10,381 total)
    for slot in range(96):
        departures = np.random.poisson(108)  # ~108 per slot = 10,381 total
        env.departed_vehicles_log.append((slot * 900, departures, slot))

    bad_reward = env._calculate_reward()
    print(f"   🎯 Reward: {bad_reward:.2f}")

    # Scenario 2: Good traffic smoothing (maintains throughput)
    print("\n✅ GOOD SCENARIO: Traffic Smoothing (Target Strategy)")
    print("-" * 60)
    env.departed_vehicles_log = []
    # Simulate proper traffic levels with good smoothing
    baseline_per_slot = 334140 / 96  # ~3480 per slot from baseline
    for slot in range(96):
        # Add small variance to simulate smoothed traffic
        departures = int(baseline_per_slot + np.random.normal(0, 200))  # Low variance
        departures = max(departures, 0)
        env.departed_vehicles_log.append((slot * 900, departures, slot))

    good_reward = env._calculate_reward()
    print(f"   🎯 Reward: {good_reward:.2f}")

    # Scenario 3: High variance (baseline-like traffic)
    print("\n⚠️ BASELINE SCENARIO: High Variance Traffic")
    print("-" * 60)
    env.departed_vehicles_log = []
    # Simulate baseline with high variance (peaks and valleys)
    for slot in range(96):
        hour = slot / 4  # Convert slot to hour
        if 7 <= hour <= 9 or 17 <= hour <= 19:  # Peak hours
            departures = int(baseline_per_slot * 2 + np.random.normal(0, 500))
        else:  # Off-peak
            departures = int(baseline_per_slot * 0.5 + np.random.normal(0, 100))
        departures = max(departures, 0)
        env.departed_vehicles_log.append((slot * 900, departures, slot))

    baseline_reward = env._calculate_reward()
    print(f"   🎯 Reward: {baseline_reward:.2f}")

    # Scenario 4: Complete traffic elimination (worst case)
    print("\n💀 WORST SCENARIO: Complete Traffic Elimination")
    print("-" * 60)
    env.departed_vehicles_log = []
    # Simulate almost no traffic
    for slot in range(96):
        departures = np.random.poisson(5)  # Very few cars
        env.departed_vehicles_log.append((slot * 900, departures, slot))

    worst_reward = env._calculate_reward()
    print(f"   🎯 Reward: {worst_reward:.2f}")

    print("\n🎯 REWARD COMPARISON SUMMARY:")
    print("=" * 60)
    print(f"❌ Current Agent Strategy (Low Traffic):     {bad_reward:>8.2f}")
    print(f"✅ Good Traffic Smoothing (Target):         {good_reward:>8.2f}")
    print(f"⚠️ Baseline High Variance:                 {baseline_reward:>8.2f}")
    print(f"💀 Complete Elimination:                   {worst_reward:>8.2f}")

    print("\n🔍 ANALYSIS:")
    if good_reward > bad_reward:
        print("✅ FIXED! Good traffic smoothing now beats traffic elimination")
    else:
        print("❌ Still broken - traffic elimination still gets higher reward")

    if worst_reward < bad_reward:
        print("✅ GOOD! Complete elimination gets heavily penalized")
    else:
        print("❌ Problem - elimination not penalized enough")

    return good_reward, bad_reward, baseline_reward, worst_reward

if __name__ == "__main__":
    test_scenarios()