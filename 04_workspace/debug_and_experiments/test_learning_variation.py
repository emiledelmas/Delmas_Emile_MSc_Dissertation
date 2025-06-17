#!/usr/bin/env python3
"""
Test Learning Variation - Verify different toll policies produce different results
"""

import numpy as np
import sys
sys.path.append('.')
from sumo_env import SumoEnv

def test_variation():
    print("🧪 TESTING LEARNING VARIATION")
    print("=" * 50)

    # Test different toll policies
    policies = {
        "No Tolls": np.zeros(96),
        "Early High": np.array([8.0, 8.0, 5.0, 2.0] + [0.0] * 92),
        "Late High": np.array([0.0, 0.0, 2.0, 5.0, 8.0, 8.0] + [0.0] * 90),
        "Uniform High": np.array([5.0] * 8 + [0.0] * 88)
    }

    results = {}

    for policy_name, action in policies.items():
        print(f"\n🚦 Testing: {policy_name}")

        try:
            env = SumoEnv(
                sumo_cfg_file="../ITS/workspace/m50_morning_peak.sumocfg",
                sumo_gui=False,
                port=4000,
                toll_edge_ids=['106130759', '360361373', '48290550', '4414080#0', '4402297'],
                sim_max_steps=7200,
                time_slot_duration=900,
                driver_flexibility_prob=0.3,
                max_toll_value=10.0
            )

            obs, info = env.reset()
            obs, reward, terminated, truncated, info = env.step(action)

            # Run until end
            while not (terminated or truncated):
                obs, reward, terminated, truncated, info = env.step(None)

            final_info = env.get_episode_info()
            results[policy_name] = {
                'departures': final_info['total_departures'],
                'variance': final_info['demand_variance'],
                'shifted': env.total_vehicles_shifted,
                'reward': reward
            }

            env.close()

            print(f"   Departures: {results[policy_name]['departures']}")
            print(f"   Variance: {results[policy_name]['variance']:.2f}")
            print(f"   Shifted: {results[policy_name]['shifted']}")

        except Exception as e:
            print(f"   ❌ Error: {e}")
            results[policy_name] = None

    # Analyze variation
    print("\n📊 VARIATION ANALYSIS:")
    print("=" * 50)

    variances = []
    departures = []
    shifts = []

    for policy_name, result in results.items():
        if result:
            variances.append(result['variance'])
            departures.append(result['departures'])
            shifts.append(result['shifted'])
            print(f"{policy_name:12}: Var={result['variance']:8.2f}, Dep={result['departures']:4d}, Shift={result['shifted']:2d}")

    if len(variances) > 1:
        var_range = max(variances) - min(variances)
        dep_range = max(departures) - min(departures)
        shift_range = max(shifts) - min(shifts)

        print(f"\n🎯 VARIATION RANGES:")
        print(f"   Variance range: {var_range:.2f}")
        print(f"   Departure range: {dep_range}")
        print(f"   Shift range: {shift_range}")

        if var_range > 100:
            print("✅ SIGNIFICANT VARIANCE VARIATION - Agent will learn!")
        else:
            print("⚠️  Limited variance variation - may need tuning")

        if shift_range > 5:
            print("✅ GOOD SHIFTING VARIATION - Tolls are effective!")
        else:
            print("⚠️  Limited shifting - may need higher flexibility")

if __name__ == "__main__":
    test_variation()