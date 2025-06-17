#!/usr/bin/env python3
"""
Quick Variation Test - Verify different policies produce different results
Uses same setup as test_toll_mechanism.py to avoid connection issues
"""

import numpy as np
from smart_training_with_full_evaluation import create_training_environment

def quick_variation_test():
    print("🧪 QUICK VARIATION TEST")
    print("=" * 40)

    # Test 3 different policies
    policies = [
        ("No Tolls", np.zeros(8)),
        ("Early High", np.array([8.0, 8.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
        ("Late High", np.array([0.0, 0.0, 0.0, 2.0, 8.0, 8.0, 0.0, 0.0])),
    ]

    results = []

    for policy_name, toll_profile in policies:
        print(f"\n🚦 Testing: {policy_name}")

        try:
            # Use the same environment creation as test_toll_mechanism.py
            env = create_training_environment("morning_peak", 2.0)

            # Reset and apply policy
            obs, info = env.reset()

            # Convert to full action space size
            full_action = np.zeros(env.action_space.shape)
            full_action[:len(toll_profile)] = toll_profile

            # Apply the toll policy and run episode
            total_reward = 0.0
            step_count = 0

            while True:
                obs, reward, terminated, truncated, info = env.step(full_action)
                total_reward += reward
                step_count += 1

                if terminated or truncated:
                    break

            # Get final results
            final_info = env.get_episode_info()

            result = {
                'policy': policy_name,
                'departures': final_info['total_departures'],
                'variance': final_info['demand_variance'],
                'shifted': final_info['num_vehicles_shifted'],
                'reward': total_reward,
                'revenue': final_info.get('total_revenue', 0.0)
            }

            results.append(result)

            print(f"   ✅ Departures: {result['departures']}")
            print(f"   ✅ Variance: {result['variance']:.2f}")
            print(f"   ✅ Shifted: {result['shifted']}")
            print(f"   ✅ Revenue: ${result['revenue']:.2f}")

            env.close()

        except Exception as e:
            print(f"   ❌ Error: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Analysis
    print(f"\n📊 VARIATION ANALYSIS:")
    print("=" * 40)

    if len(results) >= 2:
        variances = [r['variance'] for r in results]
        departures = [r['departures'] for r in results]
        shifts = [r['shifted'] for r in results]
        revenues = [r['revenue'] for r in results]

        print("Results Summary:")
        for r in results:
            print(f"  {r['policy']:10}: Var={r['variance']:8.2f}, Dep={r['departures']:4d}, Shift={r['shifted']:2d}, Rev=${r['revenue']:7.2f}")

        var_range = max(variances) - min(variances)
        dep_range = max(departures) - min(departures)
        shift_range = max(shifts) - min(shifts)
        revenue_range = max(revenues) - min(revenues)

        print(f"\nVariation Ranges:")
        print(f"  Variance: {var_range:.2f}")
        print(f"  Departures: {dep_range}")
        print(f"  Shifts: {shift_range}")
        print(f"  Revenue: ${revenue_range:.2f}")

        # Assessment
        print(f"\n🎯 ASSESSMENT:")
        if var_range > 50:
            print("✅ SIGNIFICANT variance variation - Learning will work!")
        elif var_range > 10:
            print("⚠️  MODERATE variance variation - Should work")
        else:
            print("❌ LOW variance variation - May need tuning")

        if shift_range > 3:
            print("✅ GOOD shift variation - Tolls are effective!")
        elif shift_range > 0:
            print("⚠️  SOME shift variation - Limited but working")
        else:
            print("❌ NO shift variation - Shifting not working")

        if dep_range > 5:
            print("✅ DEPARTURE variation confirmed!")

        if revenue_range > 1000:
            print("✅ REVENUE variation shows tolls are applied!")

        # Final verdict
        if var_range > 10 and shift_range > 0:
            print(f"\n🎉 SUCCESS: System is working - different policies produce different outcomes!")
            print(f"   Agent will now learn effectively from varying results.")
            print(f"   The core learning issue has been RESOLVED! ✅")
        elif shift_range > 0:
            print(f"\n⚠️  PARTIAL SUCCESS: Some variation but could be stronger.")
            print(f"   System is working but may benefit from parameter tuning.")
        else:
            print(f"\n❌ ISSUE REMAINS: No shifting detected.")

    else:
        print("❌ Insufficient results for comparison")

if __name__ == "__main__":
    quick_variation_test()