#!/usr/bin/env python3
"""
Test the cleaned MORL system with simplified objectives:
1. Variance reduction (traffic smoothing)
2. Revenue generation
3. Penalty for extreme tolls
"""

import numpy as np
import time
from sumo_env import SumoEnv

def test_morl_system():
    """Test the cleaned MORL reward system."""

    print("🧪 Testing Cleaned MORL System")
    print("=" * 50)

    # Create environment with MORL weights
    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["106130759", "360361373", "48290550", "4414080#0", "4402297"],
        sim_max_steps=1800,  # 30 minutes for quick test
        time_slot_duration=900,  # 15 minutes
        sumo_gui=False,
        alpha=1.0,  # Variance reduction weight
        beta=0.1,  # Revenue weight
        gamma=0.1,  # Toll penalty weight
        max_toll_value=10.0
    )

    print(f"📊 MORL Weights: α={env.alpha}, β={env.beta}, γ={env.gamma}")
    print(f"⏱️ Simulation: {env.sim_max_steps} seconds ({env.sim_max_steps/60:.1f} min)")
    print(f"🕐 Time slots: {env.num_time_slots} slots of {env.time_slot_duration} seconds each")

    # Test different toll strategies
    strategies = [
        ("No Tolls", [0.0, 0.0]),
        ("Low Tolls", [2.0, 3.0]),
        ("Medium Tolls", [5.0, 6.0]),
        ("High Tolls", [8.0, 9.0]),
        ("Extreme Tolls", [12.0, 15.0]),  # Should get penalty
        ("Variable Tolls", [1.0, 8.0])   # Mix of low and high
    ]

    results = []

    for strategy_name, tolls in strategies:
        print(f"\n🎯 Testing: {strategy_name} - {tolls}")

        obs, _ = env.reset()
        total_reward = 0.0

        start_time = time.time()

        # Run episode with the toll strategy
        for step in range(env.num_time_slots):
            # Apply toll for this time slot
            toll_action = [tolls[step % len(tolls)]]  # Cycle through tolls
            obs, reward, terminated, truncated, info = env.step(toll_action)

            if terminated or truncated:
                total_reward = reward  # Final reward
                break

        duration = time.time() - start_time

        # Get episode info
        episode_info = env.get_episode_info()

        result = {
            'strategy': strategy_name,
            'tolls': tolls,
            'reward': total_reward,
            'departures': episode_info.get('total_departures', 0),
            'variance': episode_info.get('demand_variance', 0),
            'revenue': sum(env.step_revenue_log) if env.step_revenue_log else 0,
            'vehicles_shifted': env.total_vehicles_shifted,
            'duration': duration
        }
        results.append(result)

        print(f"   📊 Departures: {result['departures']:,}")
        print(f"   📈 Variance: {result['variance']:.1f}")
        print(f"   💰 Revenue: €{result['revenue']:.1f}")
        print(f"   🔄 Vehicles shifted: {result['vehicles_shifted']}")
        print(f"   🏆 MORL Reward: {result['reward']:.2f}")
        print(f"   ⏱️ Duration: {duration:.1f}s")

    env.close()

    # Analyze results
    print(f"\n📈 MORL System Analysis:")
    print("=" * 50)

    # Find best strategies for each objective
    best_variance = min(results, key=lambda x: x['variance'])
    best_revenue = max(results, key=lambda x: x['revenue'])
    best_overall = max(results, key=lambda x: x['reward'])

    print(f"🎯 Best for Variance Reduction: {best_variance['strategy']}")
    print(f"   Variance: {best_variance['variance']:.1f}, Reward: {best_variance['reward']:.2f}")

    print(f"💰 Best for Revenue: {best_revenue['strategy']}")
    print(f"   Revenue: €{best_revenue['revenue']:.1f}, Reward: {best_revenue['reward']:.2f}")

    print(f"🏆 Best Overall MORL Score: {best_overall['strategy']}")
    print(f"   Reward: {best_overall['reward']:.2f}")
    print(f"   Variance: {best_overall['variance']:.1f}, Revenue: €{best_overall['revenue']:.1f}")

    # Check if system properly penalizes extreme tolls
    extreme_result = next(r for r in results if r['strategy'] == 'Extreme Tolls')
    medium_result = next(r for r in results if r['strategy'] == 'Medium Tolls')

    print(f"\n⚖️ Toll Penalty Check:")
    print(f"   Medium Tolls reward: {medium_result['reward']:.2f}")
    print(f"   Extreme Tolls reward: {extreme_result['reward']:.2f}")

    if extreme_result['reward'] < medium_result['reward']:
        print("   ✅ System correctly penalizes extreme tolls")
    else:
        print("   ⚠️ System may not be penalizing extreme tolls enough")

    # Check if vehicle shifting is working
    total_shifted = sum(r['vehicles_shifted'] for r in results)
    print(f"\n🔄 Vehicle Shifting:")
    print(f"   Total vehicles shifted across all tests: {total_shifted}")
    if total_shifted > 0:
        print("   ✅ Vehicle shifting system is working")
    else:
        print("   ⚠️ No vehicles were shifted - check shifting logic")

    return results

if __name__ == "__main__":
    test_morl_system()