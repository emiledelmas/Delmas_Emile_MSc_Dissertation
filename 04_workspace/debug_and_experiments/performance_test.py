#!/usr/bin/env python3
"""
Quick Performance Test for Optimized SUMO Environment
"""

import time
import numpy as np
from sumo_env import SumoEnv

def test_environment_speed():
    """Test the speed of a single episode with optimizations."""

    print("🧪 Testing optimized SUMO environment performance...")

    # Create environment (shorter duration for quick test)
    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["106130759", "360361373", "48290550", "4414080#0", "4402297"],
        sim_max_steps=3600,  # 1 hour simulation for speed test
        time_slot_duration=900,  # 15-minute slots
        sumo_gui=False
    )

    print(f"   📊 Simulation: 1 hour ({env.sim_max_steps} seconds)")
    print(f"   🕐 Time slots: {env.num_time_slots}")
    print(f"   🎯 Expected steps: {env.num_time_slots}")

    start_time = time.time()

    try:
        # Reset environment
        obs, _ = env.reset()
        total_reward = 0.0
        step_count = 0

        # Run simulation
        while True:
            # Simple action: random toll between 0-5
            action = np.array([np.random.uniform(0, 5)])

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step_count += 1

            if terminated or truncated:
                break

        end_time = time.time()
        duration = end_time - start_time

        print(f"\n✅ Performance Test Results:")
        print(f"   ⏱️ Total time: {duration:.1f} seconds")
        print(f"   🎯 Steps completed: {step_count}")
        print(f"   ⚡ Time per step: {duration/step_count:.1f}s")
        print(f"   🎖️ Final reward: {total_reward:.2f}")
        print(f"   🚗 Total departures: {info.get('total_departures', 'N/A')}")

        # Performance assessment
        if duration < 60:
            print(f"   🚀 EXCELLENT! Much faster than before")
        elif duration < 120:
            print(f"   ✅ GOOD! Significant improvement")
        else:
            print(f"   ⚠️ Still slow, may need more optimization")

    except Exception as e:
        print(f"   ❌ Error during test: {e}")
    finally:
        env.close()

if __name__ == "__main__":
    test_environment_speed()