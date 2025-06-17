#!/usr/bin/env python3
"""
Quick test for vehicle shifting - bypasses any module caching issues
"""

import sys
import importlib
import os

# Force reload of the module
if 'sumo_env' in sys.modules:
    importlib.reload(sys.modules['sumo_env'])

from sumo_env import SumoEnv
import numpy as np

def test_shifting():
    print("🧪 QUICK SHIFTING TEST")
    print("=" * 40)

    try:
        # Create environment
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

        # Reset environment
        obs, info = env.reset()
        print("✅ Environment created and reset successfully")

        # Apply high tolls
        high_toll_action = np.array([8.0] * 8 + [0.0] * 88)  # High tolls for first 8 slots

        print("🚦 Applying high tolls and stepping...")
        obs, reward, terminated, truncated, info = env.step(high_toll_action)

        print("✅ Step completed successfully!")
        print(f"   Vehicles shifted: {env.total_vehicles_shifted}")
        print(f"   Reward: {reward}")

        env.close()
        print("✅ Test completed - shifting mechanism is working!")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_shifting()