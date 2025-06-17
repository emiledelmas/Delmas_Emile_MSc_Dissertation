#!/usr/bin/env python3
"""
Debug what's actually happening in the real environment
Check the actual toll profile vs what we think we're setting
"""

import numpy as np
from sumo_env import SumoEnv

def debug_real_shifting():
    """Debug the actual shifting behavior in the real environment"""

    print("🔍 DEBUGGING REAL ENVIRONMENT SHIFTING")
    print("=" * 60)

    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["106130759", "360361373", "48290550", "4414080#0", "4402297"],
        sim_max_steps=3600,  # 1 hour
        time_slot_duration=900,  # 15 minutes
        sumo_gui=False,
        driver_flexibility_prob=0.3
    )

    # Override the shifting method to see what toll profile it's actually using
    original_shift = env._shift_vehicles_based_on_tolls

    def debug_shift(toll_values, current_slot_idx):
        print(f"\n🔍 SHIFT DEBUG:")
        print(f"   Current slot: {current_slot_idx}")
        print(f"   Toll profile: {toll_values}")
        print(f"   Current toll: {toll_values[current_slot_idx] if current_slot_idx < len(toll_values) else 'N/A'}")

        # Test the improvement calculation with actual values
        if current_slot_idx < len(toll_values):
            current_toll = toll_values[current_slot_idx]

            # Check what improvement the function would find
            search_range = 4
            best_improvement = 0
            best_slot = None

            for offset in range(-search_range, search_range + 1):
                if offset == 0:
                    continue
                target_slot = current_slot_idx + offset
                if 0 <= target_slot < len(toll_values):
                    target_toll = toll_values[target_slot]
                    improvement = current_toll - target_toll
                    print(f"      Slot {target_slot}: toll={target_toll:.3f}, improvement={improvement:.3f}")

                    if improvement > best_improvement and improvement >= 1.0:
                        best_improvement = improvement
                        best_slot = target_slot

            print(f"   Best improvement: {best_improvement:.3f} (slot {best_slot})")

            if best_improvement > 1.0:
                print(f"   ✂️ SHIFTING WILL HAPPEN!")
            else:
                print(f"   ✅ No shifting (improvement too small)")

        # Call original method
        return original_shift(toll_values, current_slot_idx)

    env._shift_vehicles_based_on_tolls = debug_shift

    # Test the problematic scenario
    print("\n🧪 Testing 'All Equal Tolls' scenario:")
    print("Setting action = [8.0] for each time slot...")

    obs, _ = env.reset()

    # Run 4 time slots with "equal" tolls
    for slot in range(4):
        action = np.array([8.0])
        print(f"\n⏰ TIME SLOT {slot + 1}/4")
        print(f"   Setting action: {action}")

        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            break

    print(f"\n📊 Final toll profile in environment:")
    print(f"   {env.current_toll_profile}")

    env.close()

if __name__ == "__main__":
    debug_real_shifting()