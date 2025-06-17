#!/usr/bin/env python3
"""
Diagnose Vehicle Loss in Shifting Mechanism
Trace exactly where vehicles are being lost
"""

import numpy as np
from sumo_env import SumoEnv

def diagnostic_run():
    """Run a short simulation with detailed vehicle tracking"""

    print("🔍 DIAGNOSING VEHICLE LOSS")
    print("=" * 50)

    # Create environment for 1 hour simulation
    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["106130759", "360361373", "48290550", "4414080#0", "4402297"],
        sim_max_steps=3600,  # 1 hour
        time_slot_duration=900,  # 15 minutes
        sumo_gui=False,
        driver_flexibility_prob=0.5  # High flexibility to see shifting
    )

    # Add diagnostic tracking
    total_vehicles_removed = 0
    total_vehicles_re_added = 0
    failed_re_additions = 0

    # Track the shifting mechanism
    original_shift_method = env._shift_vehicles_based_on_tolls
    original_dispatch_method = env._dispatch_shifted_vehicles

    def tracking_shift_method(toll_values, current_slot_idx):
        nonlocal total_vehicles_removed

        if current_slot_idx >= len(toll_values):
            return

        current_toll = toll_values[current_slot_idx]
        if current_toll < 2.0:
            return

        print(f"   🚗 Shift check at slot {current_slot_idx}, toll: {current_toll:.2f}")

        try:
            import traci
            traci.switch(env.connection_id)
            loaded_vehicles = traci.vehicle.getLoadedIDList()
            vehicles_before = len(loaded_vehicles)

            # Call original method
            original_shift_method(toll_values, current_slot_idx)

            # Check what happened
            loaded_vehicles_after = traci.vehicle.getLoadedIDList()
            vehicles_after = len(loaded_vehicles_after)
            removed_count = vehicles_before - vehicles_after

            if removed_count > 0:
                total_vehicles_removed += removed_count
                print(f"      ❌ Removed {removed_count} vehicles (Total removed: {total_vehicles_removed})")
                print(f"      📋 Scheduled for later: {len(env.shifted_vehicles.get(env.current_sim_step + 1800, []))}")

        except Exception as e:
            print(f"      ⚠️ Error in shift tracking: {e}")

    def tracking_dispatch_method(current_time):
        nonlocal total_vehicles_re_added, failed_re_additions

        if current_time in env.shifted_vehicles:
            vehicles_to_add = env.shifted_vehicles[current_time]
            vehicles_scheduled = len(vehicles_to_add)

            print(f"   📥 Attempting to re-add {vehicles_scheduled} vehicles at time {current_time}")

            # Call original method
            original_dispatch_method(current_time)

            # Check if vehicles were actually added
            try:
                import traci
                traci.switch(env.connection_id)

                # Count successful additions (this is approximate)
                if current_time in env.shifted_vehicles:
                    # Still in queue = failed to add
                    still_in_queue = len(env.shifted_vehicles[current_time])
                    successful_additions = vehicles_scheduled - still_in_queue
                else:
                    # Queue cleared = assume all successful
                    successful_additions = vehicles_scheduled

                total_vehicles_re_added += successful_additions
                failed_re_additions += (vehicles_scheduled - successful_additions)

                print(f"      ✅ Successfully re-added: {successful_additions}")
                if successful_additions < vehicles_scheduled:
                    print(f"      ❌ Failed to re-add: {vehicles_scheduled - successful_additions}")

            except Exception as e:
                print(f"      ⚠️ Error tracking re-additions: {e}")

    # Monkey patch the methods
    env._shift_vehicles_based_on_tolls = tracking_shift_method
    env._dispatch_shifted_vehicles = tracking_dispatch_method

    # Run simulation
    obs, _ = env.reset()

    print(f"🚀 Starting diagnostic simulation...")
    print(f"📊 Initial vehicles in system...")

    step_count = 0
    while step_count < 4:  # 4 time slots = 1 hour
        # Apply high tolls to trigger shifting
        action = np.array([8.0])  # High toll

        print(f"\n⏰ Time Slot {step_count + 1}/4 (Action: toll={action[0]:.1f})")

        obs, reward, terminated, truncated, info = env.step(action)
        step_count += 1

        if terminated or truncated:
            break

    env.close()

    print(f"\n📊 VEHICLE LOSS ANALYSIS:")
    print(f"=" * 50)
    print(f"🚗 Total vehicles removed: {total_vehicles_removed}")
    print(f"✅ Total vehicles re-added: {total_vehicles_re_added}")
    print(f"❌ Failed re-additions: {failed_re_additions}")
    print(f"💀 Net vehicles lost: {total_vehicles_removed - total_vehicles_re_added}")

    loss_percentage = 0
    if total_vehicles_removed > 0:
        loss_percentage = ((total_vehicles_removed - total_vehicles_re_added) / total_vehicles_removed) * 100

    print(f"📉 Vehicle loss rate: {loss_percentage:.1f}%")

    if loss_percentage > 10:
        print(f"\n🚨 CRITICAL ISSUE: High vehicle loss rate!")
        print(f"   The shifting mechanism is losing vehicles permanently.")
        print(f"   This explains why total traffic dropped from 334k to 10k!")
    else:
        print(f"\n✅ Vehicle shifting appears to be working correctly.")

    return {
        'removed': total_vehicles_removed,
        're_added': total_vehicles_re_added,
        'failed': failed_re_additions,
        'loss_rate': loss_percentage
    }

if __name__ == "__main__":
    diagnostic_run()