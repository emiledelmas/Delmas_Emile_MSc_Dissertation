#!/usr/bin/env python3
"""
Simulate SUMO M50 Traffic with a Constant Fixed Toll.

This script runs the SUMO simulation with a fixed toll (e.g., €2.50)
applied consistently across all time slots. It collects demand data
(vehicles per slot) to establish a baseline for comparison against
dynamic tolling strategies.
"""

import numpy as np
import os
import sys
import time

# Ensure the sumo_env module can be found
# Assuming simulate_m50_fixed_toll.py and sumo_env.py are in the same directory (e.g., /home/veksor/Documents/RL)
# If sumo_env.py is in a subdirectory like 'RL_Utils' or similar, adjust the path.
try:
    from sumo_env import SumoEnv
except ImportError:
    # Fallback if script is run from a different location or sumo_env is elsewhere
    # This attempts to find sumo_env.py if it's in a parent directory's "RL" subfolder, or "RL" itself
    possible_paths = [
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), # Parent dir
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "RL")), # Parent/RL
        os.path.abspath(os.path.join(os.path.dirname(__file__))) # Current dir (redundant but safe)
    ]
    for path_attempt in possible_paths:
        if path_attempt not in sys.path:
            sys.path.insert(0, path_attempt)
    try:
        from sumo_env import SumoEnv
    except ImportError as e:
        print(f"❌ Critical Error: Could not import SumoEnv. Checked paths: {possible_paths}")
        print(f"Original error: {e}")
        print("Please ensure sumo_env.py is in the same directory as this script, or adjust sys.path.")
        sys.exit(1)


def run_fixed_toll_simulation(fixed_toll_value=2.50, num_episodes=10, sim_duration_seconds=1800, num_time_slots=6):
    """
    Runs SUMO simulation with a constant fixed toll.

    Args:
        fixed_toll_value (float): The constant toll to apply in each slot (in Euros).
        num_episodes (int): Number of simulation episodes to run for averaging.
        sim_duration_seconds (int): Total duration of each simulation episode in seconds.
        num_time_slots (int): Number of time slots to divide the episode into.

    Returns:
        tuple: (average_departures_per_slot, average_variance, average_revenue)
    """
    print(f"🚀 Starting fixed toll simulation: €{fixed_toll_value:.2f} constant toll.")
    print(f"Running {num_episodes} episodes...")

    workspace_root = os.getcwd()
    # The import logic for SumoEnv is handled above now.

    sumo_cfg_file_path = os.path.join(
        workspace_root, "ITSC2020_CAV_impact", "workspace", "M50_simulation.sumo.cfg"
    )
    if not os.path.exists(sumo_cfg_file_path):
        # Attempt path assuming script is inside RL directory
        sumo_cfg_file_path = os.path.join(
            os.path.dirname(workspace_root), "ITSC2020_CAV_impact", "workspace", "M50_simulation.sumo.cfg"
        )
        if not os.path.exists(sumo_cfg_file_path):
             # Fallback if running from within RL directory itself
            sumo_cfg_file_path = os.path.join(
                "..", "ITSC2020_CAV_impact", "workspace", "M50_simulation.sumo.cfg"
            )
            if not os.path.exists(sumo_cfg_file_path):
                print(f"❌ Error: SUMO config file not found at various attempted paths including '{sumo_cfg_file_path}'.")
                sys.exit(1)


    print(f"Using SUMO config: {sumo_cfg_file_path}")

    time_slot_duration = sim_duration_seconds // num_time_slots

    # Ensure max_toll_value in SumoEnv can accommodate the fixed_toll_value
    # Typically, sumo_max_toll_value is set around 5.0 or 10.0 in ppo_sumo.py,
    # so 2.50 should be fine. We'll use a default of 5.0 here.
    env_max_toll = max(5.0, fixed_toll_value + 1.0) # Ensure it's higher than fixed toll

    # Ensure SumoEnv is defined
    if 'SumoEnv' not in globals() and 'SumoEnv' not in locals():
        print("❌ Critical Error: SumoEnv class is not defined. Import failed.")
        sys.exit(1)

    env = SumoEnv(
        sumo_cfg_file=sumo_cfg_file_path,
        sumo_gui=False,
        sim_max_steps=sim_duration_seconds,
        time_slot_duration=time_slot_duration,
        driver_flexibility_prob=0.2, # Using a representative value from optimal PPO runs
        max_toll_value=env_max_toll,
        seed=int(time.time()), # Vary seed for each full run of this script
        verbose=False, # Less verbose for multiple episodes
        performance_mode=True
    )

    all_departures_per_slot = []
    all_variances = []
    all_revenues = []

    fixed_action = np.full(env.action_space.shape, fixed_toll_value, dtype=np.float32)

    for episode in range(num_episodes):
        print(f"  Running episode {episode + 1}/{num_episodes}...")
        obs, info = env.reset()
        done = False
        current_episode_departures = np.zeros(num_time_slots)

        sim_steps = 0
        while not done:
            obs, reward, terminated, truncated, info = env.step(fixed_action)
            done = terminated or truncated
            sim_steps +=1
            if sim_steps >= sim_duration_seconds: # Ensure termination
                done = True

        # Extract demand data (simplified from PPO's _extract_and_log_demand_data)
        if env.departed_vehicles_log:
            for time_sec, num_departed in env.departed_vehicles_log:
                slot_idx = int((time_sec - 1.0) / time_slot_duration) # -1 for step timing
                slot_idx = max(0, min(slot_idx, num_time_slots - 1))
                current_episode_departures[slot_idx] += num_departed

            all_departures_per_slot.append(current_episode_departures.copy())
            variance = np.var(current_episode_departures)
            all_variances.append(variance)

            revenue = np.sum(current_episode_departures * fixed_toll_value)
            all_revenues.append(revenue)
            print(f"    Ep {episode+1}: Demand: {current_episode_departures.astype(int)}, Var: {variance:.2f}, Rev: €{revenue:.2f}")
        else:
            print(f"    Ep {episode+1}: No vehicles departed.")
            all_departures_per_slot.append(np.zeros(num_time_slots)) # Log zeros if no departures
            all_variances.append(0)
            all_revenues.append(0)


    env.close()

    if not all_departures_per_slot:
        print("No data collected from simulations.")
        return np.zeros(num_time_slots), 0, 0

    avg_departures = np.mean(all_departures_per_slot, axis=0)
    avg_variance = np.mean(all_variances)
    avg_revenue = np.mean(all_revenues)

    print("\n📊 Fixed Toll Simulation Summary:")
    print(f"  Average Departures per Slot: {avg_departures.round(1)}")
    print(f"  Average Variance: {avg_variance:.2f}")
    print(f"  Average Revenue: €{avg_revenue:.2f}")

    return avg_departures, avg_variance, avg_revenue

if __name__ == "__main__":
    # Run with default values: €2.50 fixed toll, 10 episodes
    # For a more stable baseline, num_episodes could be increased (e.g., to 20-30)
    # but 10 should give a reasonable estimate.
    avg_demand, avg_var, avg_rev = run_fixed_toll_simulation(fixed_toll_value=2.50, num_episodes=10)

    # Save results to a file for the visualization script to use
    output_data = {
        "baseline_type": "Constant M50 Fixed Toll",
        "fixed_toll_value_euro": 2.50,
        "avg_departures_per_slot": avg_demand.tolist(),
        "avg_variance": avg_var,
        "avg_revenue_euro": avg_rev,
        "num_episodes_for_avg": 10
    }
    try:
        import json
        with open("fixed_toll_baseline_results.json", "w") as f:
            json.dump(output_data, f, indent=4)
        print(f"Saved baseline results to 'fixed_toll_baseline_results.json'")
    except Exception as e:
        print(f"Error saving results to JSON: {e}")

    print("\n✅ Simulation complete.")