#!/usr/bin/env python3
"""
Plots the baseline demand (departed vehicles over time) from the SUMO simulation
without any PPO agent intervention.
"""

import sys
import os
sys.path.append(os.getcwd())

import numpy as np
import matplotlib.pyplot as plt
from sumo_env import SumoEnv
import argparse

def get_baseline_demand_data(sumo_cfg_file_path, sim_duration_seconds=1800, seed=42):
    """
    Runs the SUMO simulation without an active tolling policy to collect
    baseline departed vehicle data.

    Args:
        sumo_cfg_file_path (str): Path to the SUMO configuration file.
        sim_duration_seconds (int): Total simulation duration in seconds.
        seed (int): Random seed for reproducibility.

    Returns:
        list: A list of tuples (time_sec, num_departed_vehicles), or None if error.
    """
    print(f"🌿 Initializing SUMO environment for baseline demand...")
    print(f"   Config: {sumo_cfg_file_path}")
    print(f"   Duration: {sim_duration_seconds}s")

    try:
        # Initialize environment with no active MORL objectives (alpha, beta, gamma = 0)
        # and default/no-op tolling.
        env = SumoEnv(
            sumo_cfg_file=sumo_cfg_file_path,
            sumo_gui=False, # No GUI needed for data collection
            sim_max_steps=sim_duration_seconds, # Duration in simulation seconds
            time_slot_duration=300, # Standard, though not critical for this script
            driver_flexibility_prob=0.2, # Standard
            max_toll_value=0.0, # Ensure no tolls are applied by default
            seed=seed,
            alpha=0.0, # No traffic smoothing objective
            beta=0.0,  # No revenue objective
            gamma=0.0  # No toll penalty
        )
        print("   ✅ Environment initialized.")

        obs, info = env.reset()
        done = False
        current_step = 0
        max_steps = sim_duration_seconds // env.sim_step_length # Convert duration to steps

        print(f"🚀 Running simulation for {max_steps} steps...")
        while not done and current_step < max_steps:
            # Take a neutral or no-op action.
            # For this environment, action is toll levels. Setting to 0 means no tolls.
            action = np.zeros(env.action_space.shape)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            current_step += 1
            if current_step % (max_steps // 10) == 0: # Print progress
                 print(f"   ...step {current_step}/{max_steps} ({current_step/max_steps*100:.0f}%)")


        print("   🏁 Simulation finished.")

        departed_log = list(env.departed_vehicles_log) # Make a copy
        env.close()
        print(f"   📊 Collected {len(departed_log)} data points for departed vehicles.")
        return departed_log

    except Exception as e:
        print(f"   ❌ Error during simulation: {e}")
        import traceback
        traceback.print_exc()
        if 'env' in locals():
            try:
                env.close()
            except:
                pass
        return None

def plot_demand_over_time(demand_data, output_filename="baseline_demand_plot.png"):
    """
    Plots the number of departed vehicles over time.

    Args:
        demand_data (list): List of (time_sec, num_departed_vehicles) tuples.
        output_filename (str): Name of the file to save the plot.
    """
    if not demand_data:
        print("   ⚠️ No demand data to plot.")
        return

    times = [entry[0] for entry in demand_data]
    departures = [entry[1] for entry in demand_data]

    plt.figure(figsize=(12, 6))
    plt.plot(times, departures, marker='o', linestyle='-', markersize=4, alpha=0.7, label="Departed Vehicles per Sim Step")

    # Calculate and plot cumulative departures
    cumulative_departures = np.cumsum(departures)
    ax2 = plt.gca().twinx()
    ax2.plot(times, cumulative_departures, color='red', linestyle='--', alpha=0.5, label="Cumulative Departed Vehicles")
    ax2.set_ylabel("Cumulative Departed Vehicles", color='red')
    ax2.tick_params(axis='y', labelcolor='red')

    plt.title("Baseline Traffic Demand Over Time (No Tolling)")
    plt.xlabel("Simulation Time (seconds)")
    plt.ylabel("Departed Vehicles per Simulation Step")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="upper left")
    ax2.legend(loc="center left")

    plt.tight_layout()
    plt.savefig(output_filename)
    print(f"   🖼️ Plot saved to {output_filename}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot baseline SUMO demand.")
    parser.add_argument(
        "--duration",
        type=int,
        default=1800,
        help="Simulation duration in seconds (default: 1800s, i.e. 30 mins)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="baseline_demand_plot.png",
        help="Output filename for the plot (default: baseline_demand_plot.png)",
    )
    args = parser.parse_args()

    print("📈 Starting Baseline Demand Plotting Script")
    print("==========================================")

    workspace_root = os.getcwd()
    sumo_cfg_file = os.path.join(
        workspace_root, "ITSC2020_CAV_impact", "workspace", "M50_simulation.sumo.cfg"
    )

    if not os.path.exists(sumo_cfg_file):
        print(f"❌ Critical Error: SUMO config file not found at '{sumo_cfg_file}'.")
        print("   Please ensure the path is correct and the file exists.")
        sys.exit(1)

    demand_log = get_baseline_demand_data(sumo_cfg_file, sim_duration_seconds=args.duration)

    if demand_log:
        plot_demand_over_time(demand_log, output_filename=args.output)
    else:
        print("❌ Could not generate plot due to errors in data collection.")

    print("==========================================")
    print("✅ Script finished.")