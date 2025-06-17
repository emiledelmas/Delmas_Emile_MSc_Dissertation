#!/usr/bin/env python3
"""
Evaluate a trained PPO agent and generate a demand plot.
"""
import os
import sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from gymnasium import spaces

# Add workspace to path to import local modules
sys.path.append(os.getcwd())
from sumo_env import SumoEnv
from ppo_components import PPO

# --- CONFIGURATION ---
# Robust paths calculated from the script's location
script_dir = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(script_dir, "best_production_model.pt")
OUTPUT_PLOT_PATH = os.path.join(script_dir, "generated_outputs/demand_comparison_plot.png")
os.makedirs(os.path.dirname(OUTPUT_PLOT_PATH), exist_ok=True)

# --- Hard-coded configuration for the 96-slot model ---
TIME_COMPRESSION_RATIO = 480.0
EPISODE_DURATION_HOURS = 24.0 # RESTORED: Back to the full 24-hour cycle
TIME_SLOT_DURATION_MINUTES = 15.0

def create_environment():
    """Create the SUMO environment for evaluation based on the new 96-slot config."""
    print("Configuring environment for 24-hour run (180 slots - temporary fix)...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sumo_cfg = os.path.join(script_dir, "ITS", "workspace", "M50_simulation.sumo.cfg")

    if not os.path.exists(sumo_cfg):
        # Fallback for running from project root
        project_root_path = os.path.join(os.getcwd(), "04_workspace", "ITS", "workspace", "M50_simulation.sumo.cfg")
        if os.path.exists(project_root_path):
            sumo_cfg = project_root_path
        else:
            raise FileNotFoundError(f"SUMO config not found in standard paths: {sumo_cfg} or {project_root_path}")

    episode_seconds = EPISODE_DURATION_HOURS * 3600
    sim_max_steps = int(episode_seconds / TIME_COMPRESSION_RATIO)
    # FORCING 180 slots to match the buggy training run
    slot_seconds = 1.0

    env = SumoEnv(
        sumo_cfg_file=sumo_cfg,
        sumo_gui=False,
        sim_max_steps=sim_max_steps,
        time_slot_duration=slot_seconds,
        driver_flexibility_prob=0.3,
        max_toll_value=15.0, # Match the value from the corrected training script
        alpha=1.0, beta=0.1, gamma=0.05
    )
    return env

def load_agent(env, state_dict):
    """Load the PPO agent and the trained model weights."""
    print("Configuring agent for 96-slot model...")
    agent = PPO(
        gamma=0.99,
        lamb=0.95,
        eps_clip=0.2,
        K_epochs=8,
        observation_space=env.observation_space,
        action_space=env.action_space,
        num_cells=256,
        layer_num=4,
        actor_lr=5e-5,
        critic_lr=1e-4,
        memory_size=2048,
        minibatch_size=128,
        max_training_iter=1,
        cal_total_loss=True,
        c1=1.0, c2=0.01,
        early_stop=False,
        kl_threshold=0.1,
        parameters_hardshare=True,
        max_grad_norm=0.5,
        device=torch.device("cpu"),
        use_wandb=False
    )

    print("Loading model weights...")
    agent.actor_critic.load_state_dict(state_dict)
    agent.actor_critic.eval()

    return agent

def run_evaluation(env, agent=None):
    """
    Run a single evaluation episode.
    Returns the per-minute demand and total number of minutes in the episode.
    """
    state, info = env.reset()
    done = False

    while not done:
        if agent:
            with torch.no_grad():
                action_tensor, _, _ = agent.actor_critic.act(torch.FloatTensor(state).unsqueeze(0))
            action = action_tensor.cpu().numpy().flatten()
        else:
            action = np.zeros(env.action_space.shape[0])

        state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    env.close()

    # Process the departed vehicles log to get per-minute demand
    num_minutes = int(EPISODE_DURATION_HOURS * 60)
    departures_per_minute = np.zeros(num_minutes)

    for time_sec, num_departed in env.departed_vehicles_log:
        minute_idx = int(time_sec / 60)
        if 0 <= minute_idx < num_minutes:
            departures_per_minute[minute_idx] += num_departed

    return departures_per_minute, num_minutes

def plot_demand_comparison(baseline_demand, controlled_demand, num_minutes):
    """
    Generate and save a high-resolution plot comparing baseline and controlled demand per minute.
    """
    print("Generating per-minute comparison plot...")

    # Create a DataFrame for Seaborn
    time_in_minutes = np.arange(num_minutes)
    data = {
        "Time (Minutes)": np.concatenate([time_in_minutes, time_in_minutes]),
        "Vehicles per Minute": np.concatenate([baseline_demand, controlled_demand]),
        "Condition": ["Baseline (No Tolls)"] * num_minutes + ["Agent Controlled"] * num_minutes
    }
    df = pd.DataFrame(data)

    # Create the plot
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(18, 8))

    sns.lineplot(
        x="Time (Minutes)",
        y="Vehicles per Minute",
        hue="Condition",
        data=df,
        ax=ax,
        palette={"Baseline (No Tolls)": "skyblue", "Agent Controlled": "orangered"},
        linewidth=1.5 # Thinner line for high-res data
    )

    # --- Formatting ---
    # Set x-axis labels to correspond to the time of day
    if num_minutes > 0:
        hours_to_plot = int(EPISODE_DURATION_HOURS)
        tick_positions = np.arange(0, num_minutes + 1, 60) # A tick every 60 minutes
        hour_labels = [f"{h:02d}:00" for h in range(hours_to_plot + 1)]

        # Handle the case where the last label might not be needed if the range is exact
        if len(tick_positions) != len(hour_labels) and len(tick_positions) == len(hour_labels) -1:
             hour_labels = hour_labels[:-1]

        ax.set_xticks(tick_positions)
        ax.set_xticklabels(hour_labels)
        ax.tick_params(axis='x', rotation=45)

    ax.set_title("Comprehensive Traffic Analysis: Baseline vs. Agent Controlled", fontsize=20, weight='bold')
    ax.set_xlabel("Time of Day", fontsize=14)
    ax.set_ylabel("Vehicles per Minute", fontsize=14)
    ax.legend(title="Control Strategy", fontsize=12)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT_PATH, dpi=300)

    print("Comparison plot saved successfully.")

def main():
    """Main function to run the evaluation."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")

    print(f"Loading model weights from: {MODEL_PATH}")
    state_dict = torch.load(MODEL_PATH)

    # --- Run Baseline ---
    print("\n--- Running Baseline Simulation (No Tolls) ---")
    baseline_env = create_environment()
    baseline_demand, num_minutes = run_evaluation(baseline_env, agent=None)

    # --- Run Controlled ---
    print("\n--- Running Agent-Controlled Simulation ---")
    controlled_env = create_environment()
    agent = load_agent(controlled_env, state_dict)
    controlled_demand, _ = run_evaluation(controlled_env, agent=agent)

    # --- Plot Comparison ---
    plot_demand_comparison(baseline_demand, controlled_demand, num_minutes)

    print(f"\nEvaluation complete. The comparison plot is saved at '{OUTPUT_PLOT_PATH}'.")

if __name__ == "__main__":
    main()