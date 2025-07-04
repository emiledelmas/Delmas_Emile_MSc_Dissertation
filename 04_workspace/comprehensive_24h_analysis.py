#!/usr/bin/env python3
"""
Run 24-Hour Simulation: Baseline vs Agent

This script runs the baseline and agent simulations and saves the results to a CSV file.
"""

import os
import json
import numpy as np
import torch
import time
from datetime import datetime
from typing import Dict, Tuple, List
import pandas as pd

# Import components
from sumo_env import SumoEnv
from ppo_components.ppo_agent import PPO


def load_baseline_data(baseline_file="cached_baselines/baseline_24h_merged.json"):
    """Load the real baseline data."""
    print(f"📊 Loading baseline data from {baseline_file}...")

    with open(baseline_file, "r") as f:
        baseline_data = json.load(f)

    departures = np.array(baseline_data["departures_per_slot"])

    print(f"   ✅ Baseline: {baseline_data['total_departures']:,} vehicles")
    print(f"   ⏰ Peak hour: {baseline_data['peak_hour']}")
    print(f"   📊 Variance: {baseline_data['demand_variance']:,.1f}")

    return baseline_data, departures


def find_best_model():
    """Find the most recent best full model."""
    model_dir = "generated_outputs/models/"
    best_full_models = [f for f in os.listdir(model_dir) if f.startswith("best_full_model")]

    if not best_full_models:
        # Fall back to best quick models if no full models available
        best_quick_models = [f for f in os.listdir(model_dir) if f.startswith("best_quick_model")]
        if best_quick_models:
            # Get the most recent one based on date/time in filename
            def extract_datetime(filename):
                # Extract date and time from format: best_quick_model_episode_3_20250616_200949.pt
                parts = filename.split('_')
                if len(parts) >= 6:
                    date_str = parts[-2]  # 20250616
                    time_str = parts[-1].replace('.pt', '')  # 200949
                    return datetime.strptime(f"{date_str}_{time_str}", "%Y%m%d_%H%M%S")
                return datetime.min  # Default for files without proper format

            best_quick_models.sort(key=extract_datetime, reverse=True)
            selected_model = best_quick_models[0]
            print(f"🤖 Using best quick model: {selected_model}")
            return os.path.join(model_dir, selected_model)
    else:
        # Get the most recent full model based on date/time in filename
        def extract_datetime(filename):
            # Extract date and time from format: best_full_model_episode_3_20250616_200949.pt
            parts = filename.split('_')
            if len(parts) >= 6:
                date_str = parts[-2]  # 20250616
                time_str = parts[-1].replace('.pt', '')  # 200949
                return datetime.strptime(f"{date_str}_{time_str}", "%Y%m%d_%H%M%S")
            return datetime.min  # Default for files without proper format

        best_full_models.sort(key=extract_datetime, reverse=True)
        selected_model = best_full_models[0]
        print(f"🤖 Using best full model: {selected_model}")
        return os.path.join(model_dir, selected_model)

    raise FileNotFoundError("No trained models found!")


def run_baseline_evaluation() -> Tuple[np.ndarray, np.ndarray]:
    """Run a baseline simulation to get travel times."""
    print("\n🚗 Running baseline evaluation to get travel times...")
    env = create_full_evaluation_environment(seed=42) # Use a fixed seed for consistency
    obs, _ = env.reset()
    done = False
    step_count = 0
    start_time = time.time()
    while not done:
        next_obs, reward, terminated, truncated, info = env.step(np.array([0])) # No pricing action
        done = terminated or truncated
        step_count += 1
        # Progress indicator
        if step_count % 1000 == 0:
            elapsed = time.time() - start_time
            progress = (env.current_sim_step / 86400) * 100
            print(f"   📈 Progress: {progress:.1f}% ({env.current_sim_step//3600:.0f}h:{(env.current_sim_step%3600)//60:02.0f}m) - Elapsed: {elapsed:.1f}s")


    baseline_travel_times = np.array(env.get_episode_info().get("avg_travel_times_per_slot", []))
    baseline_departures = np.zeros(96)
    if hasattr(env, "departed_vehicles_log") and env.departed_vehicles_log:
        for time_sec, departures, slot_idx in env.departed_vehicles_log:
            if 0 <= slot_idx < 96:
                baseline_departures[slot_idx] += departures

    env.close()
    print("   ✅ Baseline evaluation complete.")
    return baseline_departures, baseline_travel_times


def create_full_evaluation_environment(seed: int = 42) -> SumoEnv:
    """Create environment for full 24-hour evaluation."""
    print("🌅 Creating full 24-hour evaluation environment...")

    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["106130759", "360361373", "48290550", "4414080#0", "4402297"],
        sim_max_steps=86400,  # 24 hours
        time_slot_duration=900,  # 15 minutes
        sumo_gui=False,
        seed=seed,
        sim_step_length=1,
    )

    return env


def run_full_agent_evaluation(model_path: str) -> Tuple[np.ndarray, Dict, np.ndarray, np.ndarray, float, Dict, np.ndarray, List, np.ndarray]:
    """Run full 24-hour evaluation with the trained agent."""
    print(f"🚀 Running full 24-hour agent evaluation...")

    # Create environment
    env = create_full_evaluation_environment()

    # Create and load agent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = PPO(
        gamma=0.99,
        lamb=0.95,
        eps_clip=0.2,
        K_epochs=1,
        observation_space=env.observation_space,
        action_space=env.action_space,
        num_cells=128,
        layer_num=3,
        actor_lr=3e-4,
        critic_lr=1e-3,
        memory_size=2048,
        minibatch_size=256,
        max_training_iter=200,
        cal_total_loss=True,
        c1=1.0,
        c2=0.01,
        early_stop=True,
        kl_threshold=0.05,
        parameters_hardshare=True,
        max_grad_norm=0.5,
        device=device,
        use_wandb=False,
    )

    # Load the trained model
    agent.actor_critic.load_state_dict(torch.load(model_path, map_location=device))
    agent.actor_critic.eval()

    print(f"   ✅ Loaded model: {model_path}")

    # Run evaluation
    obs, _ = env.reset()
    total_reward = 0.0
    done = False
    step_count = 0

    # Store pricing actions and rewards for analysis
    pricing_actions = []
    rewards = []
    timestamps = []

    print("   🔄 Running simulation...")
    start_time = time.time()

    while not done:
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action_tensor, _, _ = agent.actor_critic.act(obs_tensor)
            action = action_tensor.cpu().numpy().flatten()

        # Store pricing action and timestamp
        pricing_actions.append(action.copy())
        timestamps.append(env.current_sim_step)

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        rewards.append(reward)
        total_reward += reward
        step_count += 1
        obs = next_obs

        # Progress indicator
        if step_count % 1000 == 0:
            elapsed = time.time() - start_time
            progress = (env.current_sim_step / 86400) * 100
            print(f"   📈 Progress: {progress:.1f}% ({env.current_sim_step//3600:.0f}h:{(env.current_sim_step%3600)//60:02.0f}m) - Elapsed: {elapsed:.1f}s")

    elapsed_time = time.time() - start_time
    print(f"   ✅ Agent evaluation complete ({elapsed_time:.1f}s)")
    print(f"   📊 Total reward: {total_reward:.2f}")
    print(f"   🚗 Steps: {step_count:,}")

    # Extract departure data
    agent_departures = np.zeros(96)  # 24 hours in 15-min slots
    if hasattr(env, "departed_vehicles_log") and env.departed_vehicles_log:
        for time_sec, departures, slot_idx in env.departed_vehicles_log:
            if 0 <= slot_idx < 96:
                agent_departures[slot_idx] += departures

    # Extract travel time data
    travel_times = []
    trip_durations = []
    # NOTE: SUMO environment doesn't actually collect travel time data
    # This section is left for future implementation if needed

    # Get episode info
    episode_info = env.get_episode_info()

    # Extract pricing data by time slot
    pricing_by_slot = np.zeros((96, len(env.toll_edge_ids)))  # 96 slots x number of toll roads
    for i, (timestamp, action) in enumerate(zip(timestamps, pricing_actions)):
        slot_idx = int(timestamp // 900) % 96  # 15-minute slots
        if 0 <= slot_idx < 96:
            # If action is a scalar or 1-element array, broadcast to all 5 roads
            if np.isscalar(action) or len(action) == 1:
                pricing_by_slot[slot_idx] = np.full(len(env.toll_edge_ids), float(action[0] if not np.isscalar(action) else action))
            else:
                pricing_by_slot[slot_idx] = action

    # Additional travel time analysis from environment data
    travel_time_data = {
        "mean_travel_times": [],
        "median_travel_times": [],
        "trip_durations_by_hour": [[] for _ in range(24)]
    }

    # NOTE: travel_time_data is empty since the environment doesn't collect this data

    env.close()

    # Aggregate step_revenue_log into 96 slots for plotting
    slot_duration = 900  # 15 minutes in seconds
    num_slots = 96
    agent_revenue_per_slot = np.zeros(num_slots)
    sim_time = env.start_time_seconds
    for step_revenue in env.step_revenue_log:
        slot_idx = int((sim_time - env.start_time_seconds) // slot_duration)
        if 0 <= slot_idx < num_slots:
            agent_revenue_per_slot[slot_idx] += step_revenue
        sim_time += env.sim_step_length  # Advance time by step length

    # --- FIX: Calculate average agent toll correctly using the actual toll profile ---
    # The previous calculation was incorrectly using agent_pricing, which stores actions (toll changes), not absolute tolls.
    # The correct way is to use agent_toll_profile, which has the final price for each slot,
    # and weight the average by the number of vehicles departing in each slot.
    agent_mask = agent_departures > 0
    if hasattr(env, "current_toll_profile") and np.any(agent_mask):
        total_vehicles_with_toll = np.sum(agent_departures[agent_mask])
        if total_vehicles_with_toll > 0:
             # Weighted average of toll price, where weights are the number of departures per slot
            avg_agent_toll = np.sum(env.current_toll_profile[agent_mask] * agent_departures[agent_mask]) / total_vehicles_with_toll
        else:
            avg_agent_toll = 0.0
    else:
        avg_agent_toll = 0.0

    # For baseline, the price is fixed, so a simple mean is correct.
    baseline_mask = env.current_toll_profile > 0
    avg_baseline_toll = np.mean(env.current_toll_profile[baseline_mask]) if np.any(baseline_mask) else 0.0

    # Extract the actual toll profile applied
    agent_toll_profile = np.zeros(96, dtype=float)
    if hasattr(env, "current_toll_profile"):
        n = min(len(env.current_toll_profile), 96)
        agent_toll_profile[:n] = env.current_toll_profile[:n]

    # Return persona_decision_log for persona analysis
    agent_travel_times = episode_info.get("avg_travel_times_per_slot", [])
    return agent_departures, episode_info, pricing_by_slot, agent_revenue_per_slot, avg_agent_toll, travel_time_data, agent_toll_profile, env.persona_decision_log, agent_travel_times


import wandb
import argparse

def main():
    """Main function to run comprehensive 24-hour analysis."""
    parser = argparse.ArgumentParser(description="Run 24-hour comprehensive analysis.")
    parser.add_argument("--wandb_run_id", type=str, help="W&B run ID to resume")
    parser.add_argument("--wandb_project", type=str, default="optimized-rl-traffic-training", help="W&B project name")
    args = parser.parse_args()

    if args.wandb_run_id:
        wandb.init(id=args.wandb_run_id, resume="must", project=args.wandb_project)
        print(f"Resuming W&B run: {args.wandb_run_id}")

    print("🔍 RUNNING 24-HOUR SIMULATION: BASELINE vs AGENT")
    print("=" * 60)

    # Create output directory
    os.makedirs("generated_outputs", exist_ok=True)

    # Load baseline data
    baseline_data, baseline_departures = load_baseline_data()
    _, baseline_travel_times = run_baseline_evaluation()

    # Find and load the best trained model
    try:
        model_path = find_best_model()
        if args.wandb_run_id:
            wandb.config.update({"best_model_used": model_path})
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        if args.wandb_run_id:
            wandb.log({"error": str(e)})
            wandb.finish()
        return

    # Run full agent evaluation
    print("\n🤖 Running full 24-hour agent evaluation...")
    agent_departures, agent_info, agent_pricing, agent_revenue_per_slot, avg_agent_toll, agent_travel_data, agent_toll_profile, persona_decision_log, agent_travel_times = run_full_agent_evaluation(model_path)

    # Save data to CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"generated_outputs/simulation_results_{timestamp}.csv"

    data_to_save = {
        "baseline_departures": baseline_departures,
        "agent_departures": agent_departures,
        "baseline_travel_times": baseline_travel_times,
        "agent_travel_times": agent_travel_times,
        "agent_revenue_per_slot": agent_revenue_per_slot,
        "agent_toll_profile": agent_toll_profile,
    }

    df = pd.DataFrame(data_to_save)
    df.to_csv(output_file, index=False)

    print(f"\n💾 Simulation data saved to {output_file}")

    # Save persona decision log to a separate file
    if persona_decision_log:
        persona_df = pd.DataFrame(persona_decision_log)
        persona_output_file = f"generated_outputs/persona_decision_log_{timestamp}.csv"
        persona_df.to_csv(persona_output_file, index=False)
        print(f"💾 Persona decision log saved to {persona_output_file}")

    if args.wandb_run_id:
        # Log artifacts to W&B
        artifact = wandb.Artifact('24h_evaluation', type='evaluation_results')
        artifact.add_file(output_file)
        if persona_decision_log:
            artifact.add_file(persona_output_file)
        wandb.log_artifact(artifact)
        print("Logged evaluation results to W&B.")
        wandb.finish()


if __name__ == "__main__":
    main()
