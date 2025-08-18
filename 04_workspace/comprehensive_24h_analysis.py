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

# Available baseline scenarios
BASELINE_SCENARIOS = {
    "typical_weekday": {
        "emitters": "M50_typical_weekday_emitters.emi.xml",
        "routes": "M50_typical_weekday_routes.rou.xml",
        "detectors": "M50_typical_weekday_detectors.poi.xml",
        "baseline_json": "ITS/workspace/eval_typical_weekday.json",
        "description": "Typical weekday traffic pattern",
    },
    "unseen_weekday": {
        "emitters": "M50_unseen_weekday_emitters.emi.xml",
        "routes": "M50_unseen_weekday_routes.rou.xml",
        "detectors": "M50_unseen_weekday_detectors.poi.xml",
        "baseline_json": "cached_baselines/baseline_24h_merged.json",  # fallback
        "description": "Unseen weekday traffic pattern",
    },
    "special_day": {
        "emitters": "M50_special_day_emitters.emi.xml",
        "routes": "M50_special_day_routes.rou.xml",
        "detectors": "M50_special_day_detectors.poi.xml",
        "baseline_json": "cached_baselines/baseline_24h_merged.json",  # fallback
        "description": "Special day traffic pattern (e.g., holidays, events)",
    },
    "weekend": {
        "emitters": "M50_weekend_emitters.emi.xml",
        "routes": "M50_weekend_routes.rou.xml",
        "detectors": "M50_weekend_detectors.poi.xml",
        "baseline_json": "cached_baselines/baseline_24h_merged.json",  # fallback
        "description": "Weekend traffic pattern",
    },
    "default": {
        "emitters": "M50_new_baseline_emitters.emi.xml",
        "routes": "M50_new_baseline_routes.rou.xml",
        "detectors": "M50_new_baseline_detectors.poi.xml",
        "baseline_json": "cached_baselines/baseline_24h_merged.json",
        "description": "Default baseline (original merged baseline)",
    },
}


def load_baseline_data(scenario="default"):
    """Load the real baseline data for the specified scenario."""
    if scenario not in BASELINE_SCENARIOS:
        print(f"⚠️  Unknown scenario '{scenario}', using 'default'")
        scenario = "default"

    baseline_file = BASELINE_SCENARIOS[scenario]["baseline_json"]
    print(f"📊 Loading baseline data for '{scenario}' from {baseline_file}...")
    print(f"   📝 Description: {BASELINE_SCENARIOS[scenario]['description']}")

    try:
        with open(baseline_file, "r") as f:
            baseline_data = json.load(f)
    except FileNotFoundError:
        print(f"⚠️  Baseline file {baseline_file} not found, falling back to default")
        with open("cached_baselines/baseline_24h_merged.json", "r") as f:
            baseline_data = json.load(f)

    departures = np.array(baseline_data["departures_per_slot"])

    print(f"   ✅ Baseline: {baseline_data['total_departures']:,} vehicles")
    print(f"   ⏰ Peak hour: {baseline_data.get('peak_hour', 'N/A')}")
    print(f"   📊 Variance: {baseline_data.get('demand_variance', 0):,.1f}")

    return baseline_data, departures


def create_scenario_sumo_config(scenario="default"):
    """Create a temporary SUMO config file for the specified scenario."""
    if scenario not in BASELINE_SCENARIOS:
        print(f"⚠️  Unknown scenario '{scenario}', using 'default'")
        scenario = "default"

    scenario_info = BASELINE_SCENARIOS[scenario]

    # Create a temporary config file name
    temp_config = f"ITS/workspace/M50_simulation_{scenario}.sumo.cfg"

    # Read the base config and modify it for the scenario
    base_config = """<?xml version="1.0" encoding="UTF-8"?>

<configuration xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/sumoConfiguration.xsd">

    <input>
        <net-file value="M50network.net.xml"/>
        <additional-files value="dfrouter-vtypes.add.xml,{routes},{detectors},outputs.add.xml"/>
    </input>

    <time>
        <begin value="0"/>
        <end value="86400"/>
        <step-length value="1"/>
    </time>

    <o>
         <!-- <tripinfo-output value="output/tripinfo.out.xml"/> -->
        <!-- All other outputs (SSM, FCD, etc.) are disabled for speed -->
    </o>

    <processing>
        <emergencydecel.warning-threshold value="5"/>
        <collision.mingap-factor value="0"/>
    </processing>

</configuration>""".format(
        routes=scenario_info["routes"], detectors=scenario_info["detectors"]
    )

    # Write the temporary config file
    with open(temp_config, "w") as f:
        f.write(base_config)

    print(f"   🔧 Created SUMO config: {temp_config}")
    print(f"   📁 Using emitters: {scenario_info['emitters']}")

    return temp_config


def cleanup_temp_files(scenario="default"):
    """Clean up temporary SUMO configuration files."""
    temp_config = f"ITS/workspace/M50_simulation_{scenario}.sumo.cfg"
    if os.path.exists(temp_config):
        os.remove(temp_config)
        print(f"   🧹 Cleaned up temporary config: {temp_config}")


def find_best_model():
    """Find the most recent best full model."""
    model_dir = "generated_outputs/models/"
    best_full_models = [
        f for f in os.listdir(model_dir) if f.startswith("best_quick_model")
    ]

    if not best_full_models:
        # Fall back to best quick models if no full models available
        best_quick_models = [
            f for f in os.listdir(model_dir) if f.startswith("best_quick_model")
        ]
        if best_quick_models:
            # Get the most recent one based on date/time in filename
            def extract_datetime(filename):
                # Extract date and time from format: best_quick_model_episode_3_20250616_200949.pt
                parts = filename.split("_")
                if len(parts) >= 6:
                    date_str = parts[-2]  # 20250616
                    time_str = parts[-1].replace(".pt", "")  # 200949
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
            parts = filename.split("_")
            if len(parts) >= 6:
                date_str = parts[-2]  # 20250616
                time_str = parts[-1].replace(".pt", "")  # 200949
                return datetime.strptime(f"{date_str}_{time_str}", "%Y%m%d_%H%M%S")
            return datetime.min  # Default for files without proper format

        best_full_models.sort(key=extract_datetime, reverse=True)
        selected_model = best_full_models[0]
        selected_model = "best_quick_model_episode_50_20250729_212717.pt"
        print(f"🤖 Using best full model: {selected_model}")
        return os.path.join(model_dir, selected_model)

    raise FileNotFoundError("No trained models found!")


def run_baseline_evaluation(scenario="default") -> Tuple[np.ndarray, np.ndarray]:
    """Run a baseline simulation to get travel times."""
    print(f"\n🚗 Running baseline evaluation for scenario '{scenario}'...")
    env = create_full_evaluation_environment(
        scenario=scenario, seed=42, is_baseline=True
    )  # Use a fixed seed for consistency
    obs, _ = env.reset()
    done = False
    step_count = 0
    start_time = time.time()
    while not done:
        # Use a 2D zero action for the new action space (current & next slot)
        zero_action = np.zeros(env.action_space.shape)
        next_obs, reward, terminated, truncated, info = env.step(
            zero_action
        )  # No pricing action
        done = terminated or truncated
        step_count += 1
        # Progress indicator
        if step_count % 1000 == 0:
            elapsed = time.time() - start_time
            progress = (env.current_sim_step / 86400) * 100
            print(
                f"   📈 Progress: {progress:.1f}% ({env.current_sim_step // 3600:.0f}h:{(env.current_sim_step % 3600) // 60:02.0f}m) - Elapsed: {elapsed:.1f}s"
            )

    # Only count tollable vehicle departures for the baseline
    baseline_departures = np.zeros(96)
    if hasattr(env, "departed_vehicles_log") and env.departed_vehicles_log:
        for time_sec, tollable_departures_count, slot_idx in env.departed_vehicles_log:
            if 0 <= slot_idx < 96:
                baseline_departures[slot_idx] += tollable_departures_count
    print(
        f"   ✅ Baseline evaluation complete. Tollable vehicle departures: {int(baseline_departures.sum())}"
    )
    baseline_travel_times = np.array(
        env.get_episode_info().get("avg_travel_times_per_slot", [])
    )
    env.close()
    return baseline_departures, baseline_travel_times


def create_full_evaluation_environment(
    scenario: str = "default", seed: int = 42, is_baseline: bool = False
) -> SumoEnv:
    """Create environment for full 24-hour evaluation."""
    print(
        f"🌅 Creating full 24-hour evaluation environment for scenario '{scenario}'..."
    )

    # Create scenario-specific SUMO config
    sumo_config_file = create_scenario_sumo_config(scenario)

    # Get the correct emitter file for the scenario
    scenario_info = (
        BASELINE_SCENARIOS[scenario]
        if scenario in BASELINE_SCENARIOS
        else BASELINE_SCENARIOS["default"]
    )
    emitter_file = scenario_info["emitters"]
    emitter_file_path = f"ITS/workspace/{emitter_file}"

    # --- FIX: Ensure plannable freight always uses the correct tolled-only baseline ---
    # This prevents "cheating" where freight could react to the specific evaluation day's traffic.
    plannable_freight_baseline_path = "cached_baselines/baseline_24h_tolled_only.json"
    print(
        f"   🚚 Using fixed baseline for plannable freight decisions: {plannable_freight_baseline_path}"
    )

    # env = SumoEnv(
    #     sumo_cfg_file=sumo_config_file,
    #     toll_edge_ids=["106130759", "360361373", "48290550", "4414080#0", "4402297"],
    #     sim_max_steps=86400,  # 24 hours
    #     time_slot_duration=900,  # 15 minutes
    #     sumo_gui=False,
    #     seed=seed,
    #     sim_step_length=1,
    #     emitter_file_path=emitter_file_path,
    #     plannable_freight_baseline_path=plannable_freight_baseline_path,  # Pass the fixed baseline
    #     is_baseline_run=is_baseline,  # Ensure no strategic booking in baseline
    #     enable_strategic_shifting=False,
    # )

    env = SumoEnv(
        sumo_cfg_file=sumo_config_file,
        toll_edge_ids=["48290550"],  # Only North edge
        sim_max_steps=86400,
        start_time_seconds=0,
        time_slot_duration=900,
        sumo_gui=False,
        seed=seed,
        sim_step_length=1.0,  # CHANGED from 10 for higher fidelity
        max_toll_value=3.0,
        max_toll_change=1,
        emitter_file_path=emitter_file_path,
        enable_strategic_shifting=False,
        plannable_freight_baseline_path=plannable_freight_baseline_path,
        is_baseline_run=is_baseline,
    )

    return env


def run_full_agent_evaluation(
    model_path: str, scenario: str = "default"
) -> Tuple[
    np.ndarray, Dict, np.ndarray, np.ndarray, float, Dict, np.ndarray, List, np.ndarray
]:
    """Run full 24-hour evaluation with the trained agent."""
    print(f"🚀 Running full 24-hour agent evaluation for scenario '{scenario}'...")

    # Create environment
    env = create_full_evaluation_environment(
        scenario=scenario, seed=42, is_baseline=False
    )  # Use a fixed seed for consistency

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
            print(
                f"   📈 Progress: {progress:.1f}% ({env.current_sim_step // 3600:.0f}h:{(env.current_sim_step % 3600) // 60:02.0f}m) - Elapsed: {elapsed:.1f}s"
            )

    elapsed_time = time.time() - start_time
    print(f"   ✅ Agent evaluation complete ({elapsed_time:.1f}s)")
    print(f"   📊 Total reward: {total_reward:.2f}")
    print(f"   🚗 Steps: {step_count:,}")

    # Extract departure data
    agent_departures = np.zeros(96)  # 24 hours in 15-min slots
    if hasattr(env, "departed_vehicles_log") and env.departed_vehicles_log:
        for time_sec, tollable_departures_count, slot_idx in env.departed_vehicles_log:
            if 0 <= slot_idx < 96:
                agent_departures[slot_idx] += tollable_departures_count

    # Extract travel time data
    travel_times = []
    trip_durations = []
    # NOTE: SUMO environment doesn't actually collect travel time data
    # This section is left for future implementation if needed

    # Get episode info
    episode_info = env.get_episode_info()

    # Extract pricing data by time slot
    pricing_by_slot = np.zeros(
        (96, len(env.toll_edge_ids))
    )  # 96 slots x number of toll roads
    for slot_idx in range(96):
        if hasattr(env, "current_toll_profile") and slot_idx < len(
            env.current_toll_profile
        ):
            pricing_by_slot[slot_idx] = np.full(
                len(env.toll_edge_ids), env.current_toll_profile[slot_idx]
            )

    # Additional travel time analysis from environment data
    travel_time_data = {
        "mean_travel_times": [],
        "median_travel_times": [],
        "trip_durations_by_hour": [[] for _ in range(24)],
    }

    # NOTE: travel_time_data is empty since the environment doesn't collect this data

    env.close()

    # Aggregate step_revenue_log into 96 slots for plotting
    slot_duration = 900  # 15 minutes in seconds
    num_slots = 96
    agent_revenue_per_slot = np.zeros(num_slots)
    # --- FIX: Correctly iterate over the log of (revenue, slot_idx) tuples ---
    if hasattr(env, "step_revenue_log"):
        for revenue, slot_idx in env.step_revenue_log:
            if 0 <= slot_idx < num_slots:
                agent_revenue_per_slot[slot_idx] += revenue

    # --- FIX: Calculate average agent toll correctly using the actual toll profile ---
    # The previous calculation was incorrectly using agent_pricing, which stores actions (toll changes), not absolute tolls.
    # The correct way is to use agent_toll_profile, which has the final price for each slot,
    # and weight the average by the number of vehicles departing in each slot.
    agent_mask = agent_departures > 0
    if hasattr(env, "current_toll_profile") and np.any(agent_mask):
        total_vehicles_with_toll = np.sum(agent_departures[agent_mask])
        if total_vehicles_with_toll > 0:
            # Weighted average of toll price, where weights are the number of departures per slot
            avg_agent_toll = (
                np.sum(
                    env.current_toll_profile[agent_mask] * agent_departures[agent_mask]
                )
                / total_vehicles_with_toll
            )
        else:
            avg_agent_toll = 0.0
    else:
        avg_agent_toll = 0.0

    # For baseline, the price is fixed, so a simple mean is correct.
    baseline_mask = env.current_toll_profile > 0
    avg_baseline_toll = (
        np.mean(env.current_toll_profile[baseline_mask])
        if np.any(baseline_mask)
        else 0.0
    )

    # Extract the actual toll profile applied
    agent_toll_profile = np.zeros(96, dtype=float)
    if hasattr(env, "current_toll_profile"):
        n = min(len(env.current_toll_profile), 96)
        agent_toll_profile[:n] = env.current_toll_profile[:n]

    # Return persona_decision_log for persona analysis
    agent_travel_times = episode_info.get("avg_travel_times_per_slot", [])
    return (
        agent_departures,
        episode_info,
        pricing_by_slot,
        agent_revenue_per_slot,
        avg_agent_toll,
        travel_time_data,
        agent_toll_profile,
        env.persona_decision_log,
        agent_travel_times,
    )


import wandb
import argparse


def main():
    """Main function to run comprehensive 24-hour analysis."""
    parser = argparse.ArgumentParser(description="Run 24-hour comprehensive analysis.")
    parser.add_argument("--wandb_run_id", type=str, help="W&B run ID to resume")
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="optimized-rl-traffic-training",
        help="W&B project name",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="default",
        choices=list(BASELINE_SCENARIOS.keys()),
        help="Scenario to run. Available options: "
        + ", ".join(BASELINE_SCENARIOS.keys()),
    )
    args = parser.parse_args()

    if args.wandb_run_id:
        wandb.init(id=args.wandb_run_id, resume="must", project=args.wandb_project)
        print(f"Resuming W&B run: {args.wandb_run_id}")

    print("🔍 RUNNING 24-HOUR SIMULATION: BASELINE vs AGENT")
    print("=" * 60)

    # Create output directory
    os.makedirs("generated_outputs", exist_ok=True)

    # Print available scenarios
    print(f"\n📋 Available scenarios:")
    for scenario_key, scenario_info in BASELINE_SCENARIOS.items():
        print(f"   • {scenario_key}: {scenario_info['description']}")
    print(f"\n🎯 Selected scenario: {args.scenario}")

    # Load baseline data
    baseline_data, _ = load_baseline_data(args.scenario)
    baseline_departures, baseline_travel_times = run_baseline_evaluation(args.scenario)

    # Find and load the best trained model
    try:
        model_path = find_best_model()
        if args.wandb_run_id:
            wandb.config.update(
                {"best_model_used": model_path, "scenario": args.scenario}
            )
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        if args.wandb_run_id:
            wandb.log({"error": str(e)})
            wandb.finish()
        return

    # Run full agent evaluation
    print("\n🤖 Running full 24-hour agent evaluation...")
    (
        agent_departures,
        agent_info,
        agent_pricing,
        agent_revenue_per_slot,
        avg_agent_toll,
        agent_travel_data,
        agent_toll_profile,
        persona_decision_log,
        agent_travel_times,
    ) = run_full_agent_evaluation(model_path, args.scenario)

    # Save data to CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = (
        f"generated_outputs/simulation_results_{args.scenario}_{timestamp}.csv"
    )

    # Create comprehensive data structure with both baseline and agent results
    if baseline_departures is None or len(baseline_departures) == 0:
        print("[ERROR] baseline_departures is empty! Writing empty file.")
        baseline_departures = [0] * 96

    if agent_departures is None or len(agent_departures) == 0:
        print("[ERROR] agent_departures is empty!")
        agent_departures = [0] * 96

    # Ensure all arrays are the same length (96 slots)
    baseline_departures = (
        np.array(baseline_departures[:96])
        if len(baseline_departures) >= 96
        else np.pad(baseline_departures, (0, 96 - len(baseline_departures)))
    )
    agent_departures = (
        np.array(agent_departures[:96])
        if len(agent_departures) >= 96
        else np.pad(agent_departures, (0, 96 - len(agent_departures)))
    )
    agent_toll_profile = (
        np.array(agent_toll_profile[:96])
        if len(agent_toll_profile) >= 96
        else np.pad(agent_toll_profile, (0, 96 - len(agent_toll_profile)))
    )
    agent_revenue_per_slot = (
        np.array(agent_revenue_per_slot[:96])
        if len(agent_revenue_per_slot) >= 96
        else np.pad(agent_revenue_per_slot, (0, 96 - len(agent_revenue_per_slot)))
    )
    baseline_travel_times = (
        np.array(baseline_travel_times[:96])
        if len(baseline_travel_times) >= 96
        else np.pad(baseline_travel_times, (0, 96 - len(baseline_travel_times)))
    )
    agent_travel_times = (
        np.array(agent_travel_times[:96])
        if len(agent_travel_times) >= 96
        else np.pad(agent_travel_times, (0, 96 - len(agent_travel_times)))
    )

    data_to_save = {
        "slot_index": list(range(96)),
        "time_hour": [i / 4 for i in range(96)],  # Convert slot index to hours
        "baseline_departures": baseline_departures.tolist(),
        "agent_departures": agent_departures.tolist(),
        "agent_toll_profile": agent_toll_profile.tolist(),
        "agent_revenue_per_slot": agent_revenue_per_slot.tolist(),
        "baseline_travel_times": baseline_travel_times.tolist(),
        "agent_travel_times": agent_travel_times.tolist(),
        "scenario": [args.scenario] * 96,
    }

    try:
        df = pd.DataFrame(data_to_save)
        df.to_csv(output_file, index=False)
        print(f"\n💾 Simulation data saved to {output_file}")
    except Exception as e:
        print(f"[ERROR] Failed to write CSV: {e}")
        import sys

        sys.exit(1)

    # Save persona decision log to a separate file
    if persona_decision_log:
        persona_df = pd.DataFrame(persona_decision_log)
        persona_output_file = (
            f"generated_outputs/persona_decision_log_{args.scenario}_{timestamp}.csv"
        )
        persona_df.to_csv(persona_output_file, index=False)
        print(f"💾 Persona decision log saved to {persona_output_file}")

    if args.wandb_run_id:
        # Log artifacts to W&B
        artifact = wandb.Artifact("24h_evaluation", type="evaluation_results")
        artifact.add_file(output_file)
        if persona_decision_log:
            artifact.add_file(persona_output_file)
        wandb.log_artifact(artifact)
        print("Logged evaluation results to W&B.")
        wandb.finish()

    # Clean up temporary files
    cleanup_temp_files(args.scenario)

    print(f"\n✅ Analysis complete for scenario '{args.scenario}'!")
    print(f"📁 Results saved with scenario prefix: {args.scenario}")
    print(f"📊 Used emitters: {BASELINE_SCENARIOS[args.scenario]['emitters']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
