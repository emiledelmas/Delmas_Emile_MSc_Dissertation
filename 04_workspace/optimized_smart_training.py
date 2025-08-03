#!/usr/bin/env python3
"""
Optimized Smart Training System

Major optimizations:
1. Quick evaluations on key time periods (4-6 hours instead of 24)
2. Progressive evaluation: quick → medium → full (only for best models)
3. Smart sampling: focus on peak hours and traffic variations
4. Reduced plotting and I/O overhead
5. Configurable evaluation strategies
6. Hyperparameter sweep support for PPO and reward optimization
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import torch
import time
import random
from datetime import datetime
from typing import Dict, List, Tuple
import wandb
from tqdm import tqdm

# Import components
from sumo_env import SumoEnv
from ppo_components.ppo_agent import PPO
from plot_analysis import (
    create_comprehensive_analysis_plot,
    create_travel_time_comparison_plot,
)
from detailed_analysis_plotter import (
    plot_average_speed_comparison,
    plot_queue_length_comparison,
    plot_travel_time_distribution,
)

# Hyperparameter sweep configuration for PPO and reward optimization
sweep_configuration = {
    "method": "bayes",
    "metric": {"goal": "maximize", "name": "best_quick_score"},
    "parameters": {
        # PPO Core Parameters
        "actor_lr": {"values": [1e-4, 3e-4, 1e-3]},
        "critic_lr": {"values": [3e-4, 1e-3, 3e-3]},
        "gamma": {"values": [0.95, 0.99, 0.995]},
        "lamb": {"values": [0.9, 0.95, 0.98]},
        "eps_clip": {
            "values": [0.15, 0.2, 0.25]
        },  # INCREASED range for better exploration
        "K_epochs": {"values": [1, 2, 3]},
        # Network Architecture
        "num_cells": {"values": [64, 128, 256]},
        "layer_num": {"values": [2, 3, 4]},
        # Training Parameters
        "memory_size": {"values": [3000, 6000, 12000]},
        "minibatch_size": {"values": [128, 256, 512]},
        "max_grad_norm": {"values": [0.3, 0.5, 1.0]},
        # Loss Coefficients
        "c1": {"values": [0.5, 1.0, 2.0]},  # Value loss coefficient
        "c2": {"values": [0.02, 0.05, 0.1]},  # INCREASED entropy coefficient range
        # Early Stopping
        "early_stop": {"values": [True, False]},
        "kl_threshold": {
            "values": [0.05, 0.1, 0.15]
        },  # INCREASED for more lenient stopping
        # Environment Reward Parameters
        "minimum_toll_price": {"values": [1.0, 2.0, 3.0]},
        "max_toll_change": {"values": [1.0, 2.0, 3.0]},
        "peak_reduction_weight": {"values": [0.5, 1.0, 2.0]},
        "toll_penalty_weight": {"values": [0.05, 0.1, 0.2]},
        "baseline_peak": {"values": [5000, 6000, 7000]},
        # Training Configuration
        "training_duration_hours": {"values": [1.0, 1.5, 2.0]},
        "num_episodes": {"value": 25},  # Reduced for sweep
        "quick_eval_frequency": {"value": 5},
    },
    "early_terminate": {"type": "hyperband", "min_iter": 5, "max_iter": 25, "s": 2},
}

# --------------------------------------------------
# Segmented quick-evaluation (AM peak, PM peak, late shoulder)
# --------------------------------------------------

# Windows expressed as (start_time_seconds, duration_seconds)
EVAL_WINDOWS = {
    "am_peak": (7 * 3600, 2 * 3600),  # 07:00-09:00
    "pm_peak": (17 * 3600, 2 * 3600),  # 17:00-19:00
    "late_shoulder": (21 * 3600, 2 * 3600),  # 21:00-23:00
}


def _create_segment_env(
    start_time: int, duration: int, episode_num: int, *, is_baseline: bool = False
) -> SumoEnv:
    """Lightweight helper to create a SUMO env for a single evaluation segment."""
    eval_seed = 42 + episode_num * 7
    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["48290550"],
        sim_max_steps=duration,
        start_time_seconds=start_time,
        time_slot_duration=900,
        sumo_gui=False,
        seed=eval_seed,
        sim_step_length=2.0,  # faster evaluation step
        max_toll_change=1,
        max_toll_value=8.0,
        is_baseline_run=is_baseline,
        plannable_freight_baseline_path="cached_baselines/baseline_24h_tolled_only.json",
    )
    return env


def _run_single_eval_segment(
    agent: "PPO", episode_num: int, start: int, duration: int, baseline_data: Dict
) -> Dict:
    """Run baseline and agent for one time window and return improvement metrics plus counts."""

    import time

    seg_start = time.time()

    # -------- Baseline --------
    base_env = _create_segment_env(start, duration, episode_num, is_baseline=False)
    obs, _ = base_env.reset()
    done = False
    while not done:
        _, _, term, trunc, _ = base_env.step(np.zeros(base_env.action_space.shape))
        done = term or trunc
    base_info = base_env.get_episode_info()
    base_env.close()

    baseline_dep = np.array(base_info.get("toll_profile", []))  # placeholder
    # Build departures array for this segment
    baseline_departures = np.zeros(base_env.num_time_slots)
    window_start_slot = int(start / base_env.time_slot_duration)
    # Debug prints removed
    for _, dep, slot_idx in base_env.departed_vehicles_log:
        if 0 <= slot_idx < len(baseline_departures):
            baseline_departures[slot_idx] += dep

    base_tt = np.array(base_info.get("avg_travel_times_per_slot", []))

    # -------- Agent --------
    agent_env = _create_segment_env(start, duration, episode_num, is_baseline=False)
    obs, _ = agent_env.reset()
    agent_env.current_toll_profile[:] = 1.5  # seed lower price
    done = False
    while not done:
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(agent.device)
            act_tensor, _, _ = agent.actor_critic.act(obs_tensor)
            action = act_tensor.cpu().numpy().flatten()
        next_obs, _, term, trunc, _ = agent_env.step(action)
        obs = next_obs
        done = term or trunc

    agent_info = agent_env.get_episode_info()
    agent_env.close()

    agent_departures = np.zeros(agent_env.num_time_slots)
    window_start_slot = int(start / agent_env.time_slot_duration)
    # Debug prints removed
    for _, dep, slot_idx in agent_env.departed_vehicles_log:
        if 0 <= slot_idx < len(agent_departures):
            agent_departures[slot_idx] += dep

    agent_tt = np.array(agent_info.get("avg_travel_times_per_slot", []))

    improvements = calculate_improvements(
        baseline_departures,
        agent_departures,
        base_info.get("avg_travel_times_per_slot", []),
        agent_info.get("avg_travel_times_per_slot", []),
    )

    # Add debug info for departures and variances
    improvements["baseline_departures_array"] = baseline_departures.tolist()
    improvements["agent_departures_array"] = agent_departures.tolist()
    improvements["baseline_variance"] = float(np.var(baseline_departures))
    improvements["agent_variance"] = float(np.var(agent_departures))

    improvements["baseline_departures"] = int(np.sum(baseline_departures))
    # minimal reward proxy for logging – use peak reduction of this segment
    improvements["total_reward"] = improvements["peak_reduction_pct"]
    improvements["evaluation_time"] = time.time() - seg_start
    return improvements


def run_segmented_quick_evaluation(
    agent: "PPO", baseline_data: Dict, episode_num: int
) -> Dict:
    """Aggregate quick-evaluation over AM peak, PM peak, late shoulder."""
    segment_results = []
    total_base_dep = 0
    for start, dur in EVAL_WINDOWS.values():
        seg = _run_single_eval_segment(agent, episode_num, start, dur, baseline_data)
        segment_results.append(seg)
        total_base_dep += seg["baseline_departures"]

    agg = {
        "variance_improvement_pct": 0.0,
        "peak_reduction_pct": 0.0,
        "travel_time_penalty_pct": 0.0,
    }
    for i, seg in enumerate(segment_results):
        w = seg["baseline_departures"] / max(1, total_base_dep)
        for k in [
            "variance_improvement_pct",
            "peak_reduction_pct",
            "travel_time_penalty_pct",
        ]:
            agg[k] += w * seg[k]

    # Include variance improvement in the score - positive sign (reducing variance increases score)
    agg["quick_eval_score"] = (
        0.6 * agg["peak_reduction_pct"]
        - 0.1 * agg["travel_time_penalty_pct"]
        + 0.3 * agg["variance_improvement_pct"]
    )
    agg["total_departures"] = total_base_dep  # for logging compatibility
    agg["evaluation_time"] = sum(r.get("evaluation_time", 0) for r in segment_results)
    # For compatibility with existing logging use quick_eval_score as total_reward proxy
    agg["total_reward"] = agg["quick_eval_score"]
    return agg


def load_real_baseline_data(
    baseline_file="cached_baselines/baseline_24h_tolled_only.json",
):
    """Load the real baseline data."""
    print(f"📊 Loading real baseline data from {baseline_file}...")

    with open(baseline_file, "r") as f:
        baseline_data = json.load(f)

    departures = np.array(baseline_data["departures_per_slot"])

    print(f"   ✅ Real baseline: {baseline_data['total_departures']:,} vehicles")
    print(f"   ⏰ Peak hour: {baseline_data['peak_hour']}")
    print(f"   📊 Variance: {baseline_data['demand_variance']:,.1f}")

    return baseline_data, departures


def create_training_environment(
    time_period: str,
    duration_hours: float = 1.5,
    baseline_departures: np.ndarray = None,
    baseline_data: Dict = None,
) -> SumoEnv:
    """Create environment for specific training periods."""

    periods = {
        "morning_peak": (5 * 3600, 10 * 3600),  # 7:00-9:00 AM (2 hours)
        "afternoon_peak": (15 * 3600, 20 * 3600),  # 5:00-7:00 PM (2 hours)
        "mid_day_off_peak": (10 * 3600, 15 * 3600),  # NEW: 11:00 AM - 1:00 PM
        "early_morning": (0 * 3600, 5 * 3600),  # NEW: 5:00 AM - 7:00 AM
        "off_peak_night": (19 * 3600, 24 * 3600),  # NEW: 10:00 PM - 12:00 AM
    }

    if time_period == "random_peak":
        # Ensure we cover a good mix of periods
        time_period = random.choice(list(periods.keys()))

    start_time, end_time = periods[time_period]
    sim_duration = int(5 * 3600)  # 2 hour episodes for faster iterations

    # --- NEW: Calculate the baseline peak for the specific training period ---
    time_slot_duration = 900  # 15 minutes
    start_slot = int(start_time / time_slot_duration)
    num_slots = int(sim_duration / time_slot_duration)
    end_slot = start_slot + num_slots

    period_baseline_peak = 6000  # Default fallback
    period_baseline_variance = 2000000  # Default fallback
    period_baseline_travel_time = 600  # Default fallback
    if baseline_departures is not None and len(baseline_departures) > end_slot:
        baseline_slice = baseline_departures[start_slot:end_slot]
        if len(baseline_slice) > 0:
            period_baseline_peak = np.max(baseline_slice)
            period_baseline_variance = np.var(baseline_slice)
    if baseline_data and baseline_data.get("avg_travel_times_per_slot"):
        travel_time_slice = baseline_data["avg_travel_times_per_slot"][
            start_slot:end_slot
        ]
        if travel_time_slice:
            period_baseline_travel_time = np.mean(travel_time_slice)

    print(
        f"   🕐 Training period: {time_period} (Baseline Peak: {period_baseline_peak:.0f}, Var: {period_baseline_variance:.0f}, TT: {period_baseline_travel_time:.0f}s)"
    )
    print(f"   ⏱️ Duration: {sim_duration / 3600:.1f} hours ({sim_duration} seconds)")
    print(
        f"   🕐 Time range: {start_time // 3600:02d}:{(start_time % 3600) // 60:02d} - {end_time // 3600:02d}:{(end_time % 3600) // 60:02d}"
    )

    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["48290550"],  # Only North edge
        sim_max_steps=sim_duration,
        start_time_seconds=start_time,
        time_slot_duration=time_slot_duration,
        sumo_gui=False,
        sim_step_length=1.0,  # CHANGED from 10 for higher fidelity
        max_toll_change=1,  # REDUCED to encourage smoother policies
        max_toll_value=6.0,
        baseline_peak=period_baseline_peak,  # Pass the calculated peak
        baseline_variance=period_baseline_variance,  # Pass the calculated variance
        baseline_travel_time=period_baseline_travel_time,  # Pass the calculated travel time
        plannable_freight_baseline_path="cached_baselines/baseline_24h_tolled_only.json",  # FIX
        is_baseline_run=False,  # Explicitly disable for training
        enable_strategic_shifting=False,
    )

    # Boost reward weight for peak reduction so it dominates the signal
    env.peak_reduction_weight = 60.0

    print(
        f"   🔧 Environment: max_steps={env.sim_max_steps}, step_length={env.sim_step_length}"
    )
    print(
        f"   🔧 Expected episode steps: {env.sim_max_steps / env.sim_step_length:.0f}"
    )

    return env


def create_quick_evaluation_environment(
    episode_num: int = 0, eval_type: str = "peak_hours", is_baseline_run: bool = False
) -> SumoEnv:
    """Create environment for QUICK evaluation (4-6 hours instead of 24)."""

    eval_seed = 42 + episode_num * 7

    if eval_type == "peak_hours":
        # Focus on just the 2-hour morning peak for faster signal
        start_time = 7 * 3600  # 7:00 AM
        duration = 2 * 3600  # 2 hours (7:00-9:00)
        print(f"   ⚡ Quick eval: Morning Peak (7:00-9:00, 2h)")
    elif eval_type == "daily_sample":
        # Sample key periods: morning + afternoon + evening (8 hours)
        start_time = 7 * 3600  # 7:00 AM
        duration = 12 * 3600  # 12 hours (7:00-19:00)
        print(f"   ⚡ Quick eval: Daily sample (7:00-19:00, 12h)")
    else:  # "short_day"
        # Half day (12 hours)
        start_time = 6 * 3600  # 6:00 AM
        duration = 12 * 3600  # 12 hours
        print(f"   ⚡ Quick eval: Half day (6:00-18:00, 12h)")

    print(f"   🎲 Evaluation seed: {eval_seed}")

    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["48290550"],  # Only North edge
        sim_max_steps=duration,
        start_time_seconds=start_time,  # FIX: Add missing start time parameter
        time_slot_duration=900,
        sumo_gui=False,
        seed=eval_seed,
        sim_step_length=1.0,  # CHANGED from 10 for higher fidelity
        max_toll_change=1.5,
        max_toll_value=8.0,
        is_baseline_run=is_baseline_run,  # Pass the flag
        plannable_freight_baseline_path="cached_baselines/baseline_24h_tolled_only.json",  # FIX
        enable_strategic_shifting=False,
    )

    print(
        f"   🔧 Eval environment: max_steps={env.sim_max_steps}, step_length={env.sim_step_length}"
    )
    print(f"   🔧 Expected eval steps: {env.sim_max_steps / env.sim_step_length:.0f}")

    return env


def create_full_evaluation_environment(
    episode_num: int = 0, is_baseline_run: bool = False
) -> SumoEnv:
    """Create environment for FULL 24-hour evaluation (use sparingly!)."""
    print("   🌅 FULL 24-hour evaluation")
    eval_seed = 42 + episode_num * 7
    print(f"   🎲 Evaluation seed: {eval_seed}")

    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["48290550"],  # Only North edge
        sim_max_steps=86400,  # 24 hours
        start_time_seconds=0,  # Full day starts at midnight
        time_slot_duration=900,
        sumo_gui=False,
        seed=eval_seed,
        sim_step_length=1.0,  # CHANGED from 10 for higher fidelity
        max_toll_change=1.5,
        max_toll_value=8.0,
        is_baseline_run=is_baseline_run,  # Pass the flag
        plannable_freight_baseline_path="cached_baselines/baseline_24h_tolled_only.json",  # FIX
    )

    print(
        f"   🔧 Full eval environment: max_steps={env.sim_max_steps}, step_length={env.sim_step_length}"
    )
    print(
        f"   🔧 Expected full eval steps: {env.sim_max_steps / env.sim_step_length:.0f}"
    )

    return env


def run_proper_ppo_training(
    agent: PPO, env: SumoEnv, num_episodes: int = 5, num_rollouts: int = 2
) -> Tuple[float, Dict]:
    """
    Run PPO training for a fixed number of episodes.
    The agent will optimize its policy after each episode's data is collected.
    """
    total_reward = 0
    total_steps = 0

    print(f"   🔄 Starting PPO training for {num_episodes} episodes.")

    for episode in range(num_episodes):
        obs, _ = env.reset()
        # env.current_toll_profile[:] = 1.5  # Seed initial tolls
        obs = env._get_state()

        done = False
        episode_reward = 0

        # Run one full episode
        while not done:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(agent.device)
                action_tensor, action_logprob, value = agent.actor_critic.act(
                    obs_tensor
                )
                action = action_tensor.cpu().numpy().flatten()

            clipped_action = np.clip(
                action, env.action_space.low, env.action_space.high
            )
            next_obs, reward, terminated, truncated, info = env.step(clipped_action)
            done = terminated or truncated

            # Store the transition in memory
            agent.memory.push(obs, action, reward, value.item(), action_logprob.item())

            obs = next_obs
            episode_reward += reward
            total_steps += 1
            agent.global_step += 1

        # --- CRITICAL CHANGE ---
        # At the end of the episode, calculate GAE and optimize the agent.

        # Calculate last value for GAE
        if truncated:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(next_obs).unsqueeze(0).to(agent.device)
                last_value = agent.actor_critic.get_value(obs_tensor).item()
        else:  # terminated
            last_value = 0.0

        agent.memory.GAE_cal(last_value)

        # Optimize the policy using all data from the episode
        print(
            f"     🧠 Episode {episode + 1} completed. Optimizing with {agent.memory.idx} new experiences..."
        )
        agent.optimise()

        # Clear the memory for the next episode's data
        agent.memory.clear_memory()

        total_reward += episode_reward
        print(
            f"     ✅ Episode {episode + 1}/{num_episodes} finished. Reward: {episode_reward:.2f}"
        )

    # Return info from the last completed episode
    episode_info = env.get_episode_info() if hasattr(env, "get_episode_info") else {}
    episode_info.update(
        {
            "total_reward_over_training": total_reward,
            "total_steps": total_steps,
            "episodes_completed": num_episodes,
        }
    )

    return total_reward, episode_info


def run_quick_evaluation(
    agent: PPO, baseline_data: Dict, episode_num: int, eval_type: str = "daily_sample"
) -> Dict:
    """
    Run QUICK evaluation and calculate a score that mirrors the full evaluation.
    This provides a more reliable early indicator of performance.
    NOW INCLUDES a quick baseline run to calculate travel times.
    """

    # --- NEW: segmented peak evaluation shortcut ---
    if eval_type == "segmented_peak":
        return run_segmented_quick_evaluation(agent, baseline_data, episode_num)

    print(f"⚡ Running quick evaluation (Episode {episode_num}, Type: {eval_type})...")
    start_time = time.time()

    # --- NEW: Run Baseline Simulation for the quick period ---
    print("   🚗 Running quick baseline simulation for travel time comparison...")
    baseline_env = create_quick_evaluation_environment(
        episode_num, eval_type, is_baseline_run=False
    )
    obs, _ = baseline_env.reset()
    done = False
    pbar_baseline = tqdm(
        total=int(baseline_env.sim_max_steps / baseline_env.sim_step_length),
        desc="Quick Baseline",
        leave=False,
        ncols=100,
    )
    while not done:
        _, _, terminated, truncated, _ = baseline_env.step(
            np.zeros(baseline_env.action_space.shape)
        )  # No pricing action
        done = terminated or truncated
        pbar_baseline.update(1)
    pbar_baseline.close()
    baseline_env.close()  # Close the env to ensure files are written

    # --- NEW: Extract departures from the quick baseline run ---
    baseline_departures_quick = np.zeros(baseline_env.num_time_slots)
    window_start_slot = int(
        baseline_env.start_time_seconds / baseline_env.time_slot_duration
    )
    # Debug prints removed
    if (
        hasattr(baseline_env, "departed_vehicles_log")
        and baseline_env.departed_vehicles_log
    ):
        for _, departures, slot_idx in baseline_env.departed_vehicles_log:
            local_idx = slot_idx - window_start_slot
            if 0 <= local_idx < baseline_env.num_time_slots:
                baseline_departures_quick[local_idx] += departures

    baseline_detailed_data = baseline_env.get_detailed_run_data()  # Now parse the files
    baseline_travel_times = baseline_detailed_data.get("all_travel_times", [])
    print("   ✅ Quick baseline simulation complete.")

    # --- Run Agent Simulation ---
    print("   🤖 Running quick agent simulation...")
    eval_env = create_quick_evaluation_environment(episode_num, eval_type)

    # Run evaluation episode
    obs, _ = eval_env.reset()
    total_reward = 0.0
    done = False
    agent.actor_critic.eval()

    max_estimated_steps = int(eval_env.sim_max_steps / eval_env.sim_step_length)
    eval_pbar = tqdm(
        total=max_estimated_steps,
        desc="Quick Evaluation",
        unit="steps",
        leave=False,
        ncols=100,
    )

    while not done:
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(agent.device)
            action_tensor, _, _ = agent.actor_critic.act(obs_tensor)
            action = action_tensor.cpu().numpy().flatten()
        next_obs, reward, terminated, truncated, _ = eval_env.step(action)
        done = terminated or truncated
        total_reward += reward
        obs = next_obs
        eval_pbar.update(1)

    eval_pbar.close()
    agent.actor_critic.train()

    # --- Get Agent Data ---
    agent_departures_quick = np.zeros(eval_env.num_time_slots)
    window_start_slot = int(eval_env.start_time_seconds / eval_env.time_slot_duration)
    # Debug prints removed
    if hasattr(eval_env, "departed_vehicles_log") and eval_env.departed_vehicles_log:
        for _, departures, slot_idx in eval_env.departed_vehicles_log:
            local_idx = slot_idx - window_start_slot
            if 0 <= local_idx < eval_env.num_time_slots:
                agent_departures_quick[local_idx] += departures

    eval_env.close()  # Close to write files
    agent_detailed_data = eval_env.get_detailed_run_data()
    agent_travel_times = agent_detailed_data.get("all_travel_times", [])

    eval_time = time.time() - start_time

    # --- More Robust Quick Score Calculation ---
    # The baseline data is now generated from a consistent, seeded run above.
    improvements = calculate_improvements(
        baseline_departures_quick,
        agent_departures_quick,
        np.array(baseline_travel_times),
        np.array(agent_travel_times),
    )

    # Updated weighting: stronger emphasis on peak, keep some variance weight, include travel-time penalty
    w_peak = 0.9
    w_travel = 0.1

    # Clamp extreme values to [-100, 100] to keep the score stable
    travel_time_penalty_clamped = np.clip(
        improvements["travel_time_penalty_pct"], -100, 100
    )

    quick_eval_score = (w_peak * improvements["peak_reduction_pct"]) - (
        w_travel * travel_time_penalty_clamped
    )

    total_departures = int(np.sum(agent_departures_quick))

    print(f"   ✅ Quick evaluation complete ({eval_time:.1f}s)")
    print(f"   📊 Agent vehicles (quick): {total_departures:,}")
    print(
        f"   📈 Quick Variance Improvement: {improvements['variance_improvement_pct']:.1f}%"
    )
    print(f"   📉 Quick Peak Reduction: {improvements['peak_reduction_pct']:.1f}%")
    print(
        f"   ⏳ Quick Travel Time Penalty: {improvements['travel_time_penalty_pct']:.1f}%"
    )
    print(f"   ⭐ Quick Eval Score: {quick_eval_score:.2f}")

    return {
        "total_departures": total_departures,
        "evaluation_time": eval_time,
        "total_reward": total_reward,  # Keep original reward for logging
        "quick_eval_score": quick_eval_score,  # This is the new, more reliable score
        "eval_type": eval_type,
    }


def run_full_evaluation(
    agent: PPO, baseline_data: Dict, baseline_departures: np.ndarray, episode_num: int
) -> Dict:
    """Run FULL 24-hour evaluation, calculate a comprehensive score, and generate plots."""

    print(f"🌅 Running FULL 24-hour evaluation (Episode {episode_num})...")
    start_time = time.time()

    # --- Run Baseline Simulation to get Travel Times ---
    print("   🚗 Running baseline simulation for travel time comparison...")
    baseline_env = create_full_evaluation_environment(episode_num, is_baseline_run=True)
    obs, _ = baseline_env.reset()
    done = False
    while not done:
        _, _, terminated, truncated, _ = baseline_env.step(
            np.zeros(baseline_env.action_space.shape)
        )  # No pricing action
        done = terminated or truncated
    baseline_info = baseline_env.get_episode_info()
    baseline_env.close()  # Close the env to ensure files are written
    baseline_detailed_data = baseline_env.get_detailed_run_data()  # Now parse the files
    baseline_travel_times = np.array(baseline_info.get("avg_travel_times_per_slot", []))
    baseline_all_travel_times = baseline_detailed_data.get("all_travel_times", [])
    baseline_speeds = baseline_detailed_data.get("edge_speeds", {})
    baseline_queues = baseline_detailed_data.get("queue_lengths", {})
    print("   ✅ Baseline simulation complete.")

    # --- Run Agent Simulation ---
    print("   🤖 Running agent simulation...")
    agent_env = create_full_evaluation_environment(episode_num)
    obs, _ = agent_env.reset()
    total_reward = 0.0
    done = False
    agent.actor_critic.eval()

    while not done:
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(agent.device)
            action_tensor, _, _ = agent.actor_critic.act(obs_tensor)
            action = action_tensor.cpu().numpy().flatten()
        next_obs, reward, terminated, truncated, info = agent_env.step(action)
        done = terminated or truncated
        total_reward += reward
        obs = next_obs

    agent.actor_critic.train()
    eval_time = time.time() - start_time

    # Extract agent results
    agent_info = agent_env.get_episode_info()
    agent_env.close()  # Close the env to ensure files are written
    agent_detailed_data = agent_env.get_detailed_run_data()  # Now parse the files
    agent_departures = np.zeros(96)
    if hasattr(agent_env, "departed_vehicles_log") and agent_env.departed_vehicles_log:
        for _, departures, slot_idx in agent_env.departed_vehicles_log:
            if 0 <= slot_idx < 96:
                agent_departures[slot_idx] += departures
    agent_travel_times = np.array(agent_info.get("avg_travel_times_per_slot", []))
    agent_all_travel_times = agent_detailed_data.get("all_travel_times", [])
    agent_speeds = agent_detailed_data.get("edge_speeds", {})
    agent_queues = agent_detailed_data.get("queue_lengths", {})
    agent_revenue_per_slot = np.array(agent_info.get("revenue_per_slot", np.zeros(96)))
    agent_toll_profile = np.array(agent_info.get("toll_profile", np.zeros(96)))

    # --- Calculate Improvements and Final Score ---
    improvements = calculate_improvements(
        baseline_departures,
        agent_departures,
        baseline_all_travel_times,
        agent_all_travel_times,
    )

    # Use the same weights and sign as quick evaluation (variance improvement is positive)
    full_eval_score = (
        0.6 * improvements["peak_reduction_pct"]
        - 0.1 * improvements["travel_time_penalty_pct"]
        + 0.3 * improvements["variance_improvement_pct"]
    )

    # --- Generate and Log Plots ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    analysis_plot_file = f"generated_outputs/evaluation_plots/full_analysis_episode_{episode_num}_{timestamp}.png"
    travel_time_plot_file = f"generated_outputs/evaluation_plots/travel_time_episode_{episode_num}_{timestamp}.png"
    speed_plot_file = f"generated_outputs/evaluation_plots/speed_episode_{episode_num}_{timestamp}.png"
    dist_plot_file = (
        f"generated_outputs/evaluation_plots/dist_episode_{episode_num}_{timestamp}.png"
    )

    # Baseline pricing is fixed
    baseline_pricing = np.full((96, 5), 2.50)

    create_comprehensive_analysis_plot(
        baseline_departures,
        agent_departures,
        baseline_pricing,
        agent_revenue_per_slot,
        agent_toll_profile,
        analysis_plot_file,
    )

    create_travel_time_comparison_plot(
        baseline_travel_times,
        agent_travel_times,
        travel_time_plot_file,
    )

    plot_average_speed_comparison(
        baseline_speeds,
        agent_speeds,
        speed_plot_file,
    )

    plot_travel_time_distribution(
        baseline_all_travel_times,
        agent_all_travel_times,
        dist_plot_file,
    )

    print(f"   ✅ Full evaluation complete ({eval_time:.1f}s)")
    print(f"   📊 Agent vehicles: {np.sum(agent_departures):,.0f}")
    print(
        f"   📈 Variance improvement: {improvements['variance_improvement_pct']:.1f}%"
    )
    print(f"   📉 Peak reduction: {improvements['peak_reduction_pct']:.1f}%")
    print(f"   ⏳ Travel time penalty: {improvements['travel_time_penalty_pct']:.1f}%")
    print(f"   ⭐ Full Eval Score: {full_eval_score:.2f}")

    return {
        "agent_departures": agent_departures.tolist(),
        "total_departures": int(np.sum(agent_departures)),
        "evaluation_time": eval_time,
        "total_reward": total_reward,
        "analysis_plot_file": analysis_plot_file,
        "travel_time_plot_file": travel_time_plot_file,
        "speed_plot_file": speed_plot_file,
        "dist_plot_file": dist_plot_file,
        "full_eval_score": full_eval_score,
        "agent_info": agent_info,  # Pass the full info dict back
        **improvements,
    }


def calculate_improvements(
    baseline_departures: np.ndarray,
    agent_departures: np.ndarray,
    baseline_travel_times: np.ndarray,
    agent_travel_times: np.ndarray,
) -> Dict:
    """Calculate improvement metrics, including travel time penalty."""

    # --- Standard Metrics ---
    baseline_variance = np.var(baseline_departures)
    agent_variance = np.var(agent_departures)
    variance_improvement = (
        (baseline_variance - agent_variance) / (baseline_variance + 1e-6)
    ) * 100

    baseline_peak = np.max(baseline_departures)
    agent_peak = np.max(agent_departures)
    peak_reduction = ((baseline_peak - agent_peak) / baseline_peak) * 100

    baseline_std = np.std(baseline_departures)
    agent_std = np.std(agent_departures)
    std_improvement = ((baseline_std - agent_std) / baseline_std) * 100

    baseline_cv = (
        baseline_std / np.mean(baseline_departures)
        if np.mean(baseline_departures) > 0
        else 0
    )
    agent_cv = (
        agent_std / np.mean(agent_departures) if np.mean(agent_departures) > 0 else 0
    )
    cv_improvement = (
        ((baseline_cv - agent_cv) / baseline_cv) * 100 if baseline_cv > 0 else 0
    )

    # --- New Travel Time Penalty ---
    baseline_avg_travel_time = (
        np.mean(baseline_travel_times) if len(baseline_travel_times) > 0 else 0
    )
    agent_avg_travel_time = (
        np.mean(agent_travel_times) if len(agent_travel_times) > 0 else 0
    )

    travel_time_penalty = 0.0
    if baseline_avg_travel_time > 0:
        travel_time_penalty = (
            (agent_avg_travel_time - baseline_avg_travel_time)
            / baseline_avg_travel_time
        ) * 100  # As a percentage

    # --- NEW: 95th Percentile Travel Time ---
    baseline_p95_travel_time = (
        np.percentile(baseline_travel_times, 95)
        if len(baseline_travel_times) > 0
        else 0
    )
    agent_p95_travel_time = (
        np.percentile(agent_travel_times, 95) if len(agent_travel_times) > 0 else 0
    )

    return {
        "variance_improvement_pct": variance_improvement,
        "peak_reduction_pct": peak_reduction,
        "std_improvement_pct": std_improvement,
        "cv_improvement_pct": cv_improvement,
        "travel_time_penalty_pct": travel_time_penalty,
        "baseline_variance": baseline_variance,
        "agent_variance": agent_variance,
        "baseline_peak": baseline_peak,
        "agent_peak": agent_peak,
        "baseline_avg_travel_time": baseline_avg_travel_time,
        "agent_avg_travel_time": agent_avg_travel_time,
        "baseline_p95_travel_time": baseline_p95_travel_time,
        "agent_p95_travel_time": agent_p95_travel_time,
    }


def create_simple_plot(
    baseline_data: Dict,
    agent_departures: np.ndarray,
    improvements: Dict,
    output_file: str,
    episode_num: int,
):
    """Create simplified comparison plot."""

    baseline_departures = np.array(baseline_data["departures_per_slot"])
    time_hours = np.arange(len(baseline_departures)) * 0.25

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Episode {episode_num}: Quick Comparison", fontsize=12)

    # Plot 1: Traffic comparison
    ax1 = axes[0]
    ax1.plot(
        time_hours, baseline_departures, "r-", linewidth=2, label="Baseline", alpha=0.8
    )
    ax1.plot(time_hours, agent_departures, "b-", linewidth=2, label="Agent", alpha=0.8)
    ax1.set_title("Traffic Comparison")
    ax1.set_xlabel("Time (Hours)")
    ax1.set_ylabel("Vehicles per slot")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Improvement metrics
    ax2 = axes[1]
    metrics = ["Variance", "Peak", "Std Dev"]
    values = [
        improvements["variance_improvement_pct"],
        improvements["peak_reduction_pct"],
        improvements["std_improvement_pct"],
    ]
    colors = ["green" if v > 0 else "red" for v in values]
    ax2.bar(metrics, values, color=colors, alpha=0.7)
    ax2.set_title("Improvements (%)")
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_file, dpi=100, bbox_inches="tight")  # Lower DPI for speed
    plt.close()


def log_wandb_plots(episode_info: Dict, episode_num: int):
    """Logs all custom plots to Weights & Biases after saving them locally."""

    wandb_data = episode_info.get("wandb_logging", {})
    if not wandb_data:
        return

    log_data = {}
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = "generated_outputs/evaluation_plots"

    # --- Persona Vehicle Counts ---
    if "persona_counts" in wandb_data and wandb_data["persona_counts"]:
        persona_counts = wandb_data["persona_counts"]
        personas = list(persona_counts.keys())
        counts = list(persona_counts.values())

        plt.figure(figsize=(10, 6))
        plt.bar(personas, counts, color="coral")
        plt.xlabel("Persona")
        plt.ylabel("Vehicle Count")
        plt.title(f"Episode {episode_num}: Persona Vehicle Counts")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        plot_file = f"{output_dir}/persona_counts_episode_{episode_num}_{timestamp}.png"
        plt.savefig(plot_file, dpi=100, bbox_inches="tight")
        log_data["Persona Vehicle Counts"] = wandb.Image(plot_file)
        plt.close()

    # --- Persona Shift Analysis ---
    if "persona_shift_counts" in wandb_data and wandb_data["persona_shift_counts"]:
        shift_counts = wandb_data["persona_shift_counts"]
        shift_personas = list(shift_counts.keys())
        shift_values = list(shift_counts.values())

        plt.figure(figsize=(10, 6))
        plt.bar(shift_personas, shift_values, color="skyblue")
        plt.xlabel("Persona")
        plt.ylabel("Number of Tactical Shifts")
        plt.title(f"Episode {episode_num}: Persona Shift Analysis")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        plot_file = f"{output_dir}/persona_shifts_episode_{episode_num}_{timestamp}.png"
        plt.savefig(plot_file, dpi=100, bbox_inches="tight")
        log_data["Persona Shift Analysis"] = wandb.Image(plot_file)
        plt.close()

    # --- Demand Profile Comparison ---
    if "initial_demand_profile" in wandb_data:
        initial_demand = np.array(wandb_data["initial_demand_profile"])
        post_strategic = np.array(wandb_data["post_strategic_demand_profile"])
        final_demand = np.array(wandb_data["final_demand_profile"])
        time_hours = np.arange(len(initial_demand)) * 0.25

        plt.figure(figsize=(15, 7))
        plt.plot(time_hours, initial_demand, "r--", label="Initial Demand", alpha=0.7)
        plt.plot(
            time_hours, post_strategic, "b-.", label="Post-Strategic Booking", alpha=0.7
        )
        plt.plot(
            time_hours, final_demand, "g-", label="Final Demand (Agent)", alpha=0.9
        )
        plt.xlabel("Time of Day (Hour)")
        plt.ylabel("Vehicle Departures")
        plt.title(f"Episode {episode_num}: Demand Profile Comparison")
        plt.legend()
        plt.grid(True, alpha=0.4)
        plt.tight_layout()

        plot_file = f"{output_dir}/demand_profile_episode_{episode_num}_{timestamp}.png"
        plt.savefig(plot_file, dpi=100, bbox_inches="tight")
        log_data["Demand Profile Comparison"] = wandb.Image(plot_file)
        plt.close()

    # --- Tactical Shifts per Time Slot by Persona ---
    if "persona_decision_log" in wandb_data and wandb_data["persona_decision_log"]:
        from collections import defaultdict

        log = wandb_data["persona_decision_log"]
        shifts_by_slot = defaultdict(lambda: defaultdict(int))
        personas = set()

        for entry in log:
            if entry["shifted"]:
                slot = entry["slot_idx"]
                persona = entry["persona"]
                shifts_by_slot[slot][persona] += 1
                personas.add(persona)

        if shifts_by_slot:
            plt.figure(figsize=(15, 7))
            sorted_personas = sorted(list(personas))

            # Prepare data for plotting
            slots = sorted(shifts_by_slot.keys())
            for persona in sorted_personas:
                counts = [shifts_by_slot[slot].get(persona, 0) for slot in slots]
                plt.plot(
                    slots,
                    counts,
                    label=persona,
                    marker="o",
                    linestyle="-",
                    markersize=4,
                )

            plt.xlabel("Time Slot (15-min intervals)")
            plt.ylabel("Number of Tactical Shifts")
            plt.title(
                f"Episode {episode_num}: Tactical Shifts per Time Slot by Persona"
            )
            plt.legend()
            plt.grid(True, alpha=0.4)

            plot_file = f"{output_dir}/shifts_per_timeslot_episode_{episode_num}_{timestamp}.png"
            plt.savefig(plot_file, dpi=100, bbox_inches="tight")
            log_data["Shifts per Timeslot"] = wandb.Image(plot_file)
            plt.close()

    if log_data:
        wandb.log(log_data)


def run_ppo_episode_batch(
    agent: PPO, env: SumoEnv, num_episodes: int = 5
) -> Tuple[float, Dict]:
    """
    Runs a batch of training episodes for the PPO agent.

    This function follows an episode-centric training loop:
    1. Collect experiences for one full episode.
    2. At the end of the episode, calculate advantages (GAE).
    3. Update the agent's policy using the collected data.
    4. Clear the memory and repeat for the next episode.

    Args:
        agent: The PPO agent to be trained.
        env: The SumoEnv environment.
        num_episodes: The number of full episodes to run in this batch.

    Returns:
        A tuple containing the total reward accumulated over the batch and a
        dictionary of info from the last completed episode.
    """
    batch_total_reward = 0
    batch_total_steps = 0

    print(f"   🔄 Starting PPO training batch of {num_episodes} episodes.")

    for episode_num in range(1, num_episodes + 1):
        # 1. Reset environment and memory for the new episode
        obs, _ = env.reset()
        agent.memory.clear_memory()  # Clear memory at the start of each episode

        done = False
        episode_reward = 0

        # 2. Run one full episode and collect experiences
        while not done:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(agent.device)
                action_tensor, action_logprob, value = agent.actor_critic.act(
                    obs_tensor
                )
                action = action_tensor.cpu().numpy().flatten()

            clipped_action = np.clip(
                action, env.action_space.low, env.action_space.high
            )
            next_obs, reward, terminated, truncated, info = env.step(clipped_action)
            done = terminated or truncated

            # Store the transition in the agent's memory buffer
            agent.memory.push(obs, action, reward, value.item(), action_logprob.item())

            obs = next_obs
            episode_reward += reward
            batch_total_steps += 1
            agent.global_step += 1

        # 3. Process experiences and optimize at the end of the episode
        # Calculate the value of the last state for GAE calculation
        if truncated:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(next_obs).unsqueeze(0).to(agent.device)
                last_value = agent.actor_critic.get_value(obs_tensor).item()
        else:  # Episode terminated normally
            last_value = 0.0

        # Calculate Generalized Advantage Estimation (GAE)
        agent.memory.GAE_cal(last_value)

        # Optimize the policy using all experiences from the completed episode
        print(
            f"     🧠 Episode {episode_num} finished. Optimizing with {agent.memory.idx} new experiences..."
        )
        agent.optimise()
        # Note: The memory is cleared at the start of the next episode loop

        batch_total_reward += episode_reward
        print(
            f"     ✅ Episode {episode_num}/{num_episodes} completed. Reward: {episode_reward:.2f}"
        )

    # After the batch is complete, gather info from the final episode
    final_episode_info = (
        env.get_episode_info() if hasattr(env, "get_episode_info") else {}
    )
    final_episode_info.update(
        {
            "total_reward_over_batch": batch_total_reward,
            "total_steps_in_batch": batch_total_steps,
            "episodes_completed": num_episodes,
        }
    )

    return batch_total_reward, final_episode_info


def optimized_training_system(
    num_episodes: int = 100,
    quick_eval_frequency: int = 5,  # Quick eval every 5 episodes
    full_eval_frequency: int = 25,  # Full eval every 25 episodes
    training_duration_hours: float = 1.5,
    training_periods: List[str] = [
        "morning_peak",
        "afternoon_peak",
        "mid_day_off_peak",
        "early_morning",
        "off_peak_night",
    ],
    quick_eval_type: str = "segmented_peak",  # "segmented_peak" runs 3×2-h windows
    pretrained_weights_path: str = None,  # Optional path to pretrained weights
):
    """Optimized training system with progressive evaluation."""

    # Create output directories
    os.makedirs("generated_outputs/models", exist_ok=True)
    os.makedirs("generated_outputs/evaluation_plots", exist_ok=True)

    # Load baseline data
    baseline_data, baseline_departures = load_real_baseline_data()

    # Initialize WandB
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wandb.init(
        project="optimized-rl-traffic-training",
        name=f"optimized_training_{timestamp}",
        config={
            "num_episodes": num_episodes,
            "quick_eval_frequency": quick_eval_frequency,
            "full_eval_frequency": full_eval_frequency,
            "training_duration_hours": training_duration_hours,
            "training_periods": training_periods,
            "quick_eval_type": quick_eval_type,
        },
    )

    # Create initial training environment to get observation/action spaces
    # temp_env = create_training_environment("morning_peak", training_duration_hours)

    temp_env = create_full_day_training_env(baseline_data, baseline_departures)
    # Create PPO agent
    print(f"🤖 Creating PPO agent...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Device: {device}")

    # Stable hyperparameter configuration
    agent = PPO(
        gamma=0.99,
        lamb=0.95,
        eps_clip=0.2,
        K_epochs=8,  # Increased epochs for more learning per batch
        observation_space=temp_env.observation_space,
        action_space=temp_env.action_space,
        num_cells=256,
        layer_num=3,
        actor_lr=3e-5,  # Lowered actor learning rate for stability
        critic_lr=3e-5,  # Lowered critic learning rate for stability
        memory_size=128,
        minibatch_size=32,
        max_training_iter=200,
        cal_total_loss=True,
        c1=0.5,  # Standard value loss coefficient
        c2=0.01,  # Small, constant entropy bonus to encourage exploration
        early_stop=True,
        kl_threshold=0.01,  # Stricter KL threshold for early stopping
        parameters_hardshare=True,
        max_grad_norm=0.5,
        device=device,
        use_wandb=True,  # ENABLED
    )

    # --- Load pretrained weights if provided ---
    if pretrained_weights_path and os.path.exists(pretrained_weights_path):
        print(f"🔄 Loading pretrained weights from {pretrained_weights_path}")
        agent.actor_critic.load_state_dict(
            torch.load(pretrained_weights_path, map_location=device)
        )

    temp_env.close()

    # Track best models with smoothed scores
    best_quick_score = float("-inf")
    best_full_score = float("-inf")
    best_quick_episode = 0
    best_full_episode = 0

    # Add exponential moving average for smoother best score tracking
    score_ema = None
    ema_alpha = 0.3  # Smoothing factor
    consecutive_improvements = 0  # Track improvement streaks

    # Add reward tracking for better monitoring
    reward_history = []
    reward_ema = 0.0

    print(f"🧠 OPTIMIZED SMART TRAINING")
    print(f"============================================================")
    print(f"📊 Episodes: {num_episodes}")
    print(
        f"⚡ Quick evaluation every {quick_eval_frequency} episodes ({quick_eval_type})"
    )
    print(f"🌅 Full evaluation every {full_eval_frequency} episodes")
    print(f"⏱ Training duration: {training_duration_hours} hours per episode")
    print(f"🎯 Training periods: {', '.join(training_periods)}")
    print(f"🔄 Using fixed entropy coefficient: {agent.c2}")
    print(f"📈 Learning rate scheduling: Enabled (decay every 20 episodes)")

    # Curriculum learning: start with easier periods, gradually add complexity
    period_weights = [0.45, 0.45, 0.04, 0.03, 0.03]  # Define period weights
    initial_entropy_coeff = 0.001  # Start much lower than 0.02 or 0.01
    final_entropy_coeff = 0.0  # Decay all the way to zero.
    decay_episodes = 50  # Force it to decay within the next 25 episodes.

    # Training loop
    for episode in range(1, num_episodes + 1):
        episode_start_time = time.time()

        current_entropy_coeff = agent.c2

        max_total_steps = 7500

        decay_progress = min(1.0, agent.global_step / max_total_steps)
        current_entropy_coeff = initial_entropy_coeff * (
            1.0 - decay_progress
        )  # Linear decay to zero
        agent.c2 = current_entropy_coeff
        # agent.c2 = 0.0

        # Optional: Learning rate scheduling (cosine annealing)
        # if episode % 20 == 0:  # Every 20 episodes
        #     lr_decay = 0.95
        #     for param_group in agent.actor_critic_opt.param_groups:
        #         param_group["lr"] *= lr_decay
        #         print(f"   📉 Learning rate decayed to {param_group['lr']:.2e}")
        #

        import math

        initial_lr = 3e-5  # The low LR we set before
        final_lr = 1e-6  # A very low final LR

        # Cosine Annealing Schedule
        # cosine_progress = min(1.0, agent.global_step / max_total_steps)
        cosine_progress = episode / num_episodes

        cosine_decay = 0.5 * (1 + math.cos(math.pi * cosine_progress))
        current_lr = final_lr + (initial_lr - final_lr) * cosine_decay

        # Apply this to the optimizer
        for param_group in agent.actor_critic_opt.param_groups:
            param_group["lr"] = current_lr

        # --- CURRICULUM LEARNING ---
        # Gradually introduce more complex training scenarios
        if episode <= 30:
            # Phase 1: Master morning peak only
            current_periods = ["morning_peak"]
            current_weights = [1.0]
        elif episode <= 60:
            # Phase 2: Add afternoon peak
            current_periods = ["afternoon_peak"]
            current_weights = [1.0]
        else:
            # Phase 3: Full complexity
            current_periods = training_periods
            current_weights = period_weights

        period = random.choices(current_periods, weights=current_weights, k=1)[0]

        # Create training environment
        # env = create_training_environment(
        #     period, training_duration_hours, baseline_departures, baseline_data
        # )
        #
        env = create_full_day_training_env(baseline_data, baseline_departures)

        print(f"\n📈 Episode {episode}/{num_episodes}")

        # Run training episode with proper PPO rollouts
        start_time = time.time()
        # total_reward, episode_info = run_proper_ppo_training(agent, env, num_rollouts=2)
        total_reward, episode_info = run_ppo_episode_batch(agent, env, num_episodes=1)
        episode_time = time.time() - start_time

        env.close()

        # Track reward trends for better monitoring
        reward_history.append(total_reward)
        if len(reward_history) > 10:
            reward_history.pop(0)  # Keep only last 10 episodes

        # Update reward EMA for trend analysis
        if reward_ema == 0.0:
            reward_ema = total_reward
        else:
            reward_ema = 0.7 * reward_ema + 0.3 * total_reward

        # Detect reward improvements
        recent_avg = (
            np.mean(reward_history[-5:]) if len(reward_history) >= 5 else total_reward
        )
        is_improving = recent_avg > reward_ema * 1.1  # 10% improvement threshold

        # Check if episode failed due to environment error
        if "error" in episode_info:
            print(f"   ❌ Episode failed: {episode_info['error']}")
            print(f"   🔄 Applying crash penalty and continuing...")
            # Apply large negative reward for crashes
            total_reward = -5000  # Large, fixed penalty for causing crashes
            episode_info["crash_penalty"] = True
            episode_info["total_reward"] = total_reward

            # Still log the crash for learning
            wandb.log(
                {
                    "episode": episode,
                    "training_reward": total_reward,
                    "crash_penalty": True,
                    "training_time": episode_time,
                    "period": period,
                }
            )
            continue

        print(f"   🎯 Period: {period}")
        print(f"   🎖 Reward: {total_reward:.2f} (EMA: {reward_ema:.2f})")
        print(f"   🚗 Departures: {episode_info.get('total_departures', 'N/A')}")
        print(
            f"   📊 Episodes in training: {episode_info.get('episodes_completed', 1)}"
        )
        print(f"   ⏱ Time: {episode_time:.1f}s")
        if is_improving:
            print(f"   📈 Training reward improving! 🔥")

        # Log training metrics
        wandb.log(
            {
                "episode": episode,
                "training_reward": total_reward,
                "training_reward_ema": reward_ema,
                "training_departures": episode_info.get("total_departures", 0),
                "training_episodes_completed": episode_info.get(
                    "episodes_completed", 1
                ),
                "training_time": episode_time,
                "period": period,
                "entropy_coefficient": current_entropy_coeff,
                "learning_rate": agent.actor_critic_opt.param_groups[0]["lr"],
                "is_improving": is_improving,
                "reward_trend": "improving" if is_improving else "stable",
            }
        )

        # --- POLICY REFRESH MECHANISM ---
        # If no improvement for many episodes, add some exploration noise
        if episode % 30 == 0 and consecutive_improvements == 0:
            print(f"   🔄 No recent improvements. Adding exploration noise...")
            # Temporarily increase entropy coefficient
            agent.c2 = min(0.1, agent.c2 * 2.0)
            # Add small amount of noise to policy parameters
            with torch.no_grad():
                for param in agent.actor_critic.parameters():
                    param.add_(torch.randn_like(param) * 0.01)

        # Quick evaluation
        if episode % quick_eval_frequency == 0:
            eval_results = run_quick_evaluation(
                agent, baseline_data, episode, quick_eval_type
            )

            # Track if this is the best quick evaluation with smoothed scoring
            current_score = eval_results["quick_eval_score"]

            # Update exponential moving average
            if score_ema is None:
                score_ema = current_score
            else:
                score_ema = ema_alpha * current_score + (1 - ema_alpha) * score_ema

            # Use both raw score and EMA for best model selection
            # This reduces the impact of evaluation noise
            if current_score > best_quick_score or (
                current_score > 0.9 * best_quick_score
                and score_ema > best_quick_score * 0.95
            ):
                if current_score > best_quick_score:
                    consecutive_improvements += 1
                    best_quick_score = current_score
                    best_quick_episode = episode

                    # Save best quick model
                    quick_model_path = f"generated_outputs/models/best_quick_model_episode_{episode}_{timestamp}.pt"
                    torch.save(agent.actor_critic.state_dict(), quick_model_path)
                    print(
                        f"   🏆 NEW BEST QUICK MODEL! Score: {current_score:.2f} (EMA: {score_ema:.2f})"
                    )
                    print(f"   💾 Saved: {quick_model_path}")
                    print(f"   🔥 Improvement streak: {consecutive_improvements}")
            else:
                consecutive_improvements = 0

            # Log quick evaluation metrics
            wandb.log(
                {
                    "quick_eval_episode": episode,
                    "quick_eval_reward": eval_results["total_reward"],
                    "quick_eval_departures": eval_results["total_departures"],
                    "quick_eval_time": eval_results["evaluation_time"],
                    "quick_eval_score": current_score,
                    "quick_eval_score_ema": score_ema,
                    "best_quick_score": best_quick_score,
                    "entropy_coefficient": current_entropy_coeff,
                    "consecutive_improvements": consecutive_improvements,
                    # Detailed breakdown of the score components
                    "quick_eval_peak_reduction_pct": eval_results.get(
                        "peak_reduction_pct", 0
                    ),
                    "quick_eval_travel_time_penalty_pct": eval_results.get(
                        "travel_time_penalty_pct", 0
                    ),
                    "quick_eval_variance_improvement_pct": eval_results.get(
                        "variance_improvement_pct", 0
                    ),
                }
            )

        # Full evaluation (less frequent) - THIS IS NOW DISABLED DURING THE LOOP
        # if episode % full_eval_frequency == 0:
        #     ... (code for periodic full evaluation is removed)

        # Log episode summary
        episode_total_time = time.time() - episode_start_time
        wandb.log(
            {
                "episode_total_time": episode_total_time,
            }
        )

    print(f"\n🎉 Training completed!")
    print(
        f"🏅 Best quick model found at Episode {best_quick_episode} (Score: {best_quick_score:.2f})"
    )

    # --- FINAL FULL EVALUATION ---
    # After training, load the best quick model and run a single full 24h evaluation
    if best_quick_score > 0:
        print("\n\n" + "=" * 60)
        print(
            f"🚀 Running FINAL 24-hour evaluation on best model from episode {best_quick_episode}..."
        )
        best_model_path = f"generated_outputs/models/best_quick_model_episode_{best_quick_episode}_{timestamp}.pt"

        if os.path.exists(best_model_path):
            # Load the best model state into the agent
            agent.actor_critic.load_state_dict(torch.load(best_model_path))

            # Run the full evaluation
            final_eval_results = run_full_evaluation(
                agent, baseline_data, baseline_departures, best_quick_episode
            )

            # Log final results to wandb
            wandb.log(
                {
                    "final_full_eval_score": final_eval_results["full_eval_score"],
                    "final_variance_improvement": final_eval_results[
                        "variance_improvement_pct"
                    ],
                    "final_peak_reduction": final_eval_results["peak_reduction_pct"],
                    "final_travel_time_penalty": final_eval_results[
                        "travel_time_penalty_pct"
                    ],
                    "Final Comprehensive Analysis": wandb.Image(
                        final_eval_results["analysis_plot_file"]
                    ),
                    "Final Travel Time Comparison": wandb.Image(
                        final_eval_results["travel_time_plot_file"]
                    ),
                    "Final Speed Comparison": wandb.Image(
                        final_eval_results["speed_plot_file"]
                    ),
                    "Final Travel Time Distribution": wandb.Image(
                        final_eval_results["dist_plot_file"]
                    ),
                }
            )
            print(
                f"✅ Final evaluation complete. Score: {final_eval_results['full_eval_score']:.2f}"
            )
        else:
            print(
                f"⚠️ Could not find best model file to run final evaluation: {best_model_path}"
            )
    else:
        print("\n\n" + "=" * 60)
        print(
            "🚫 No model achieved a positive quick evaluation score. Skipping final 24-hour evaluation."
        )

    wandb.finish()


def run_hyperparameter_sweep():
    """Run hyperparameter sweep with quick evaluation focus."""

    print("🔍 HYPERPARAMETER SWEEP")
    print("=" * 50)
    print("🎯 Focus: PPO and reward parameters optimization")
    print("⚡ Evaluation: Quick evaluation only for speed")
    print("📊 Target metric: best_quick_score")

    def sweep_train():
        """Training function for hyperparameter sweep."""
        run = wandb.init()
        config = dict(wandb.config)

        # Extract configuration
        num_episodes = config.get("num_episodes", 25)
        quick_eval_frequency = config.get("quick_eval_frequency", 5)
        training_duration_hours = config.get("training_duration_hours", 1.5)

        # PPO parameters
        ppo_config = {
            "gamma": config.get("gamma", 0.99),
            "lamb": config.get("lamb", 0.95),
            "eps_clip": config.get("eps_clip", 0.2),
            "K_epochs": config.get("K_epochs", 1),
            "actor_lr": config.get("actor_lr", 3e-4),
            "critic_lr": config.get("critic_lr", 1e-3),
            "num_cells": config.get("num_cells", 128),
            "layer_num": config.get("layer_num", 3),
            "memory_size": config.get("memory_size", 6000),
            "minibatch_size": config.get("minibatch_size", 256),
            "max_grad_norm": config.get("max_grad_norm", 0.5),
            "c1": config.get("c1", 1.0),
            "c2": config.get("c2", 0.01),
            "early_stop": config.get("early_stop", True),
            "kl_threshold": config.get("kl_threshold", 0.05),
        }

        # Environment parameters
        env_config = {
            "minimum_toll_price": config.get("minimum_toll_price", 2.0),
            "max_toll_change": config.get("max_toll_change", 0.75),
            "peak_reduction_weight": config.get("peak_reduction_weight", 1.0),
            "toll_penalty_weight": config.get("toll_penalty_weight", 0.1),
            "baseline_peak": config.get("baseline_peak", 6000),
        }

        # Create output directories
        os.makedirs("generated_outputs/models", exist_ok=True)
        os.makedirs("generated_outputs/evaluation_plots", exist_ok=True)

        # Load baseline data
        baseline_data, baseline_departures = load_real_baseline_data()

        # Create initial training environment with custom parameters
        temp_env = create_training_environment_with_config(
            "morning_peak", training_duration_hours, env_config
        )

        # Create PPO agent with sweep configuration
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        agent = PPO(
            gamma=ppo_config["gamma"],
            lamb=ppo_config["lamb"],
            eps_clip=ppo_config["eps_clip"],
            K_epochs=ppo_config["K_epochs"],
            observation_space=temp_env.observation_space,
            action_space=temp_env.action_space,
            num_cells=ppo_config["num_cells"],
            layer_num=ppo_config["layer_num"],
            actor_lr=ppo_config["actor_lr"],
            critic_lr=ppo_config["critic_lr"],
            memory_size=15000,  # Increased to fit long episodes
            minibatch_size=ppo_config["minibatch_size"],
            max_training_iter=200,
            cal_total_loss=True,
            c1=ppo_config["c1"],
            c2=ppo_config["c2"],
            early_stop=ppo_config["early_stop"],
            kl_threshold=ppo_config["kl_threshold"],
            parameters_hardshare=True,
            max_grad_norm=ppo_config["max_grad_norm"],
            device=device,
            use_wandb=False,
        )

        temp_env.close()

        # Track best quick score
        best_quick_score = float("-inf")
        training_periods = ["morning_peak", "afternoon_peak", "mid_afternoon"]

        # Training loop (sweep optimized)
        for episode in range(1, num_episodes + 1):
            # Select training period
            period = random.choice(training_periods)

            # Create training environment with custom config
            env = create_training_environment_with_config(
                period, training_duration_hours, env_config
            )

            # Run training episode
            total_reward, episode_info = run_proper_ppo_training(
                agent, env, num_rollouts=1
            )
            env.close()

            # Handle crashes
            if "error" in episode_info:
                total_reward = -5000
                wandb.log(
                    {
                        "episode": episode,
                        "training_reward": total_reward,
                        "crash_penalty": True,
                        "period": period,
                    }
                )
                continue

            # Log training metrics
            wandb.log(
                {
                    "episode": episode,
                    "training_reward": total_reward,
                    "training_departures": episode_info.get("total_departures", 0),
                    "period": period,
                }
            )

            # Quick evaluation only (no full evaluation for sweep)
            if episode % quick_eval_frequency == 0:
                eval_results = run_quick_evaluation(
                    agent, baseline_data, episode, "daily_sample"
                )

                # Use the reliable quick_eval_score for hyperparameter optimization
                current_score = eval_results["quick_eval_score"]

                if current_score > best_quick_score:
                    best_quick_score = current_score

                # Log evaluation metrics
                wandb.log(
                    {
                        "quick_eval_episode": episode,
                        "quick_eval_reward": eval_results["total_reward"],
                        "quick_eval_departures": eval_results["total_departures"],
                        "quick_eval_score": current_score,
                        "best_quick_score": best_quick_score,
                    }
                )

        # Final score for hyperparameter optimization
        wandb.log({"final_best_quick_score": best_quick_score})
        wandb.finish()

    # Initialize and run sweep
    sweep_id = wandb.sweep(
        sweep=sweep_configuration, project="optimized-rl-traffic-sweep"
    )

    print(f"🚀 Starting sweep with ID: {sweep_id}")
    print("⏱️ Estimated time: 2-4 hours depending on configuration")

    # Run sweep with specified number of trials
    wandb.agent(sweep_id, function=sweep_train, count=30)  # 30 trials

    print("✅ Hyperparameter sweep completed!")
    print(f"📊 Check results at: https://wandb.ai")


def create_training_environment_with_config(
    time_period: str, duration_hours: float, env_config: Dict
) -> SumoEnv:
    """Create environment with custom configuration for sweep."""

    periods = {
        "morning_peak": (7 * 3600, 9 * 3600),  # 7:00-9:00 AM (2 hours)
        "afternoon_peak": (15 * 3600, 20 * 3600),  # 5:00-7:00 PM (2 hours)
        "mid_day_off_peak": (10 * 3600, 15 * 3600),  # NEW: 11:00 AM - 1:00 PM
        "early_morning": (0 * 3600, 5 * 3600),  # NEW: 5:00 AM - 7:00 AM
        "off_peak_night": (19 * 3600, 24 * 3600),  # NEW: 10:00 PM - 12:00 AM
    }

    if time_period == "random_peak":
        time_period = random.choice(["morning_peak", "afternoon_peak", "mid_afternoon"])

    start_time, end_time = periods[time_period]
    sim_duration = int(2 * 3600)  # 2 hours for focused training window

    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["48290550"],  # Only North edge
        sim_max_steps=sim_duration,
        start_time_seconds=start_time,
        time_slot_duration=900,
        sumo_gui=False,
        sim_step_length=1.0,  # CHANGED from 10 for higher fidelity
        max_toll_value=5.0,
        max_toll_change=1,
        enable_strategic_shifting=False,
    )
    return env


def create_full_day_training_env(
    baseline_data: Dict, baseline_departures: np.ndarray
) -> SumoEnv:
    """Creates a SUMO environment for a full 24-hour training episode."""
    print("🌍 Creating a FULL 24-HOUR training environment...")

    # For a full-day run, the baseline is the overall baseline
    full_day_baseline_peak = np.max(baseline_departures)
    full_day_baseline_variance = np.var(baseline_departures)
    full_day_baseline_travel_time = (
        np.mean(
            [
                t
                for slot in baseline_data.get("avg_travel_times_per_slot", [])
                for t in slot
                if t > 0
            ]
        )
        if baseline_data.get("avg_travel_times_per_slot")
        else 304
    )

    print("full day baseline travel time", full_day_baseline_travel_time)

    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["48290550"],
        sim_max_steps=86400,  # 24 hours in seconds
        start_time_seconds=0,
        time_slot_duration=900,  # 15-minute agent steps
        sumo_gui=False,
        sim_step_length=10.0,
        # Use the full-day baselines for the reward function
        baseline_peak=full_day_baseline_peak,
        baseline_variance=full_day_baseline_variance,
        baseline_travel_time=full_day_baseline_travel_time,
        # Disable HGV shifting for a clean training signal
        enable_strategic_shifting=False,
    )
    return env


def run_quick_evaluation_with_config(
    agent: PPO, baseline_data: Dict, episode_num: int, eval_type: str, env_config: Dict
) -> Dict:
    """Run quick evaluation with custom environment configuration."""

    eval_env = create_quick_evaluation_environment(episode_num, eval_type)

    # Apply custom environment configuration
    if hasattr(eval_env, "MINIMUM_TOLL_PRICE"):
        eval_env.MINIMUM_TOLL_PRICE = env_config.get("minimum_toll_price", 2.0)
    eval_env.max_toll_change = env_config.get("max_toll_change", 0.75)

    # Update reward calculation parameters if possible
    if hasattr(eval_env, "_calculate_reward"):
        # Store original method
        original_calculate_reward = eval_env._calculate_reward

        def custom_calculate_reward():
            """Custom reward calculation with sweep parameters."""
            if not eval_env.departed_vehicles_log:
                return 0.0

            departures_per_slot = np.zeros(eval_env.num_time_slots)
            for _, count, slot_idx in eval_env.departed_vehicles_log:
                if 0 <= slot_idx < eval_env.num_time_slots:
                    departures_per_slot[slot_idx] += count

            # Peak reduction reward with configurable weight
            baseline_peak = env_config.get("baseline_peak", 6000)
            peak_reduction_weight = env_config.get("peak_reduction_weight", 1.0)
            agent_peak = np.max(departures_per_slot)
            peak_reduction = max(0, baseline_peak - agent_peak)
            peak_reward = (peak_reduction / baseline_peak) * peak_reduction_weight

            # Excessive toll penalty with configurable weight
            toll_penalty_weight = env_config.get("toll_penalty_weight", 0.1)
            excessive_toll_penalty = 0.0
            for toll in eval_env.current_toll_profile:
                if toll > 5.0:
                    excessive_toll_penalty += (toll - 5.0) ** 2
            excessive_toll_penalty = min(excessive_toll_penalty, 10.0)

            # Final reward with configurable weights
            final_reward = peak_reward - toll_penalty_weight * excessive_toll_penalty
            return float(np.clip(final_reward, -10.0, 10.0))

        # Replace method temporarily
        eval_env._calculate_reward = custom_calculate_reward

    start_time = time.time()

    # Run evaluation episode
    obs, _ = eval_env.reset()
    # Seed a flat €2.50 toll profile AFTER reset so that it persists
    eval_env.current_toll_profile[:] = 1.5

    total_reward = 0.0
    done = False
    step_count = 0

    agent.actor_critic.eval()

    while not done:
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(agent.device)
            action_tensor, _, _ = agent.actor_critic.act(obs_tensor)
            action = action_tensor.cpu().numpy().flatten()

        next_obs, reward, terminated, truncated, info = eval_env.step(action)
        done = terminated or truncated

        if "error" in info:
            eval_env.close()
            agent.actor_critic.train()
            return {
                "total_departures": 0,
                "evaluation_time": time.time() - start_time,
                "total_reward": -1000,
                "departure_ratio": 0.0,
                "estimated_improvement": -100,
                "eval_type": eval_type,
                "error": info["error"],
            }

        total_reward += reward
        step_count += 1
        obs = next_obs

    agent.actor_critic.train()
    eval_time = time.time() - start_time

    # Extract results
    episode_info = eval_env.get_episode_info()

    # Get departure data
    total_departures = 0
    if hasattr(eval_env, "departed_vehicles_log") and eval_env.departed_vehicles_log:
        for time_sec, departures, slot_idx in eval_env.departed_vehicles_log:
            total_departures += departures

    eval_env.close()

    # Simple improvement estimate
    baseline_total = baseline_data["total_departures"]
    departure_ratio = total_departures / baseline_total if baseline_total > 0 else 1.0
    estimated_improvement = (total_reward / 100) * 5

    return {
        "total_departures": total_departures,
        "evaluation_time": eval_time,
        "total_reward": total_reward,
        "departure_ratio": departure_ratio,
        "estimated_improvement": estimated_improvement,
        "eval_type": eval_type,
    }


import argparse


def main():
    """Main function with configuration options."""

    parser = argparse.ArgumentParser(description="Optimized Smart Training System")
    parser.add_argument(
        "--choice",
        type=str,
        default=None,
        help="Training configuration choice (1-6).",
    )
    parser.add_argument(
        "--ci",
        action="store_true",
        help="Run in CI mode (equivalent to --choice 1).",
    )
    parser.add_argument(
        "--pretrained-weights",
        type=str,
        default=None,
        help="Path to pretrained weights to load before training.",
    )
    args = parser.parse_args()

    is_interactive = os.isatty(0)
    choice = args.choice

    if args.ci:
        choice = "1"
    elif choice is None:
        if is_interactive:
            # Default to '2' in interactive mode if no choice is given
            choice = "2"
        else:
            # Default to '1' in non-interactive (non-CI) mode
            choice = "1"

    if choice not in ["1", "2", "3", "4", "5", "6"]:
        print(f"Invalid choice '{choice}'. Defaulting to 2 (Quick Training).")
        choice = "2"

    if not is_interactive and choice in ["5", "6"]:
        print(
            f"Choice '{choice}' requires interaction, which is not available in this environment."
        )
        print("Defaulting to Lightning Test (1).")
        choice = "1"

    print("🧠 OPTIMIZED SMART TRAINING")

    if is_interactive and args.choice is None and not args.ci:
        print("Choose training configuration:")
        print("1. Lightning Test (20 episodes, quick eval every 3, full eval every 15)")
        print("2. Quick Training (50 episodes, quick eval every 5, full eval every 20)")
        print(
            "3. Standard Training (100 episodes, quick eval every 10, full eval every 25)"
        )
        print(
            "4. Extended Training (200 episodes, quick eval every 10, full eval every 50)"
        )
        print("5. Custom")
        print("6. Hyperparameter Sweep (PPO & Reward optimization, quick eval only)")
        user_input = input(f"\nEnter choice (1-6) [default: {choice}]: ").strip()
        if user_input:
            choice = user_input

    if choice == "1":
        print("⚡ Lightning Test Configuration")
        optimized_training_system(
            num_episodes=20,
            quick_eval_frequency=3,
            full_eval_frequency=15,
            training_duration_hours=1.5,
            quick_eval_type="segmented_peak",
        )
    if choice == "1":
        print("⚡ Lightning Test Configuration")
        optimized_training_system(
            num_episodes=20,
            quick_eval_frequency=3,
            full_eval_frequency=15,
            training_duration_hours=1.5,
            quick_eval_type="segmented_peak",
            pretrained_weights_path=args.pretrained_weights,
        )
    elif choice == "2":
        print("🚀 Quick Training Configuration")
        optimized_training_system(
            num_episodes=50,
            quick_eval_frequency=5,
            full_eval_frequency=20,
            training_duration_hours=1.5,
            quick_eval_type="segmented_peak",
            pretrained_weights_path=args.pretrained_weights,
        )
    elif choice == "3":
        print(" Standard Training Configuration")
        optimized_training_system(
            num_episodes=100,
            quick_eval_frequency=10,
            full_eval_frequency=25,
            training_duration_hours=1.5,
            quick_eval_type="segmented_peak",
            pretrained_weights_path=args.pretrained_weights,
        )
    elif choice == "4":
        print("🏃 Extended Training Configuration")
        optimized_training_system(
            num_episodes=200,
            quick_eval_frequency=10,
            full_eval_frequency=50,
            training_duration_hours=1.5,
            quick_eval_type="segmented_peak",
            pretrained_weights_path=args.pretrained_weights,
        )
    elif choice == "5":
        print("🔧 Custom Configuration")
        num_episodes = int(input("Number of episodes: "))
        quick_freq = int(input("Quick eval frequency: "))
        full_freq = int(input("Full eval frequency: "))
        print(
            "Quick eval types: segmented_peak, peak_hours (2h), daily_sample (12h), short_day (12h)"
        )
        eval_type = input("Quick eval type: ").strip() or "segmented_peak"
        optimized_training_system(
            num_episodes=num_episodes,
            quick_eval_frequency=quick_freq,
            full_eval_frequency=full_freq,
            quick_eval_type=eval_type,
            pretrained_weights_path=args.pretrained_weights,
        )
    elif choice == "6":
        print("🔍 Hyperparameter Sweep Configuration")
        print("⚠️  Make sure you have wandb configured!")
        confirm = input("Proceed with sweep? (y/N): ").strip().lower()
        if confirm == "y":
            run_hyperparameter_sweep()
        else:
            print("Sweep cancelled.")
    else:
        print(f"Invalid choice '{choice}', exiting.")


if __name__ == "__main__":
    main()
