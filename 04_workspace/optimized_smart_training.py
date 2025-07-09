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
from plot_analysis import create_comprehensive_analysis_plot, create_travel_time_comparison_plot
from detailed_analysis_plotter import plot_average_speed_comparison, plot_queue_length_comparison, plot_travel_time_distribution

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
        "eps_clip": {"values": [0.1, 0.2, 0.3]},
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
        "c2": {"values": [0.01, 0.05, 0.1]},  # Entropy coefficient

        # Early Stopping
        "early_stop": {"values": [True, False]},
        "kl_threshold": {"values": [0.01, 0.05, 0.1]},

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
    "early_terminate": {
        "type": "hyperband",
        "min_iter": 5,
        "max_iter": 25,
        "s": 2
    }
}

def load_real_baseline_data(baseline_file="cached_baselines/baseline_24h_merged.json"):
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
    time_period: str, duration_hours: float = 1.5
) -> SumoEnv:
    """Create environment for specific training periods."""

    periods = {
        "morning_peak": (7 * 3600, 9 * 3600),  # 7:00-9:00 AM
        "afternoon_peak": (17 * 3600, 19 * 3600),  # 5:00-7:00 PM
        "mid_afternoon": (14 * 3600, 16 * 3600),  # 2:00-4:00 PM
        "random_peak": None,
    }

    if time_period == "random_peak":
        time_period = random.choice(["morning_peak", "afternoon_peak", "mid_afternoon"])

    start_time, end_time = periods[time_period]
    sim_duration = int(duration_hours * 3600)

    print(f"   🕐 Training period: {time_period}")
    print(f"   ⏱️ Duration: {duration_hours:.1f} hours ({sim_duration} seconds)")
    print(
        f"   🕐 Time range: {start_time // 3600:02d}:{(start_time % 3600) // 60:02d} - {end_time // 3600:02d}:{(end_time % 3600) // 60:02d}"
    )

    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["106130759", "360361373", "48290550", "4414080#0", "4402297"],
        sim_max_steps=sim_duration,
        start_time_seconds=start_time,
        time_slot_duration=900,  # 15 minutes
        sumo_gui=False,
        sim_step_length=1,  # 10 seconds per step for reasonable speed
    )

    print(
        f"   🔧 Environment: max_steps={env.sim_max_steps}, step_length={env.sim_step_length}"
    )
    print(
        f"   🔧 Expected episode steps: {env.sim_max_steps / env.sim_step_length:.0f}"
    )

    return env


def create_quick_evaluation_environment(
    episode_num: int = 0, eval_type: str = "peak_hours"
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
        toll_edge_ids=["106130759", "360361373", "48290550", "4414080#0", "4402297"],
        sim_max_steps=duration,
        time_slot_duration=900,
        sumo_gui=False,
        seed=eval_seed,
        sim_step_length=1,  # Use same optimized step length as training
    )

    print(
        f"   🔧 Eval environment: max_steps={env.sim_max_steps}, step_length={env.sim_step_length}"
    )
    print(f"   🔧 Expected eval steps: {env.sim_max_steps / env.sim_step_length:.0f}")

    return env


def create_full_evaluation_environment(episode_num: int = 0) -> SumoEnv:
    """Create environment for FULL 24-hour evaluation (use sparingly!)."""
    print("   🌅 FULL 24-hour evaluation")
    eval_seed = 42 + episode_num * 7
    print(f"   🎲 Evaluation seed: {eval_seed}")

    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["106130759", "360361373", "48290550", "4414080#0", "4402297"],
        sim_max_steps=86400,  # 24 hours
        time_slot_duration=900,
        sumo_gui=False,
        seed=eval_seed,
        sim_step_length=1,  # Use same optimized step length
    )

    print(
        f"   🔧 Full eval environment: max_steps={env.sim_max_steps}, step_length={env.sim_step_length}"
    )
    print(
        f"   🔧 Expected full eval steps: {env.sim_max_steps / env.sim_step_length:.0f}"
    )

    return env


def run_training_episode_optimized(agent: PPO, env: SumoEnv) -> Tuple[float, Dict]:
    """Run a single training episode with optimized performance."""

    obs, _ = env.reset()
    # total_reward = 0.0 # This is no longer the source of truth for the final reward
    step_count = 0
    done = False

    # Collect experiences for the entire episode first
    episode_experiences = []

    # Create progress bar for the episode
    # Estimate max steps based on simulation duration and step length
    max_estimated_steps = int(env.sim_max_steps / env.sim_step_length)

    # Debug information
    print(
        f"   📊 Episode setup: Duration={env.sim_max_steps}s, Step length={env.sim_step_length}s"
    )
    print(f"   📊 Estimated steps: {max_estimated_steps}")

    # If the estimate seems too high, cap it at a reasonable value
    if max_estimated_steps > 10000:
        print(
            f"   ⚠️  Estimate seems too high ({max_estimated_steps}), capping at 10000"
        )
        max_estimated_steps = 10000

    pbar = tqdm(
        total=max_estimated_steps,
        desc="Episode Progress",
        unit="steps",
        leave=False,
        ncols=100,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
    )

    episode_start_time = time.time()
    max_episode_duration = 600  # 10 minutes max per episode

    while not done:
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action_tensor, action_logprob, value = agent.actor_critic.act(obs_tensor)
            action = action_tensor.cpu().numpy().flatten()

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # Store experience for later processing
        episode_experiences.append(
            (obs, action, reward, value.item(), action_logprob.item())
        )

        # total_reward += reward # We no longer sum the (misleading) per-step rewards
        step_count += 1
        obs = next_obs

        # Update progress bar
        pbar.update(1)

        # Update total if we exceed the estimate
        if step_count > pbar.total:
            pbar.total = step_count + 100  # Add some buffer

        # Safety check: if episode is taking too long, terminate it
        episode_duration = time.time() - episode_start_time
        if episode_duration > max_episode_duration:
            print(
                f"\n   ⚠️ Episode timeout after {episode_duration:.1f}s ({step_count} steps). Terminating early."
            )
            done = True
            break

        # Safety check: if step count is unreasonably high, terminate
        if step_count > 50000:  # Reasonable maximum
            print(f"\n   ⚠️ Step count too high ({step_count}). Terminating early.")
            done = True
            break

    # Process all experiences at once at the end of the episode
    if episode_experiences:
        # --- REWARD FIX: Calculate the true terminal reward ---
        # The environment's step() provides a dense, revenue-based reward which is misleading.
        # We must use the comprehensive terminal reward for learning.
        final_reward = env._calculate_reward()
        print(f"   🧠 True terminal reward for GAE: {final_reward:.2f}")

        # Add all experiences to buffer, REPLACING the per-step reward with the final one
        for (
            exp_obs,
            exp_action,
            _,  # Original per-step reward is now ignored
            exp_value,
            exp_logprob,
        ) in episode_experiences:
            # We push the single, final reward for every step in the episode.
            agent.memory.push(exp_obs, exp_action, final_reward, exp_value, exp_logprob)

        # Calculate final value for GAE
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            last_value = (
                agent.actor_critic.get_value(obs_tensor).item() if not done else 0.0
            )

        # Calculate advantages for the entire buffer using the CORRECTED rewards
        agent.memory.GAE_cal(last_value)

        # Perform single optimization at episode end
        if agent.memory.idx >= agent.minibatch_size:
            pbar.set_description("Optimizing agent...")
            agent.optimise()
    agent.memory.clear_memory()

    # Close progress bar
    pbar.close()

    # Use the true final reward for logging and reporting
    total_reward = final_reward if 'final_reward' in locals() else -999

    print(
        f"[{time.strftime('%H:%M:%S')}] Episode complete. Steps: {step_count}, Reward: {total_reward:.2f}"
    )

    episode_info = env.get_episode_info()
    episode_info.update(
        {
            "total_reward": total_reward,
            "step_count": step_count,
            "avg_reward_per_step": total_reward / max(1, step_count),
        }
    )

    return total_reward, episode_info



def run_quick_evaluation(
    agent: PPO, baseline_data: Dict, episode_num: int, eval_type: str = "peak_hours"
) -> Dict:
    """Run QUICK evaluation (4-12 hours instead of 24)."""

    print(f"⚡ Running quick evaluation (Episode {episode_num})...")

    eval_env = create_quick_evaluation_environment(episode_num, eval_type)
    start_time = time.time()

    # Run evaluation episode
    obs, _ = eval_env.reset()
    total_reward = 0.0
    done = False
    step_count = 0

    agent.actor_critic.eval()

    # Create progress bar for evaluation
    max_estimated_steps = int(eval_env.sim_max_steps / eval_env.sim_step_length)
    eval_pbar = tqdm(
        total=max_estimated_steps,
        desc="Quick Evaluation",
        unit="steps",
        leave=False,
        ncols=100,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] Reward: {postfix}",
    )

    eval_start_time = time.time()
    max_eval_duration = 600  # 10 minutes max for quick eval

    while not done:
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action_tensor, _, _ = agent.actor_critic.act(obs_tensor)
            action = action_tensor.cpu().numpy().flatten()

        next_obs, reward, terminated, truncated, info = eval_env.step(action)
        done = terminated or truncated

        # Handle environment errors gracefully
        if "error" in info:
            print(f"   ⚠️ Quick evaluation error: {info['error']}")
            eval_pbar.close()
            eval_env.close()
            agent.actor_critic.train()
            return {
                "total_departures": 0,
                "evaluation_time": time.time() - start_time,
                "total_reward": -1000,  # Penalty for failed evaluation
                "departure_ratio": 0.0,
                "estimated_improvement": -100,
                "eval_type": eval_type,
                "error": info["error"],
            }

        total_reward += reward
        step_count += 1
        obs = next_obs

        # Update progress bar
        eval_pbar.update(1)
        eval_pbar.set_postfix_str(f"{total_reward:.2f}")

        # Safety check: if evaluation is taking too long, terminate it
        eval_duration = time.time() - eval_start_time
        if eval_duration > max_eval_duration:
            print(
                f"\n   ⚠️ Quick eval timeout after {eval_duration:.1f}s ({step_count} steps). Terminating early."
            )
            done = True
            break

    # Close progress bar
    eval_pbar.close()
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

    print(f"   ✅ Quick evaluation complete ({eval_time:.1f}s)")
    print(f"   📊 Agent vehicles: {total_departures:,}")

    # Simple improvement estimate (not as accurate as full eval, but much faster)
    baseline_total = baseline_data["total_departures"]
    departure_ratio = total_departures / baseline_total if baseline_total > 0 else 1.0

    # Rough variance improvement estimate based on reward
    estimated_improvement = (total_reward / 100) * 5  # Heuristic scaling

    return {
        "total_departures": total_departures,
        "evaluation_time": eval_time,
        "total_reward": total_reward,
        "departure_ratio": departure_ratio,
        "estimated_improvement": estimated_improvement,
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
    baseline_env = create_full_evaluation_environment(episode_num)
    obs, _ = baseline_env.reset()
    done = False
    while not done:
        _, _, terminated, truncated, _ = baseline_env.step(np.array([0])) # No pricing action
        done = terminated or truncated
    baseline_info = baseline_env.get_episode_info()
    baseline_env.close() # Close the env to ensure files are written
    baseline_detailed_data = baseline_env.get_detailed_run_data() # Now parse the files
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
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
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
    agent_env.close() # Close the env to ensure files are written
    agent_detailed_data = agent_env.get_detailed_run_data() # Now parse the files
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
        baseline_departures, agent_departures, baseline_all_travel_times, agent_all_travel_times
    )

    # Define weights for the final score
    w_peak = 0.4
    w_variance = 0.4
    w_travel_time = 0.2 # Penalty should have a smaller weight

    # The new "true" score for saving the best model
    full_eval_score = (
        (w_peak * improvements["peak_reduction_pct"])
        + (w_variance * improvements["variance_improvement_pct"])
        - (w_travel_time * improvements["travel_time_penalty_pct"]) # Subtract the penalty
    )

    # --- Generate and Log Plots ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    analysis_plot_file = f"generated_outputs/evaluation_plots/full_analysis_episode_{episode_num}_{timestamp}.png"
    travel_time_plot_file = f"generated_outputs/evaluation_plots/travel_time_episode_{episode_num}_{timestamp}.png"
    speed_plot_file = f"generated_outputs/evaluation_plots/speed_episode_{episode_num}_{timestamp}.png"
    dist_plot_file = f"generated_outputs/evaluation_plots/dist_episode_{episode_num}_{timestamp}.png"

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
    print(f"   📈 Variance improvement: {improvements['variance_improvement_pct']:.1f}%")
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
        (baseline_variance - agent_variance) / baseline_variance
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
    baseline_avg_travel_time = np.mean(baseline_travel_times) if len(baseline_travel_times) > 0 else 0
    agent_avg_travel_time = np.mean(agent_travel_times) if len(agent_travel_times) > 0 else 0

    travel_time_penalty = 0.0
    if baseline_avg_travel_time > 0:
        travel_time_penalty = (
            (agent_avg_travel_time - baseline_avg_travel_time) / baseline_avg_travel_time
        ) * 100  # As a percentage

    # --- NEW: 95th Percentile Travel Time ---
    baseline_p95_travel_time = np.percentile(baseline_travel_times, 95) if len(baseline_travel_times) > 0 else 0
    agent_p95_travel_time = np.percentile(agent_travel_times, 95) if len(agent_travel_times) > 0 else 0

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


def optimized_training_system(
    num_episodes: int = 100,
    quick_eval_frequency: int = 5,  # Quick eval every 5 episodes
    full_eval_frequency: int = 25,  # Full eval every 25 episodes
    training_duration_hours: float = 1.5,
    training_periods: List[str] = ["morning_peak", "afternoon_peak", "mid_afternoon"],
    quick_eval_type: str = "peak_hours",  # "peak_hours", "daily_sample", "short_day"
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
    temp_env = create_training_environment("morning_peak", training_duration_hours)

    # Create PPO agent
    print(f"🤖 Creating PPO agent...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Device: {device}")

    agent = PPO(
        gamma=0.99,
        lamb=0.95,
        eps_clip=0.2,
        K_epochs=1,  # Reduced from 2 to 1 for faster optimization
        observation_space=temp_env.observation_space,
        action_space=temp_env.action_space,
        num_cells=128,  # Reduced from 256 to 128 for faster computation
        layer_num=3,  # Reduced from 4 to 3 for simpler network
        actor_lr=3e-4,
        critic_lr=1e-3,
        memory_size=6000,  # Increased to match episode steps
        minibatch_size=256,  # Reduced from 512 to 256 for faster batches
        max_training_iter=200,
        cal_total_loss=True,
        c1=1.0,
        c2=0.01,
        early_stop=True,  # Enable early stopping to prevent unnecessary computation
        kl_threshold=0.05,  # Lower threshold for faster early stopping
        parameters_hardshare=True,
        max_grad_norm=0.5,
        device=device,
        use_wandb=False,
    )

    temp_env.close()

    # Track best models
    best_quick_score = float("-inf")
    best_full_score = float("-inf")
    best_quick_episode = 0
    best_full_episode = 0

    print(f"🧠 OPTIMIZED SMART TRAINING")
    print(f"============================================================")
    print(f"📊 Episodes: {num_episodes}")
    print(
        f"⚡ Quick evaluation every {quick_eval_frequency} episodes ({quick_eval_type})"
    )
    print(f"🌅 Full evaluation every {full_eval_frequency} episodes")
    print(f"⏱ Training duration: {training_duration_hours} hours per episode")
    print(f"🎯 Training periods: {', '.join(training_periods)}")

    # Training loop
    for episode in range(1, num_episodes + 1):
        episode_start_time = time.time()

        # Select training period
        period = random.choice(training_periods)

        # Create training environment
        env = create_training_environment(period, training_duration_hours)

        print(f"\n📈 Episode {episode}/{num_episodes}")

        # Run training episode
        start_time = time.time()
        total_reward, episode_info = run_training_episode_optimized(agent, env)
        episode_time = time.time() - start_time

        env.close()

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
        print(f"   🎖 Reward: {total_reward:.2f}")
        print(f"   🚗 Departures: {episode_info.get('total_departures', 'N/A'):,}")
        print(f"   ⏱ Time: {episode_time:.1f}s")

        # Log training metrics
        wandb.log(
            {
                "episode": episode,
                "training_reward": total_reward,
                "training_departures": episode_info.get("total_departures", 0),
                "training_time": episode_time,
                "period": period,
            }
        )

        # Quick evaluation
        if episode % quick_eval_frequency == 0:
            eval_results = run_quick_evaluation(
                agent, baseline_data, episode, quick_eval_type
            )

            # Track if this is the best quick evaluation
            current_score = eval_results["total_reward"] + eval_results.get(
                "estimated_improvement", 0
            )
            if current_score > best_quick_score:
                best_quick_score = current_score
                best_quick_episode = episode

                # Save best quick model
                quick_model_path = f"generated_outputs/models/best_quick_model_episode_{episode}_{timestamp}.pt"
                torch.save(agent.actor_critic.state_dict(), quick_model_path)
                print(f"   🏆 NEW BEST QUICK MODEL! Score: {current_score:.2f}")
                print(f"   💾 Saved: {quick_model_path}")

            # Log quick evaluation metrics
            wandb.log(
                {
                    "quick_eval_episode": episode,
                    "quick_eval_reward": eval_results["total_reward"],
                    "quick_eval_departures": eval_results["total_departures"],
                    "quick_eval_time": eval_results["evaluation_time"],
                    "quick_eval_score": current_score,
                    "best_quick_score": best_quick_score,
                }
            )

        # Full evaluation (less frequent)
        if episode % full_eval_frequency == 0:
            eval_results = run_full_evaluation(
                agent, baseline_data, baseline_departures, episode
            )

            # The new "true" score from the full evaluation
            current_full_score = eval_results["full_eval_score"]

            if current_full_score > best_full_score:
                best_full_score = current_full_score
                best_full_episode = episode

                # Save best full model
                full_model_path = f"generated_outputs/models/best_full_model_episode_{episode}_{timestamp}.pt"
                torch.save(agent.actor_critic.state_dict(), full_model_path)
                print(
                    f"   🏆 NEW BEST FULL MODEL! Score: {current_full_score:.2f}"
                )
                print(f"   💾 Saved: {full_model_path}")

            # Log full evaluation metrics
            wandb.log(
                {
                    "full_eval_episode": episode,
                    "full_eval_reward": eval_results["total_reward"],
                    "full_eval_departures": eval_results["total_departures"],
                    "full_eval_time": eval_results["evaluation_time"],
                    "variance_improvement": eval_results["variance_improvement_pct"],
                    "peak_reduction": eval_results["peak_reduction_pct"],
                    "travel_time_penalty": eval_results["travel_time_penalty_pct"],
                    "95th_percentile_travel_time": eval_results["agent_p95_travel_time"],
                    "full_eval_score": current_full_score,
                    "best_full_score": best_full_score,
                    "Comprehensive Analysis": wandb.Image(eval_results["analysis_plot_file"]),
                    "Travel Time Comparison": wandb.Image(eval_results["travel_time_plot_file"]),
                    "Speed Comparison": wandb.Image(eval_results["speed_plot_file"]),
                    "Travel Time Distribution": wandb.Image(eval_results["dist_plot_file"]),
                }
            )

        # Log episode summary
        episode_total_time = time.time() - episode_start_time
        wandb.log(
            {
                "episode_total_time": episode_total_time,
            }
        )

    print(f"\n🎉 Training completed!")
    print(
        f"🏅 Best quick model: Episode {best_quick_episode} (Score: {best_quick_score:.2f})"
    )
    print(
        f"🏅 Best full model: Episode {best_full_episode} (Improvement: {best_full_score:.2f}%)"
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
            "max_toll_change": config.get("max_toll_change", 2.0),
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
        temp_env = create_training_environment_with_config("morning_peak", training_duration_hours, env_config)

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
            memory_size=ppo_config["memory_size"],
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
            env = create_training_environment_with_config(period, training_duration_hours, env_config)

            # Run training episode
            total_reward, episode_info = run_training_episode_optimized(agent, env)
            env.close()

            # Handle crashes
            if "error" in episode_info:
                total_reward = -5000
                wandb.log({
                    "episode": episode,
                    "training_reward": total_reward,
                    "crash_penalty": True,
                    "period": period,
                })
                continue

            # Log training metrics
            wandb.log({
                "episode": episode,
                "training_reward": total_reward,
                "training_departures": episode_info.get("total_departures", 0),
                "period": period,
            })

            # Quick evaluation only (no full evaluation for sweep)
            if episode % quick_eval_frequency == 0:
                eval_results = run_quick_evaluation_with_config(
                    agent, baseline_data, episode, "peak_hours", env_config
                )

                # Calculate composite score for hyperparameter optimization
                current_score = eval_results["total_reward"] + eval_results.get("estimated_improvement", 0)

                if current_score > best_quick_score:
                    best_quick_score = current_score

                # Log evaluation metrics
                wandb.log({
                    "quick_eval_episode": episode,
                    "quick_eval_reward": eval_results["total_reward"],
                    "quick_eval_departures": eval_results["total_departures"],
                    "quick_eval_score": current_score,
                    "best_quick_score": best_quick_score,
                })

        # Final score for hyperparameter optimization
        wandb.log({"final_best_quick_score": best_quick_score})
        wandb.finish()

    # Initialize and run sweep
    sweep_id = wandb.sweep(
        sweep=sweep_configuration,
        project="optimized-rl-traffic-sweep"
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
        "morning_peak": (7 * 3600, 9 * 3600),
        "afternoon_peak": (17 * 3600, 19 * 3600),
        "mid_afternoon": (14 * 3600, 16 * 3600),
        "random_peak": None,
    }

    if time_period == "random_peak":
        time_period = random.choice(["morning_peak", "afternoon_peak", "mid_afternoon"])

    start_time, end_time = periods[time_period]
    sim_duration = int(duration_hours * 3600)

    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["106130759", "360361373", "48290550", "4414080#0", "4402297"],
        sim_max_steps=sim_duration,
        start_time_seconds=start_time,
        time_slot_duration=900,
        sumo_gui=False,
        sim_step_length=1,
    )

    # Apply custom environment configuration
    if hasattr(env, 'MINIMUM_TOLL_PRICE'):
        env.MINIMUM_TOLL_PRICE = env_config.get("minimum_toll_price", 2.0)
    if hasattr(env, 'max_toll_change'):
        env.max_toll_change = env_config.get("max_toll_change", 2.0)

    return env

def run_quick_evaluation_with_config(
    agent: PPO, baseline_data: Dict, episode_num: int, eval_type: str, env_config: Dict
) -> Dict:
    """Run quick evaluation with custom environment configuration."""

    eval_env = create_quick_evaluation_environment(episode_num, eval_type)

    # Apply custom environment configuration
    if hasattr(eval_env, 'MINIMUM_TOLL_PRICE'):
        eval_env.MINIMUM_TOLL_PRICE = env_config.get("minimum_toll_price", 2.0)
    if hasattr(eval_env, 'max_toll_change'):
        eval_env.max_toll_change = env_config.get("max_toll_change", 2.0)

    # Update reward calculation parameters if possible
    if hasattr(eval_env, '_calculate_reward'):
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
    total_reward = 0.0
    done = False
    step_count = 0

    agent.actor_critic.eval()

    while not done:
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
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
        print(f"Choice '{choice}' requires interaction, which is not available in this environment.")
        print("Defaulting to Lightning Test (1).")
        choice = "1"

    print("🧠 OPTIMIZED SMART TRAINING")

    if is_interactive and args.choice is None and not args.ci:
        print("Choose training configuration:")
        print("1. Lightning Test (20 episodes, quick eval every 3, full eval every 15)")
        print("2. Quick Training (50 episodes, quick eval every 5, full eval every 20)")
        print("3. Standard Training (100 episodes, quick eval every 5, full eval every 25)")
        print("4. Extended Training (200 episodes, quick eval every 10, full eval every 50)")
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
            quick_eval_type="peak_hours",
        )
    elif choice == "2":
        print("🚀 Quick Training Configuration")
        optimized_training_system(
            num_episodes=50,
            quick_eval_frequency=5,
            full_eval_frequency=20,
            training_duration_hours=1.5,
            quick_eval_type="peak_hours",
        )
    elif choice == "3":
        print("📊 Standard Training Configuration")
        optimized_training_system(
            num_episodes=100,
            quick_eval_frequency=5,
            full_eval_frequency=25,
            training_duration_hours=1.5,
            quick_eval_type="daily_sample",
        )
    elif choice == "4":
        print("🏃 Extended Training Configuration")
        optimized_training_system(
            num_episodes=200,
            quick_eval_frequency=10,
            full_eval_frequency=50,
            training_duration_hours=1.5,
            quick_eval_type="short_day",
        )
    elif choice == "5":
        print("🔧 Custom Configuration")
        num_episodes = int(input("Number of episodes: "))
        quick_freq = int(input("Quick eval frequency: "))
        full_freq = int(input("Full eval frequency: "))
        print("Quick eval types: peak_hours (6h), daily_sample (12h), short_day (12h)")
        eval_type = input("Quick eval type: ").strip() or "peak_hours"
        optimized_training_system(
            num_episodes=num_episodes,
            quick_eval_frequency=quick_freq,
            full_eval_frequency=full_freq,
            quick_eval_type=eval_type,
        )
    elif choice == "6":
        print("🔍 Hyperparameter Sweep Configuration")
        print("⚠️  Make sure you have wandb configured!")
        confirm = input("Proceed with sweep? (y/N): ").strip().lower()
        if confirm == 'y':
            run_hyperparameter_sweep()
        else:
            print("Sweep cancelled.")
    else:
        print(f"Invalid choice '{choice}', exiting.")


if __name__ == "__main__":
    main()
