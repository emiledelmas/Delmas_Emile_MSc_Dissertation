#!/usr/bin/env python3
"""
Comprehensive 24-Hour Analysis: Baseline vs Agent

This script generates comprehensive comparison graphs showing:
1. Baseline vs agent departure for each time slot (line plots)
2. Histogram/barplot with metrics (variance, etc.)
3. Comparison of mean/median travel time of baseline and agent
4. Comparison of trip duration distribution per hour
5. Revenue comparison (baseline at €2.50 per vehicle vs agent)
6. Agent and baseline price for each time slot
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import time
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import pandas as pd
from scipy import stats
import matplotlib.cm as cm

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


def run_full_agent_evaluation(model_path: str) -> Tuple[np.ndarray, Dict, np.ndarray, np.ndarray, float, Dict, np.ndarray, List]:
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


def calculate_baseline_pricing():
    """Calculate baseline pricing (fixed €2.50 per vehicle)."""
    baseline_price = 2.50  # €2.50 per vehicle
    # For baseline, we assume fixed pricing across all time slots and toll roads
    baseline_pricing = np.full((96, 5), baseline_price)  # 96 slots x 5 toll roads
    return baseline_pricing


def calculate_revenue(departures: np.ndarray, pricing: np.ndarray) -> Tuple[float, np.ndarray]:
    """Calculate revenue from departures and pricing.
    Each vehicle pays only one toll per trip: revenue per slot = departures * avg_price_per_slot."""
    # Average price per slot (across all roads)
    avg_price_per_slot = np.mean(pricing, axis=1)
    revenue_per_slot = departures * avg_price_per_slot
    total_revenue = np.sum(revenue_per_slot)
    return total_revenue, revenue_per_slot


def create_comprehensive_analysis_plot(
    baseline_data: Dict,
    baseline_departures: np.ndarray,
    agent_departures: np.ndarray,
    baseline_pricing: np.ndarray,
    agent_pricing: np.ndarray,
    agent_revenue_per_slot: np.ndarray,
    agent_total_revenue: float,
    agent_travel_data: Dict,
    output_file: str,
    agent_toll_profile: np.ndarray = None
):
    """Create comprehensive analysis plot with all requested metrics."""

    # Set up the plot style
    plt.style.use('ggplot')
    fig = plt.figure(figsize=(20, 16))

    # Create a complex grid layout
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1], width_ratios=[1, 1, 1])

    # Time axis (24 hours in 15-minute slots)
    time_hours = np.arange(96) * 0.25
    time_labels = [f"{int(h):02d}:{int((h % 1) * 60):02d}" for h in time_hours[::4]]  # Every hour

    # Color scheme
    baseline_color = '#d62728'  # Red
    agent_color = '#2ca02c'     # Green

    # 1. DEPARTURES COMPARISON (Top Left)
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(time_hours, baseline_departures, color=baseline_color, linewidth=2.5,
             label='Baseline', alpha=0.8)
    ax1.plot(time_hours, agent_departures, color=agent_color, linewidth=2.5,
             label='Agent (Optimized)', alpha=0.8)
    ax1.fill_between(time_hours, baseline_departures, alpha=0.3, color=baseline_color)
    ax1.fill_between(time_hours, agent_departures, alpha=0.3, color=agent_color)
    ax1.set_title('24-Hour Traffic Flow: Baseline vs Agent', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Time of Day')
    ax1.set_ylabel('Vehicles per 15-min slot')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(range(0, 25, 4))
    ax1.set_xticklabels([f"{h}:00" for h in range(0, 25, 4)])

    # Add improvement percentages
    total_baseline = np.sum(baseline_departures)
    total_agent = np.sum(agent_departures)
    improvement_pct = ((total_agent - total_baseline) / total_baseline) * 100
    ax1.text(0.02, 0.98, f'Total Vehicles: {total_agent:,.0f} vs {total_baseline:,.0f}\n'
                         f'Improvement: {improvement_pct:+.1f}%',
             transform=ax1.transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # 2. PERFORMANCE METRICS (Top Right)
    ax2 = fig.add_subplot(gs[0, 2])

    # Calculate metrics
    baseline_variance = np.var(baseline_departures)
    agent_variance = np.var(agent_departures)
    variance_improvement = ((baseline_variance - agent_variance) / baseline_variance) * 100

    baseline_peak = np.max(baseline_departures)
    agent_peak = np.max(agent_departures)
    peak_reduction = ((baseline_peak - agent_peak) / baseline_peak) * 100

    baseline_std = np.std(baseline_departures)
    agent_std = np.std(agent_departures)
    std_improvement = ((baseline_std - agent_std) / baseline_std) * 100

    # Coefficient of variation
    baseline_cv = baseline_std / np.mean(baseline_departures) if np.mean(baseline_departures) > 0 else 0
    agent_cv = agent_std / np.mean(agent_departures) if np.mean(agent_departures) > 0 else 0
    cv_improvement = ((baseline_cv - agent_cv) / baseline_cv) * 100 if baseline_cv > 0 else 0

    metrics = ['Variance\nReduction', 'Peak\nReduction', 'Std Dev\nReduction', 'CV\nImprovement']
    values = [variance_improvement, peak_reduction, std_improvement, cv_improvement]
    colors = [agent_color if v > 0 else baseline_color for v in values]

    bars = ax2.bar(metrics, values, color=colors, alpha=0.7, edgecolor='black', linewidth=1)
    ax2.set_title('Traffic Smoothing Metrics (%)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Improvement (%)')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)

    # Add value labels on bars
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + (1 if height > 0 else -3),
                f'{value:.1f}%', ha='center', va='bottom' if height > 0 else 'top', fontweight='bold')

    # 3. REVENUE COMPARISON (Second Row Left)
    ax3 = fig.add_subplot(gs[1, :2])

    baseline_total_revenue, baseline_revenue_per_slot = calculate_revenue(baseline_departures, baseline_pricing)

    ax3.plot(time_hours, baseline_revenue_per_slot, color=baseline_color, linewidth=2.5,
             label='Baseline Revenue', alpha=0.8)
    ax3.plot(time_hours, agent_revenue_per_slot, color=agent_color, linewidth=2.5,
             label='Agent Revenue', alpha=0.8)
    ax3.fill_between(time_hours, baseline_revenue_per_slot, alpha=0.3, color=baseline_color)
    ax3.fill_between(time_hours, agent_revenue_per_slot, alpha=0.3, color=agent_color)

    ax3.set_title('Revenue Comparison (€ per 15-min slot)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Time of Day')
    ax3.set_ylabel('Revenue (€)')
    ax3.legend(fontsize=11)
    ax3.grid(True, alpha=0.3)
    ax3.set_xticks(range(0, 25, 4))
    ax3.set_xticklabels([f"{h}:00" for h in range(0, 25, 4)])

    # Add total revenue comparison
    revenue_improvement = ((agent_total_revenue - baseline_total_revenue) / baseline_total_revenue) * 100
    ax3.text(0.02, 0.98, f'Total Revenue: €{agent_total_revenue:,.0f} vs €{baseline_total_revenue:,.0f}\n'
                         f'Improvement: {revenue_improvement:+.1f}%',
             transform=ax3.transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

    # 4. PRICING STRATEGY (Second Row Right)
    ax4 = fig.add_subplot(gs[1, 2])

    # Average pricing across all toll roads
    baseline_avg_price = np.mean(baseline_pricing, axis=1)

    # --- FIX: Calculate average agent toll correctly using the actual toll profile ---
    # The previous calculation was incorrectly using agent_pricing, which stores actions (toll changes), not absolute tolls.
    # The correct way is to use agent_toll_profile, which has the final price for each slot,
    # and weight the average by the number of vehicles departing in each slot.
    agent_mask = agent_departures > 0
    if agent_toll_profile is not None and np.any(agent_mask):
        total_vehicles_with_toll = np.sum(agent_departures[agent_mask])
        if total_vehicles_with_toll > 0:
             # Weighted average of toll price, where weights are the number of departures per slot
            avg_agent_toll = np.sum(agent_toll_profile[agent_mask] * agent_departures[agent_mask]) / total_vehicles_with_toll
        else:
            avg_agent_toll = 0.0
    else:
        avg_agent_toll = 0.0

    # For baseline, the price is fixed, so a simple mean is correct.
    baseline_mask = baseline_departures > 0
    avg_baseline_toll = np.mean(baseline_avg_price[baseline_mask]) if np.any(baseline_mask) else 0.0

    ax4.plot(time_hours, baseline_avg_price, color=baseline_color, linewidth=2.5,
             label='Baseline (€2.50)', alpha=0.8)

    # The green line shows the raw average action (toll CHANGE), which is useful for debugging but not the actual price.
    # We keep it for context.
    agent_avg_price_action = np.mean(agent_pricing, axis=1)
    ax4.plot(time_hours, agent_avg_price_action, color=agent_color, linewidth=2.5,
             label='Agent (Avg. Action)', alpha=0.8)
    ax4.fill_between(time_hours, baseline_avg_price, alpha=0.3, color=baseline_color)
    ax4.fill_between(time_hours, agent_avg_price_action, alpha=0.3, color=agent_color)

    # --- PATCH: Plot the actual toll profile applied ---
    if agent_toll_profile is not None:
        ax4.plot(time_hours, agent_toll_profile, color='blue', linewidth=3, linestyle='-',
                 label='Agent Actual Toll Profile', alpha=0.95)
        ax4.fill_between(time_hours, agent_toll_profile, alpha=0.15, color='blue')

    ax4.set_title('Toll Pricing Strategy (Actual vs Avg)', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Time of Day')
    ax4.set_ylabel('Toll Price (€)')
    ax4.legend(fontsize=11)
    ax4.grid(True, alpha=0.3)
    ax4.set_xticks(range(0, 25, 4))
    ax4.set_xticklabels([f"{h}:00" for h in range(0, 25, 4)])

    # 5. CONGESTION REDUCTION (Second Row Center-Right)
    ax5 = fig.add_subplot(gs[2, 0])

    # Calculate congestion metrics
    baseline_peak_hours = baseline_departures[28:36] + baseline_departures[68:76]  # 7-9 AM, 17-19 PM
    agent_peak_hours = agent_departures[28:36] + agent_departures[68:76]

    baseline_off_peak = np.concatenate([baseline_departures[:28], baseline_departures[36:68], baseline_departures[76:]])
    agent_off_peak = np.concatenate([agent_departures[:28], agent_departures[36:68], agent_departures[76:]])

    baseline_peak_avg = np.mean(baseline_peak_hours)
    agent_peak_avg = np.mean(agent_peak_hours)
    baseline_off_peak_avg = np.mean(baseline_off_peak)
    agent_off_peak_avg = np.mean(agent_off_peak)

    periods = ['Peak Hours', 'Off-Peak Hours']
    baseline_congestion = [baseline_peak_avg, baseline_off_peak_avg]
    agent_congestion = [agent_peak_avg, agent_off_peak_avg]

    x = np.arange(len(periods))
    width = 0.35
    bars1 = ax5.bar(x - width/2, baseline_congestion, width, label='Baseline', color=baseline_color, alpha=0.7)
    bars2 = ax5.bar(x + width/2, agent_congestion, width, label='Agent', color=agent_color, alpha=0.7)

    ax5.set_title('Congestion Distribution', fontsize=14, fontweight='bold')
    ax5.set_ylabel('Avg Vehicles per slot')
    ax5.set_xticks(x)
    ax5.set_xticklabels(periods)
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height + 2,
                    f'{height:.0f}', ha='center', va='bottom', fontweight='bold')

    # 6. SUMMARY STATISTICS (Bottom Row)
    ax6 = fig.add_subplot(gs[2, 1:])
    ax6.axis('off')

    # Create summary statistics table
    summary_data = [
        ['Metric', 'Baseline', 'Agent', 'Improvement'],
        ['Total Vehicles', f'{total_baseline:,.0f}', f'{total_agent:,.0f}', f'{improvement_pct:+.1f}%'],
        ['Peak Flow (vehicles/slot)', f'{baseline_peak:.0f}', f'{agent_peak:.0f}', f'{peak_reduction:+.1f}%'],
        ['Traffic Variance', f'{baseline_variance:,.0f}', f'{agent_variance:,.0f}', f'{variance_improvement:+.1f}%'],
        ['Total Revenue (€)', f'{baseline_total_revenue:,.0f}', f'{agent_total_revenue:,.0f}', f'{revenue_improvement:+.1f}%'],
        ['Avg Toll Price (€)', f'{avg_baseline_toll:.2f}', f'{avg_agent_toll:.2f}', f'{((avg_agent_toll-avg_baseline_toll)/avg_baseline_toll)*100:+.1f}%' if avg_baseline_toll > 0 else 'N/A'],
    ]

    # Create table
    table = ax6.table(cellText=summary_data[1:], colLabels=summary_data[0],
                     cellLoc='center', loc='center', bbox=[0.1, 0.1, 0.8, 0.8])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)

    # Style the table
    for i in range(len(summary_data[0])):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')

    for i in range(1, len(summary_data)):
        for j in range(len(summary_data[0])):
            if j == 3:  # Improvement column
                improvement_val = summary_data[i][j]
                if '+' in improvement_val:
                    table[(i, j)].set_facecolor('#E8F5E8')
                elif '-' in improvement_val:
                    table[(i, j)].set_facecolor('#FFE8E8')

    ax6.set_title('Performance Summary: 24-Hour Analysis', fontsize=16, fontweight='bold', pad=20)

    # Overall title
    fig.suptitle('Comprehensive 24-Hour Traffic Management Analysis: Baseline vs AI Agent',
                 fontsize=18, fontweight='bold', y=0.98)

    plt.tight_layout()
    plt.subplots_adjust(top=0.94)
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"   ✅ Comprehensive analysis plot saved: {output_file}")


def create_travel_time_comparison_plot(
    baseline_travel_times: np.ndarray,
    agent_travel_times: np.ndarray,
    output_file: str
):
    """Create a plot comparing baseline and agent average travel times."""
    plt.style.use('ggplot')
    fig, ax = plt.subplots(figsize=(15, 7))

    time_hours = np.arange(96) * 0.25
    baseline_color = '#d62728'  # Red
    agent_color = '#2ca02c'     # Green

    ax.plot(time_hours, baseline_travel_times, color=baseline_color, linewidth=2.5,
            label='Baseline', alpha=0.8)
    ax.plot(time_hours, agent_travel_times, color=agent_color, linewidth=2.5,
            label='Agent (Optimized)', alpha=0.8)

    ax.fill_between(time_hours, baseline_travel_times, alpha=0.3, color=baseline_color)
    ax.fill_between(time_hours, agent_travel_times, alpha=0.3, color=agent_color)

    ax.set_title('Average Travel Time: Baseline vs Agent', fontsize=16, fontweight='bold')
    ax.set_xlabel('Time of Day')
    ax.set_ylabel('Average Travel Time (seconds)')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(range(0, 25, 4))
    ax.set_xticklabels([f"{h}:00" for h in range(0, 25, 4)])

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"   ✅ Travel time comparison plot saved: {output_file}")


def create_persona_shift_analysis_plots(persona_decision_log: List[Dict], output_file: str):
    """Create a figure with two plots for persona shift analysis."""
    if not persona_decision_log:
        print("   ⚠️ No persona decision data to plot.")
        return

    persona_df = pd.DataFrame(persona_decision_log)
    shifted_df = persona_df[persona_df['shifted']].copy()

    if shifted_df.empty:
        print("   ⚠️ No vehicles shifted, so no persona shift plot will be generated.")
        return

    # Use a categorical type for persona to ensure consistent ordering and color
    persona_types = sorted(shifted_df['persona'].unique())
    shifted_df['persona'] = pd.Categorical(shifted_df['persona'], categories=persona_types, ordered=True)

    # --- Create the figure and subplots ---
    plt.style.use('ggplot')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 14), gridspec_kw={'height_ratios': [2, 1]})
    fig.suptitle('Persona-Based Vehicle Shift Analysis', fontsize=20, fontweight='bold')

    # --- PLOT 1: Shifts by Persona Over 24 Hours ---

    # Group by time slot and persona to get shift counts
    shifts_by_slot_persona = shifted_df.groupby(['slot_idx', 'persona'], observed=True).size().unstack(fill_value=0)

    # Ensure all 96 slots are present, even if no shifts occurred
    all_slots = pd.DataFrame(index=range(96))
    if not shifts_by_slot_persona.empty:
        shifts_by_slot_persona = all_slots.join(shifts_by_slot_persona).fillna(0)
    else:
        # Create empty dataframe with all personas as columns if no shifts occurred
        shifts_by_slot_persona = pd.DataFrame(0, index=range(96), columns=persona_types)

    # Use a color palette
    colors = plt.colormaps.get_cmap('viridis').resampled(len(persona_types))
    shifts_by_slot_persona.plot(kind='bar', stacked=True, ax=ax1, width=0.8, colormap=colors)

    ax1.set_title('Vehicle Shifts by Persona Over 24 Hours', fontsize=16, fontweight='bold')
    ax1.set_xlabel('')  # Remove xlabel to avoid overlap
    ax1.set_ylabel('Number of Shifted Vehicles', fontsize=12)
    ax1.legend(title='Persona', bbox_to_anchor=(1.01, 1), loc='upper left')

    time_hours = np.arange(96) * 0.25
    ax1.set_xticks(range(0, 96, 4))
    ax1.set_xticklabels([f"{int(h):02d}:00" for h in time_hours[::4]], rotation=45, ha='right')
    ax1.tick_params(axis='x', labelsize=10)
    ax1.tick_params(axis='y', labelsize=10)
    ax1.grid(axis='y', linestyle='--', alpha=0.7)

    # --- PLOT 2: Toll Increase Sensitivity by Persona ---

    sns.boxplot(x='persona', y='toll_increase', data=shifted_df, ax=ax2, hue='persona', palette='viridis', legend=False)
    sns.stripplot(x='persona', y='toll_increase', data=shifted_df, ax=ax2, color=".25", size=3, alpha=0.5)

    ax2.set_title('Toll Increase Sensitivity Causing Shifts', fontsize=16, fontweight='bold')
    ax2.set_xlabel('Persona Type', fontsize=12)
    ax2.set_ylabel('Toll Increase (€)', fontsize=12)
    ax2.tick_params(axis='x', rotation=0)

    # Add mean line to boxplot
    means = shifted_df.groupby('persona', observed=True)['toll_increase'].mean()
    for i, persona in enumerate(persona_types):
        if persona in means:
            ax2.text(i, means[persona], f'{means[persona]:.2f}', ha='center', va='bottom',
                     fontweight='bold', color='white', bbox=dict(facecolor='red', alpha=0.7, boxstyle='round,pad=0.2'))

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])  # Adjust layout for suptitle
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"   ✅ Persona shift analysis plot saved: {output_file}")


def main():
    """Main function to run comprehensive 24-hour analysis."""
    print("🔍 COMPREHENSIVE 24-HOUR ANALYSIS: BASELINE vs AGENT")
    print("=" * 60)

    # Create output directory
    os.makedirs("generated_outputs", exist_ok=True)

    # Load baseline data
    baseline_data, baseline_departures = load_baseline_data()
    _, baseline_travel_times = run_baseline_evaluation()

    # Find and load the best trained model
    try:
        model_path = find_best_model()
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        return

    # Run full agent evaluation
    print("\n🤖 Running full 24-hour agent evaluation...")
    agent_departures, agent_info, agent_pricing, agent_revenue_per_slot, avg_agent_toll, agent_travel_data, agent_toll_profile, persona_decision_log, agent_travel_times = run_full_agent_evaluation(model_path)

    print(f"\n📊 Agent Evaluation Results:")
    print(f"   🚗 Total departures: {np.sum(agent_departures):,.0f}")
    print(f"   🎯 Total reward: {agent_info.get('total_reward', 'N/A')}")

    # Calculate baseline pricing (fixed €2.50)
    baseline_pricing = calculate_baseline_pricing()

    # After running agent evaluation and before creating the comprehensive plot
    # Compare actual per-slot departures: baseline vs agent
    plt.figure(figsize=(12,6))
    plt.plot(baseline_departures, label='Baseline', color='red', linewidth=2)
    plt.plot(agent_departures, label='Agent', color='green', linewidth=2)
    plt.title('Actual Per-Slot Departures: Baseline vs Agent')
    plt.xlabel('15-min Slot Index')
    plt.ylabel('Departures')
    plt.legend()
    plt.tight_layout()
    plt.savefig('generated_outputs/per_slot_departures_comparison.png')
    plt.close()
    print('   ✅ Per-slot departures comparison plot saved: generated_outputs/per_slot_departures_comparison.png')
    # Print warning if not identical
    if not (baseline_departures == agent_departures).all():
        diff = agent_departures - baseline_departures
        print('   ⚠️ Per-slot departures differ between baseline and agent!')
        print('   Max difference in a slot:', diff.max(), 'Min difference:', diff.min())
    else:
        print('   ✅ Per-slot departures are identical.')

    # Generate comprehensive analysis
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"generated_outputs/comprehensive_24h_analysis_{timestamp}.png"

    print(f"\n📈 Creating comprehensive analysis plot...")
    # For plotting, still use per-slot revenue from calculate_revenue
    baseline_total_revenue, baseline_revenue_per_slot = calculate_revenue(baseline_departures, baseline_pricing)
    create_comprehensive_analysis_plot(
        baseline_data,
        baseline_departures,
        agent_departures,
        baseline_pricing,
        agent_pricing,
        agent_revenue_per_slot,
        agent_info['total_revenue'],
        agent_travel_data,
        output_file,
        agent_toll_profile=agent_toll_profile
    )

    # Generate travel time comparison plot
    travel_time_output_file = f"generated_outputs/travel_time_comparison_{timestamp}.png"
    create_travel_time_comparison_plot(
        baseline_travel_times,
        np.array(agent_travel_times),
        travel_time_output_file
    )

    print(f"\n🎉 Analysis complete!")
    print(f"📊 Comprehensive plot saved: {output_file}")

    # Print key findings
    total_baseline = np.sum(baseline_departures)
    total_agent = np.sum(agent_departures)
    improvement_pct = ((total_agent - total_baseline) / total_baseline) * 100

    baseline_variance = np.var(baseline_departures)
    agent_variance = np.var(agent_departures)
    variance_improvement = ((baseline_variance - agent_variance) / baseline_variance) * 100

    # Use environment's own revenue calculation for agent
    agent_total_revenue = agent_info.get('total_revenue', None)
    if agent_total_revenue is None:
        agent_total_revenue, _ = calculate_revenue(agent_departures, agent_pricing)
    baseline_total_revenue, _ = calculate_revenue(baseline_departures, baseline_pricing)
    revenue_improvement = ((agent_total_revenue - baseline_total_revenue) / baseline_total_revenue) * 100

    print(f"\n🏆 KEY FINDINGS:")
    print(f"   📈 Traffic throughput improvement: {improvement_pct:+.1f}%")
    print(f"   📊 Traffic variance reduction: {variance_improvement:+.1f}%")
    print(f"   💰 Revenue improvement: {revenue_improvement:+.1f}%")
    print(f"   🚗 Total vehicles (Baseline): {total_baseline:,.0f}")
    print(f"   🚗 Total vehicles (Agent): {total_agent:,.0f}")
    print(f"   💰 Total revenue (Baseline): €{baseline_total_revenue:,.0f}")
    print(f"   💰 Total revenue (Agent): €{agent_total_revenue:,.0f}")

    # Persona statistics and visualization
    if persona_decision_log:
        persona_df = pd.DataFrame(persona_decision_log)

        # Create the new persona analysis plot
        persona_plot_output_file = f"generated_outputs/persona_shift_analysis_{timestamp}.png"
        create_persona_shift_analysis_plots(persona_decision_log, persona_plot_output_file)

        # Print summary table only if there are any shifts
        if not persona_df.empty and persona_df['shifted'].any():
            # Correctly calculate summary statistics for eligible vehicles
            summary = persona_df.groupby('persona').agg(
                eligible_decisions = ('vehicle_id', 'count'),
                total_shifted = ('shifted', 'sum')
            )

            # Calculate stats only on shifted vehicles to avoid issues with empty slices
            shifted_stats = persona_df[persona_df['shifted']].groupby('persona').agg(
                avg_toll_at_shift = ('toll_after', 'mean'),
                avg_toll_increase = ('toll_increase', 'mean')
            ).reset_index()

            summary = summary.reset_index().merge(shifted_stats, on='persona', how='left').fillna(0)
            summary['percent_shifted'] = 100 * summary['total_shifted'] / summary['eligible_decisions']

            print('\nPersona Shift Summary:')
            print(summary.to_string())
        else:
            print('   ⚠️ No persona shifts occurred in this run. No summary to display.')


if __name__ == "__main__":
    main()