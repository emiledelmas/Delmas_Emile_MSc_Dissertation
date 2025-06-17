#!/usr/bin/env python3
"""
Evaluate dynamic pricing policies against the preserved 24-hour baseline.
This script loads the baseline and runs dynamic pricing simulations for comparison.
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import torch
import subprocess
from datetime import datetime
from pathlib import Path

# Import our components
from sumo_env import SumoEnv
from ppo_components import PPO

def load_baseline_data(baseline_file="baseline_24h_merged.json"):
    """Load the preserved 24-hour baseline data."""

    if not os.path.exists(baseline_file):
        raise FileNotFoundError(f"Baseline file not found: {baseline_file}")

    print(f"📊 Loading preserved baseline: {baseline_file}")

    with open(baseline_file, 'r') as f:
        baseline_data = json.load(f)

    baseline_departures = np.array(baseline_data['departures_per_slot'])

    print(f"   ✅ Loaded baseline: {baseline_data['total_departures']:,} vehicles")
    print(f"   📈 Peak: {baseline_data['peak_hour']} ({np.max(baseline_departures):.0f} vehicles)")
    print(f"   📊 Variance: {baseline_data['demand_variance']:.1f}")

    return baseline_data, baseline_departures

def load_model(model_path):
    """Load a trained PPO model."""

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    print(f"🧠 Loading model: {model_path}")

    # Load state dict
    state_dict = torch.load(model_path, map_location='cpu')

    # Create a dummy environment to get the right dimensions
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sumo_cfg = os.path.join(script_dir, "ITS", "workspace", "M50_simulation.sumo.cfg")

    if not os.path.exists(sumo_cfg):
        project_root_path = os.path.join(os.getcwd(), "04_workspace", "ITS", "workspace", "M50_simulation.sumo.cfg")
        if os.path.exists(project_root_path):
            sumo_cfg = project_root_path
        else:
            raise FileNotFoundError(f"SUMO config not found")

    # Create temporary environment to get dimensions
    temp_env = SumoEnv(
        sumo_cfg_file=sumo_cfg,
        sumo_gui=False,
        sim_max_steps=86400,
        time_slot_duration=900,  # 15 minutes
        driver_flexibility_prob=0.3,
        max_toll_value=15.0,
        alpha=1.0, beta=0.1, gamma=0.05
    )

    # Create PPO agent
    agent = PPO(
        gamma=0.99,
        lamb=0.95,
        eps_clip=0.2,
        K_epochs=8,
        observation_space=temp_env.observation_space,
        action_space=temp_env.action_space,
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

    # Load the weights
    agent.actor_critic.load_state_dict(state_dict)
    agent.actor_critic.eval()

    temp_env.close()

    print(f"   ✅ Model loaded successfully")
    return agent.actor_critic

def run_dynamic_pricing_simulation(policy_model, env, num_episodes=5, episode_length=96):
    """Run simulation with dynamic pricing using trained policy."""

    print(f"🚀 Running dynamic pricing simulation...")
    print(f"   Episodes: {num_episodes}")
    print(f"   Episode length: {episode_length} time slots (24 hours)")

    all_departures = []
    all_tolls = []
    all_rewards = []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy_model.to(device)
    policy_model.eval()

    for episode in range(num_episodes):
        print(f"   📊 Episode {episode + 1}/{num_episodes}")

        # Reset environment
        state, info = env.reset()
        episode_rewards = []

        done = False

        while not done:
            # Get action from policy
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)

            with torch.no_grad():
                action_tensor, _, _ = policy_model.act(state_tensor)
                action = action_tensor.cpu().numpy().flatten()

            # Apply action in environment
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            episode_rewards.append(reward)
            state = next_state

        # After episode completion, extract departures data
        episode_departures = np.zeros(episode_length)
        if hasattr(env, 'departed_vehicles_log') and env.departed_vehicles_log:
            for time_sec, departures, slot_idx in env.departed_vehicles_log:
                if 0 <= slot_idx < episode_length:
                    episode_departures[slot_idx] += departures

        # Extract toll profile
        episode_tolls = np.zeros(episode_length)
        if hasattr(env, 'current_toll_profile') and len(env.current_toll_profile) > 0:
            profile_length = min(len(env.current_toll_profile), episode_length)
            episode_tolls[:profile_length] = env.current_toll_profile[:profile_length]

        all_departures.append(episode_departures)
        all_tolls.append(episode_tolls)
        all_rewards.extend(episode_rewards)

        avg_reward = np.mean(episode_rewards)
        total_departures = np.sum(episode_departures)
        avg_toll = np.mean(episode_tolls[episode_tolls > 0]) if np.any(episode_tolls > 0) else 0

        print(f"      Avg reward: {avg_reward:.2f}")
        print(f"      Total departures: {total_departures:.0f}")
        print(f"      Avg toll: €{avg_toll:.2f}")

    # Average across episodes
    avg_departures = np.mean(all_departures, axis=0)
    avg_tolls = np.mean(all_tolls, axis=0)

    print(f"   ✅ Dynamic pricing simulation complete")
    print(f"   📊 Average departures per slot: {np.mean(avg_departures):.1f}")
    print(f"   💰 Average toll: €{np.mean(avg_tolls[avg_tolls > 0]):.2f}")

    return {
        'departures_per_slot': avg_departures.tolist(),
        'tolls_per_slot': avg_tolls.tolist(),
        'rewards': all_rewards,
        'total_departures': int(np.sum(avg_departures)),
        'num_episodes': num_episodes
    }

def calculate_improvements(baseline_departures, dynamic_departures):
    """Calculate traffic improvement metrics."""

    print(f"📈 Calculating improvement metrics...")

    # Variance reduction (smoother traffic)
    baseline_variance = np.var(baseline_departures)
    dynamic_variance = np.var(dynamic_departures)
    variance_improvement = ((baseline_variance - dynamic_variance) / baseline_variance) * 100

    # Peak reduction
    baseline_peak = np.max(baseline_departures)
    dynamic_peak = np.max(dynamic_departures)
    peak_reduction = ((baseline_peak - dynamic_peak) / baseline_peak) * 100

    # Load distribution (standard deviation reduction)
    baseline_std = np.std(baseline_departures)
    dynamic_std = np.std(dynamic_departures)
    std_improvement = ((baseline_std - dynamic_std) / baseline_std) * 100

    # Traffic spread (coefficient of variation)
    baseline_cv = baseline_std / np.mean(baseline_departures)
    dynamic_cv = dynamic_std / np.mean(dynamic_departures)
    cv_improvement = ((baseline_cv - dynamic_cv) / baseline_cv) * 100

    metrics = {
        'variance_improvement_pct': variance_improvement,
        'peak_reduction_pct': peak_reduction,
        'std_improvement_pct': std_improvement,
        'cv_improvement_pct': cv_improvement,
        'baseline_variance': baseline_variance,
        'dynamic_variance': dynamic_variance,
        'baseline_peak': baseline_peak,
        'dynamic_peak': dynamic_peak
    }

    print(f"   📊 Variance improvement: {variance_improvement:.1f}%")
    print(f"   📉 Peak reduction: {peak_reduction:.1f}%")
    print(f"   📈 Std deviation improvement: {std_improvement:.1f}%")
    print(f"   🎯 Coefficient of variation improvement: {cv_improvement:.1f}%")

    return metrics

def create_comparison_plots(baseline_data, dynamic_data, improvements, output_file="dynamic_vs_baseline_comparison.png"):
    """Create comprehensive comparison plots."""

    print(f"🖼️ Creating comparison plots...")

    baseline_departures = np.array(baseline_data['departures_per_slot'])
    dynamic_departures = np.array(dynamic_data['departures_per_slot'])
    tolls = np.array(dynamic_data['tolls_per_slot'])

    # Time axis
    slot_duration = baseline_data['slot_duration_minutes']
    time_hours = np.arange(len(baseline_departures)) * (slot_duration / 60)

    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    fig.suptitle('Dynamic Pricing vs Baseline Traffic Analysis', fontsize=16, fontweight='bold')

    # Plot 1: Departure comparison
    ax1 = axes[0, 0]
    ax1.plot(time_hours, baseline_departures, linewidth=2, label='Baseline (No Tolls)', color='red', alpha=0.8)
    ax1.plot(time_hours, dynamic_departures, linewidth=2, label='Dynamic Pricing', color='blue', alpha=0.8)
    ax1.fill_between(time_hours, baseline_departures, alpha=0.3, color='red')
    ax1.fill_between(time_hours, dynamic_departures, alpha=0.3, color='blue')
    ax1.set_title('Vehicle Departures Comparison')
    ax1.set_xlabel('Time of Day (Hours)')
    ax1.set_ylabel(f'Vehicles per {slot_duration}-min Slot')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Format x-axis
    hour_ticks = np.arange(0, 25, 3)
    hour_labels = [f"{h:02d}:00" for h in hour_ticks]
    ax1.set_xticks(hour_ticks)
    ax1.set_xticklabels(hour_labels)

    # Plot 2: Toll pricing strategy
    ax2 = axes[0, 1]
    toll_line = ax2.plot(time_hours, tolls, linewidth=3, color='green', label='Toll Price')
    ax2.fill_between(time_hours, tolls, alpha=0.4, color='green')
    ax2.set_title('Dynamic Toll Pricing Strategy')
    ax2.set_xlabel('Time of Day (Hours)')
    ax2.set_ylabel('Toll Price (€)')
    ax2.set_xticks(hour_ticks)
    ax2.set_xticklabels(hour_labels)
    ax2.grid(True, alpha=0.3)

    # Add departure overlay
    ax2_twin = ax2.twinx()
    ax2_twin.plot(time_hours, dynamic_departures, linewidth=1, color='blue', alpha=0.6, linestyle='--', label='Departures')
    ax2_twin.set_ylabel('Vehicles per Slot', color='blue')
    ax2_twin.tick_params(axis='y', labelcolor='blue')

    # Combine legends
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

    # Plot 3: Improvement metrics
    ax3 = axes[1, 0]
    metrics_names = ['Variance\nImprovement', 'Peak\nReduction', 'Std Dev\nImprovement', 'CV\nImprovement']
    metrics_values = [
        improvements['variance_improvement_pct'],
        improvements['peak_reduction_pct'],
        improvements['std_improvement_pct'],
        improvements['cv_improvement_pct']
    ]

    colors = ['green' if v > 0 else 'red' for v in metrics_values]
    bars = ax3.bar(metrics_names, metrics_values, color=colors, alpha=0.7)
    ax3.set_title('Traffic Improvement Metrics')
    ax3.set_ylabel('Improvement (%)')
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)

    # Add value labels on bars
    for bar, value in zip(bars, metrics_values):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + (1 if height >= 0 else -3),
                f'{value:.1f}%', ha='center', va='bottom' if height >= 0 else 'top', fontweight='bold')

    # Plot 4: Statistical summary
    ax4 = axes[1, 1]
    ax4.axis('off')

    summary_text = f"""
    TRAFFIC ANALYSIS SUMMARY

    📊 BASELINE (No Tolls)
    • Total vehicles: {baseline_data['total_departures']:,}
    • Peak traffic: {int(np.max(baseline_departures))} vehicles at {baseline_data['peak_hour']}
    • Variance: {improvements['baseline_variance']:.0f}
    • Standard deviation: {np.std(baseline_departures):.1f}

    🎯 DYNAMIC PRICING
    • Total vehicles: {dynamic_data['total_departures']:,}
    • Peak traffic: {int(improvements['dynamic_peak'])} vehicles
    • Variance: {improvements['dynamic_variance']:.0f}
    • Average toll: €{np.mean(tolls[tolls > 0]):.2f}

    📈 IMPROVEMENTS
    • Variance reduction: {improvements['variance_improvement_pct']:.1f}%
    • Peak reduction: {improvements['peak_reduction_pct']:.1f}%
    • Traffic smoothing: {improvements['std_improvement_pct']:.1f}%
    """

    ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=1', facecolor='lightgray', alpha=0.8))

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"   ✅ Comparison plot saved: {output_file}")

    return output_file

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate dynamic pricing against preserved baseline")
    parser.add_argument("--model", default="best_production_model.pt", help="Trained policy model")
    parser.add_argument("--baseline", default="baseline_24h_merged.json", help="Preserved baseline data")
    parser.add_argument("--episodes", type=int, default=3, help="Number of evaluation episodes")
    parser.add_argument("--output", default="dynamic_pricing_evaluation", help="Output file prefix")

    args = parser.parse_args()

    print("🎯 DYNAMIC PRICING EVALUATION")
    print("=" * 50)

    # Step 1: Load preserved baseline
    baseline_data, baseline_departures = load_baseline_data(args.baseline)

    # Step 2: Load trained model
    if not os.path.exists(args.model):
        print(f"❌ Model file not found: {args.model}")
        return 1

    print(f"🧠 Loading trained model: {args.model}")
    policy_model = load_model(args.model)

    # Step 3: Initialize environment
    print(f"🏗️ Initializing SUMO environment...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sumo_cfg = os.path.join(script_dir, "ITS", "workspace", "M50_simulation.sumo.cfg")

    if not os.path.exists(sumo_cfg):
        project_root_path = os.path.join(os.getcwd(), "04_workspace", "ITS", "workspace", "M50_simulation.sumo.cfg")
        if os.path.exists(project_root_path):
            sumo_cfg = project_root_path
        else:
            raise FileNotFoundError(f"SUMO config not found")

    env = SumoEnv(
        sumo_cfg_file=sumo_cfg,
        sumo_gui=False,
        sim_max_steps=86400,  # 24 hours in seconds
        time_slot_duration=900,  # 15 minutes in seconds
        driver_flexibility_prob=0.3,
        max_toll_value=15.0,
        alpha=1.0, beta=0.1, gamma=0.05
    )

    # Step 4: Run dynamic pricing simulation
    dynamic_data = run_dynamic_pricing_simulation(policy_model, env, args.episodes)

    # Step 5: Calculate improvements
    dynamic_departures = np.array(dynamic_data['departures_per_slot'])
    improvements = calculate_improvements(baseline_departures, dynamic_departures)

    # Step 6: Create comparison plots
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plot_file = f"{args.output}_{timestamp}.png"
    create_comparison_plots(baseline_data, dynamic_data, improvements, plot_file)

    # Step 7: Save results
    results = {
        'baseline_data': baseline_data,
        'dynamic_data': dynamic_data,
        'improvements': improvements,
        'evaluation_timestamp': timestamp,
        'model_file': args.model,
        'episodes_evaluated': args.episodes
    }

    results_file = f"{args.output}_{timestamp}.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("✅ DYNAMIC PRICING EVALUATION COMPLETE!")
    print(f"   📊 Results: {results_file}")
    print(f"   🖼️ Plots: {plot_file}")
    print(f"   🎯 Variance improvement: {improvements['variance_improvement_pct']:.1f}%")
    print(f"   📉 Peak reduction: {improvements['peak_reduction_pct']:.1f}%")
    print("=" * 60)

    return 0

if __name__ == "__main__":
    sys.exit(main())