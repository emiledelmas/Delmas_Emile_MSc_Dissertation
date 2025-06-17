#!/usr/bin/env python3
"""
Fast Full-Day Evaluation using Real Baseline Data

This script uses the user's real baseline data from baseline_24h_merged.json
and only runs agent evaluation using SUMO environment. No synthetic data!
"""

import sys
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import torch
import argparse
from datetime import datetime
import wandb

# Import your existing components
from sumo_env import SumoEnv
from ppo_components.ppo_agent import PPO

def load_real_baseline_data(baseline_file="baseline_24h_merged.json"):
    """Load the user's real baseline data from SUMO simulation."""
    print(f"📊 Loading real baseline data from {baseline_file}...")

    if not os.path.exists(baseline_file):
        raise FileNotFoundError(f"Baseline file not found: {baseline_file}")

    with open(baseline_file, 'r') as f:
        baseline_data = json.load(f)

    departures = np.array(baseline_data['departures_per_slot'])

    print(f"   ✅ Loaded real baseline data:")
    print(f"   📈 Total vehicles: {baseline_data['total_departures']:,}")
    print(f"   ⏰ Peak hour: {baseline_data['peak_hour']}")
    print(f"   📊 Demand variance: {baseline_data['demand_variance']:,.1f}")
    print(f"   🕐 Time slots: {baseline_data['num_slots']} x {baseline_data['slot_duration_minutes']}min")

    return baseline_data, departures

def run_agent_evaluation_only(policy_model, env, num_episodes=3, episode_length=96):
    """Run ONLY agent evaluation using real SUMO environment - no baseline generation."""

    print(f"🚗 Running agent evaluation with SUMO environment...")
    print(f"   Episodes: {num_episodes}")
    print(f"   Episode length: {episode_length} time slots (24 hours)")
    print(f"   Using real SUMO M50 simulation")

    all_departures = []
    all_tolls = []
    all_rewards = []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy_model.to(device)
    policy_model.eval()

    for episode in range(num_episodes):
        print(f"   🔄 Episode {episode + 1}/{num_episodes}")

        # Reset SUMO environment
        state, info = env.reset()
        episode_rewards = []
        done = False

        while not done:
            # Get action from trained policy
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)

            with torch.no_grad():
                action_tensor, _, _ = policy_model.act(state_tensor)
                action = action_tensor.cpu().numpy().flatten()

            # Apply action in SUMO environment
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            episode_rewards.append(reward)
            state = next_state

        # Extract departures data from SUMO simulation
        episode_departures = np.zeros(episode_length)
        if hasattr(env, 'departed_vehicles_log') and env.departed_vehicles_log:
            for time_sec, departures, slot_idx in env.departed_vehicles_log:
                if 0 <= slot_idx < episode_length:
                    episode_departures[slot_idx] += departures

        # Extract toll profile applied by agent
        episode_tolls = np.zeros(episode_length)
        if hasattr(env, 'current_toll_profile') and len(env.current_toll_profile) > 0:
            profile_length = min(len(env.current_toll_profile), episode_length)
            episode_tolls[:profile_length] = env.current_toll_profile[:profile_length]

        all_departures.append(episode_departures)
        all_tolls.append(episode_tolls)
        all_rewards.extend(episode_rewards)

        # Episode summary
        avg_reward = np.mean(episode_rewards)
        total_departures = np.sum(episode_departures)
        avg_toll = np.mean(episode_tolls[episode_tolls > 0]) if np.any(episode_tolls > 0) else 0

        print(f"      ✅ Avg reward: {avg_reward:.2f}")
        print(f"      🚗 Total departures: {total_departures:.0f}")
        print(f"      💰 Avg toll: €{avg_toll:.2f}")

    # Average results across episodes
    avg_departures = np.mean(all_departures, axis=0)
    avg_tolls = np.mean(all_tolls, axis=0)

    print(f"   ✅ Agent evaluation complete using real SUMO simulation")
    print(f"   📊 Average departures per slot: {np.mean(avg_departures):.1f}")
    print(f"   💰 Average toll applied: €{np.mean(avg_tolls[avg_tolls > 0]):.2f}")

    return {
        'departures_per_slot': avg_departures.tolist(),
        'tolls_per_slot': avg_tolls.tolist(),
        'rewards': all_rewards,
        'total_departures': int(np.sum(avg_departures)),
        'num_episodes': num_episodes
    }

def calculate_real_improvements(baseline_departures, agent_departures):
    """Calculate improvement metrics using real baseline vs agent results."""

    print(f"📈 Calculating real improvement metrics...")

    # Traffic variance reduction (smoother traffic flow)
    baseline_variance = np.var(baseline_departures)
    agent_variance = np.var(agent_departures)
    variance_improvement = ((baseline_variance - agent_variance) / baseline_variance) * 100

    # Peak hour reduction
    baseline_peak = np.max(baseline_departures)
    agent_peak = np.max(agent_departures)
    peak_reduction = ((baseline_peak - agent_peak) / baseline_peak) * 100

    # Standard deviation improvement (load distribution)
    baseline_std = np.std(baseline_departures)
    agent_std = np.std(agent_departures)
    std_improvement = ((baseline_std - agent_std) / baseline_std) * 100

    # Coefficient of variation improvement (traffic evenness)
    baseline_cv = baseline_std / np.mean(baseline_departures)
    agent_cv = agent_std / np.mean(agent_departures)
    cv_improvement = ((baseline_cv - agent_cv) / baseline_cv) * 100

    metrics = {
        'variance_improvement_pct': variance_improvement,
        'peak_reduction_pct': peak_reduction,
        'std_improvement_pct': std_improvement,
        'cv_improvement_pct': cv_improvement,
        'baseline_variance': baseline_variance,
        'agent_variance': agent_variance,
        'baseline_peak': baseline_peak,
        'agent_peak': agent_peak
    }

    print(f"   📊 Variance improvement: {variance_improvement:.1f}%")
    print(f"   📉 Peak reduction: {peak_reduction:.1f}%")
    print(f"   📈 Std deviation improvement: {std_improvement:.1f}%")
    print(f"   🎯 Coefficient of variation improvement: {cv_improvement:.1f}%")

    return metrics

def create_real_comparison_plot(baseline_data, agent_data, improvements, output_file):
    """Create comparison plot using real baseline data vs agent results."""

    print(f"🖼️ Creating real baseline vs agent comparison plot...")

    baseline_departures = np.array(baseline_data['departures_per_slot'])
    agent_departures = np.array(agent_data['departures_per_slot'])
    tolls = np.array(agent_data['tolls_per_slot'])

    # Time axis in hours
    slot_duration = baseline_data['slot_duration_minutes']
    time_hours = np.arange(len(baseline_departures)) * (slot_duration / 60)

    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    fig.suptitle('Real Baseline vs RL Agent Traffic Comparison', fontsize=16, fontweight='bold')

    # Plot 1: Real traffic comparison
    ax1 = axes[0, 0]
    ax1.plot(time_hours, baseline_departures, linewidth=3, label='Real Baseline (SUMO)', color='red', alpha=0.8)
    ax1.plot(time_hours, agent_departures, linewidth=3, label='RL Agent (SUMO)', color='blue', alpha=0.8)
    ax1.fill_between(time_hours, baseline_departures, alpha=0.3, color='red')
    ax1.fill_between(time_hours, agent_departures, alpha=0.3, color='blue')

    ax1.set_title(f'Real Traffic Comparison\n{baseline_data["total_departures"]:,} vs {agent_data["total_departures"]:,} vehicles')
    ax1.set_xlabel('Time of Day (Hours)')
    ax1.set_ylabel(f'Vehicles per {slot_duration}-min Slot')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Format x-axis with proper time labels
    hour_ticks = np.arange(0, 25, 3)
    hour_labels = [f"{h:02d}:00" for h in hour_ticks]
    ax1.set_xticks(hour_ticks)
    ax1.set_xticklabels(hour_labels)

    # Plot 2: Agent's toll pricing strategy
    ax2 = axes[0, 1]
    ax2.plot(time_hours, tolls, linewidth=3, color='green', label='Agent Toll Price')
    ax2.fill_between(time_hours, tolls, alpha=0.4, color='green')
    ax2.set_title('RL Agent Toll Pricing Strategy')
    ax2.set_xlabel('Time of Day (Hours)')
    ax2.set_ylabel('Toll Price (€)')
    ax2.set_xticks(hour_ticks)
    ax2.set_xticklabels(hour_labels)
    ax2.grid(True, alpha=0.3)

    # Overlay agent departures
    ax2_twin = ax2.twinx()
    ax2_twin.plot(time_hours, agent_departures, linewidth=1, color='blue', alpha=0.6, linestyle='--', label='Agent Departures')
    ax2_twin.set_ylabel('Vehicles per Slot', color='blue')
    ax2_twin.tick_params(axis='y', labelcolor='blue')

    # Combined legend
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

    # Plot 3: Real improvement metrics
    ax3 = axes[1, 0]
    metrics_names = ['Variance\nImprovement', 'Peak\nReduction', 'Std Dev\nImprovement', 'CV\nImprovement']
    metrics_values = [
        improvements['variance_improvement_pct'],
        improvements['peak_reduction_pct'],
        improvements['std_improvement_pct'],
        improvements['cv_improvement_pct']
    ]

    colors = ['green' if v > 0 else 'red' for v in metrics_values]
    bars = ax3.bar(metrics_names, metrics_values, color=colors, alpha=0.7, edgecolor='black')
    ax3.set_title('Real Traffic Improvement Metrics')
    ax3.set_ylabel('Improvement (%)')
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=1)

    # Add value labels on bars
    for bar, value in zip(bars, metrics_values):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.5 if height >= 0 else height - 1.5,
                f'{value:.1f}%', ha='center', va='bottom' if height >= 0 else 'top', fontweight='bold')

    # Plot 4: Statistical comparison
    ax4 = axes[1, 1]

    # Box plot comparison
    data_to_plot = [baseline_departures, agent_departures]
    box_plot = ax4.boxplot(data_to_plot, labels=['Real Baseline', 'RL Agent'], patch_artist=True)
    box_plot['boxes'][0].set_facecolor('red')
    box_plot['boxes'][0].set_alpha(0.5)
    box_plot['boxes'][1].set_facecolor('blue')
    box_plot['boxes'][1].set_alpha(0.5)

    ax4.set_title('Traffic Distribution Comparison')
    ax4.set_ylabel('Vehicles per Slot')
    ax4.grid(True, alpha=0.3)

    # Add statistics text
    stats_text = f"""Real Baseline Stats:
Mean: {np.mean(baseline_departures):.0f}
Std: {np.std(baseline_departures):.0f}
Peak: {np.max(baseline_departures):.0f}

RL Agent Stats:
Mean: {np.mean(agent_departures):.0f}
Std: {np.std(agent_departures):.0f}
Peak: {np.max(agent_departures):.0f}"""

    ax4.text(0.02, 0.98, stats_text, transform=ax4.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"   ✅ Comparison plot saved: {output_file}")

    return output_file

def main():
    """Main function for fast real baseline evaluation."""

    parser = argparse.ArgumentParser(description="Fast evaluation using real baseline data")
    parser.add_argument("--model", required=True, help="Path to trained model (.pt file)")
    parser.add_argument("--baseline", default="baseline_24h_merged.json", help="Real baseline data file")
    parser.add_argument("--episodes", type=int, default=3, help="Number of evaluation episodes")
    parser.add_argument("--gui", action="store_true", help="Show SUMO GUI")
    parser.add_argument("--wandb", action="store_true", help="Log to WandB")

    args = parser.parse_args()

    print("🚗 Fast Real Baseline Evaluation")
    print("=" * 50)
    print(f"Model: {args.model}")
    print(f"Baseline: {args.baseline}")
    print(f"Episodes: {args.episodes}")
    print(f"Using SUMO GUI: {args.gui}")

    # Step 1: Load real baseline data (instant - no simulation)
    baseline_data, baseline_departures = load_real_baseline_data(args.baseline)

    # Step 2: Setup WandB if requested
    if args.wandb:
        wandb.init(
            project="fast-real-evaluation",
            config={
                'model_path': args.model,
                'baseline_file': args.baseline,
                'num_episodes': args.episodes,
                'baseline_vehicles': baseline_data['total_departures'],
                'baseline_peak_hour': baseline_data['peak_hour']
            }
        )

    # Step 3: Initialize SUMO environment
    print("🏗️ Initializing SUMO environment...")
    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["106130759", "360361373", "48290550", "4414080#0", "4402297"],
        sim_max_steps=86400,  # 24 hours * 3600 seconds = full day simulation
        time_slot_duration=900,  # 15 minutes = 900 seconds (to match baseline)
        sumo_gui=args.gui
    )

        # Step 4: Load trained model
    print(f"🧠 Loading trained model: {args.model}")
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model file not found: {args.model}")

    # Create PPO agent with matching architecture (from original training)
    agent = PPO(
        gamma=0.99,
        lamb=0.95,
        eps_clip=0.2,
        K_epochs=5,
        observation_space=env.observation_space,
        action_space=env.action_space,
        num_cells=256,  # Match original training architecture
        layer_num=4,    # Match original training architecture
        actor_lr=3e-4,
        critic_lr=1e-3,
        memory_size=64,
        minibatch_size=16,
        max_training_iter=100,
        cal_total_loss=True,
        c1=1.0,
        c2=0.01,
        early_stop=False,
        kl_threshold=0.15,
        parameters_hardshare=True,
        max_grad_norm=0.5,
        device=torch.device("cpu"),
        use_wandb=False  # Don't initialize wandb in the agent
    )

    # Load the trained state dict
    agent.actor_critic.load_state_dict(torch.load(args.model, map_location='cpu'))

        # Step 5: Run ONLY agent evaluation (fast - no baseline generation)
    start_time = datetime.now()
    agent_data = run_agent_evaluation_only(
        agent.actor_critic,
        env,
        num_episodes=args.episodes,
        episode_length=96
    )
    eval_time = (datetime.now() - start_time).total_seconds()

    print(f"⏱️ Evaluation time: {eval_time:.1f} seconds")

    # Step 6: Calculate real improvements
    agent_departures = np.array(agent_data['departures_per_slot'])
    improvements = calculate_real_improvements(baseline_departures, agent_departures)

    # Step 7: Create comparison plot
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plot_file = f"real_baseline_vs_agent_{timestamp}.png"
    create_real_comparison_plot(baseline_data, agent_data, improvements, plot_file)

    # Step 8: Log results
    if args.wandb:
        wandb.log({
            'variance_improvement_pct': improvements['variance_improvement_pct'],
            'peak_reduction_pct': improvements['peak_reduction_pct'],
            'std_improvement_pct': improvements['std_improvement_pct'],
            'cv_improvement_pct': improvements['cv_improvement_pct'],
            'agent_total_departures': agent_data['total_departures'],
            'evaluation_time_seconds': eval_time,
            'comparison_plot': wandb.Image(plot_file)
        })
        wandb.finish()

    # Final summary
    print("\n" + "=" * 60)
    print("✅ FAST REAL BASELINE EVALUATION COMPLETE!")
    print(f"   ⏱️ Evaluation time: {eval_time:.1f} seconds")
    print(f"   📊 Variance improvement: {improvements['variance_improvement_pct']:.1f}%")
    print(f"   📉 Peak reduction: {improvements['peak_reduction_pct']:.1f}%")
    print(f"   🎯 Overall improvement: {(improvements['variance_improvement_pct'] + improvements['peak_reduction_pct'])/2:.1f}%")
    print(f"   🖼️ Plot: {plot_file}")
    print(f"   🚗 Real baseline: {baseline_data['total_departures']:,} vehicles")
    print(f"   🤖 Agent result: {agent_data['total_departures']:,} vehicles")
    print("=" * 60)

    return 0

if __name__ == "__main__":
    sys.exit(main())