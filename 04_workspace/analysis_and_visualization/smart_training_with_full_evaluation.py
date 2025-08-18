#!/usr/bin/env python3
"""
Smart Training with Full Baseline Evaluation

This system:
1. Trains quickly on key time periods (morning peak, afternoon peak, mid-afternoon)
2. Every X episodes, runs full 24-hour evaluation against real baseline
3. Logs everything to WandB with comparison plots
4. Saves best models based on full-day performance
"""

import sys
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

# Import components
from sumo_env import SumoEnv
from ppo_components.ppo_agent import PPO

def load_real_baseline_data(baseline_file="baseline_24h_merged.json"):
    """Load the real baseline data."""
    print(f"📊 Loading real baseline data from {baseline_file}...")

    with open(baseline_file, 'r') as f:
        baseline_data = json.load(f)

    departures = np.array(baseline_data['departures_per_slot'])

    print(f"   ✅ Real baseline: {baseline_data['total_departures']:,} vehicles")
    print(f"   ⏰ Peak hour: {baseline_data['peak_hour']}")
    print(f"   📊 Variance: {baseline_data['demand_variance']:,.1f}")

    return baseline_data, departures

def create_training_environment(time_period: str, duration_hours: float = 2.0) -> SumoEnv:
    """Create environment for specific training periods."""

    # Define key time periods (in seconds from midnight)
    periods = {
        "morning_peak": (7 * 3600, 9 * 3600),      # 7:00-9:00 AM
        "afternoon_peak": (17 * 3600, 19 * 3600),  # 5:00-7:00 PM
        "mid_afternoon": (14 * 3600, 16 * 3600),   # 2:00-4:00 PM
        "random_peak": None  # Will be randomly selected
    }

    if time_period == "random_peak":
        # Randomly select one of the peak periods
        time_period = random.choice(["morning_peak", "afternoon_peak", "mid_afternoon"])
        print(f"   🎲 Random period selected: {time_period}")

    start_time, end_time = periods[time_period]
    sim_duration = int(duration_hours * 3600)  # Convert to seconds

    print(f"   🕐 Training period: {time_period}")
    print(f"   ⏱️ Duration: {duration_hours:.1f} hours ({sim_duration} seconds)")
    print(f"   🕐 Time range: {start_time//3600:02d}:{(start_time%3600)//60:02d} - {end_time//3600:02d}:{(end_time%3600)//60:02d}")

    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["106130759", "360361373", "48290550", "4414080#0", "4402297"],
        sim_max_steps=sim_duration,
        time_slot_duration=900,  # 15 minutes
        sumo_gui=False
    )

    return env

def create_full_evaluation_environment(episode_num: int = 0) -> SumoEnv:
    """Create environment for full 24-hour evaluation with varied seed."""
    print(f"   🌅 Full day evaluation environment (24 hours)")

    # Use different seed for each evaluation to avoid deterministic results
    eval_seed = 42 + episode_num * 7  # Different seed per episode
    print(f"   🎲 Evaluation seed: {eval_seed}")

    env = SumoEnv(
        sumo_cfg_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["106130759", "360361373", "48290550", "4414080#0", "4402297"],
        sim_max_steps=86400,  # 24 hours
        time_slot_duration=900,  # 15 minutes = 900 seconds
        sumo_gui=False,
        seed=eval_seed
    )

    return env

def run_training_episode(agent: PPO, env: SumoEnv) -> Tuple[float, Dict]:
    """Run a single training episode."""

    obs, _ = env.reset()
    total_reward = 0.0
    step_count = 0
    done = False

    while not done:
        # Get action from agent
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action_tensor, action_logprob, value = agent.actor_critic.act(obs_tensor)
            action = action_tensor.cpu().numpy().flatten()
            # Debug print for action
            if step_count < 3:
                print(f"[DEBUG] PPO action: {action}")

        # Take step in environment
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # Store experience
        agent.memory.push(obs, action, reward, value.item(), action_logprob.item())

        total_reward += reward
        step_count += 1
        obs = next_obs

    # Always complete the full episode before updating
    # Calculate final value for GAE
    with torch.no_grad():
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
        last_value = agent.actor_critic.get_value(obs_tensor).item() if not done else 0.0

    # Calculate GAE for the episode
    agent.memory.GAE_cal(last_value)

        # Update agent if we have enough experiences
    if agent.memory.idx >= agent.minibatch_size:
        agent.optimise()
        agent.memory.clear_memory()

    # Get episode info
    episode_info = env.get_episode_info()
    episode_info.update({
        'total_reward': total_reward,
        'step_count': step_count,
        'avg_reward_per_step': total_reward / max(1, step_count)
    })

    return total_reward, episode_info

def run_full_evaluation(agent: PPO, baseline_data: Dict, baseline_departures: np.ndarray, episode_num: int) -> Dict:
    """Run full 24-hour evaluation against real baseline."""

    print(f"🌅 Running full 24-hour evaluation (Episode {episode_num})...")

    # Create full evaluation environment with episode-specific seed
    eval_env = create_full_evaluation_environment(episode_num)

    start_time = time.time()

    # Run evaluation episode
    obs, _ = eval_env.reset()
    total_reward = 0.0
    done = False

    agent.actor_critic.eval()  # Set to evaluation mode

    while not done:
        # Get action from agent
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action_tensor, _, _ = agent.actor_critic.act(obs_tensor)
            action = action_tensor.cpu().numpy().flatten()

        # Take step
        next_obs, reward, terminated, truncated, info = eval_env.step(action)
        done = terminated or truncated

        total_reward += reward
        obs = next_obs

    agent.actor_critic.train()  # Back to training mode

    eval_time = time.time() - start_time

    # Extract results
    episode_info = eval_env.get_episode_info()
    agent_departures = np.zeros(96)  # 24 hours in 15-min slots

    # Extract departure data
    if hasattr(eval_env, 'departed_vehicles_log') and eval_env.departed_vehicles_log:
        for time_sec, departures, slot_idx in eval_env.departed_vehicles_log:
            if 0 <= slot_idx < 96:
                agent_departures[slot_idx] += departures

    # Calculate improvements
    improvements = calculate_improvements(baseline_departures, agent_departures)

    # Create comparison plot
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plot_file = f"full_eval_episode_{episode_num}_{timestamp}.png"
    create_comparison_plot(baseline_data, agent_departures, improvements, plot_file, episode_num)

    eval_env.close()

    print(f"   ✅ Evaluation complete ({eval_time:.1f}s)")
    print(f"   📊 Agent vehicles: {np.sum(agent_departures):,.0f}")
    print(f"   📈 Variance improvement: {improvements['variance_improvement_pct']:.1f}%")
    print(f"   📉 Peak reduction: {improvements['peak_reduction_pct']:.1f}%")

    return {
        'agent_departures': agent_departures.tolist(),
        'total_departures': int(np.sum(agent_departures)),
        'evaluation_time': eval_time,
        'total_reward': total_reward,
        'plot_file': plot_file,
        **improvements
    }

def calculate_improvements(baseline_departures: np.ndarray, agent_departures: np.ndarray) -> Dict:
    """Calculate improvement metrics."""

    # Variance improvement (traffic smoothing)
    baseline_variance = np.var(baseline_departures)
    agent_variance = np.var(agent_departures)
    variance_improvement = ((baseline_variance - agent_variance) / baseline_variance) * 100

    # Peak reduction
    baseline_peak = np.max(baseline_departures)
    agent_peak = np.max(agent_departures)
    peak_reduction = ((baseline_peak - agent_peak) / baseline_peak) * 100

    # Standard deviation improvement
    baseline_std = np.std(baseline_departures)
    agent_std = np.std(agent_departures)
    std_improvement = ((baseline_std - agent_std) / baseline_std) * 100

    # Coefficient of variation improvement
    baseline_cv = baseline_std / np.mean(baseline_departures) if np.mean(baseline_departures) > 0 else 0
    agent_cv = agent_std / np.mean(agent_departures) if np.mean(agent_departures) > 0 else 0
    cv_improvement = ((baseline_cv - agent_cv) / baseline_cv) * 100 if baseline_cv > 0 else 0

    return {
        'variance_improvement_pct': variance_improvement,
        'peak_reduction_pct': peak_reduction,
        'std_improvement_pct': std_improvement,
        'cv_improvement_pct': cv_improvement,
        'baseline_variance': baseline_variance,
        'agent_variance': agent_variance,
        'baseline_peak': baseline_peak,
        'agent_peak': agent_peak
    }

def create_comparison_plot(baseline_data: Dict, agent_departures: np.ndarray,
                          improvements: Dict, output_file: str, episode_num: int):
    """Create comparison plot for WandB."""

    baseline_departures = np.array(baseline_data['departures_per_slot'])
    time_hours = np.arange(len(baseline_departures)) * 0.25  # 15-min slots

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(f'Episode {episode_num}: Real Baseline vs RL Agent', fontsize=14, fontweight='bold')

    # Plot 1: Traffic comparison
    ax1 = axes[0, 0]
    ax1.plot(time_hours, baseline_departures, 'r-', linewidth=2, label='Real Baseline', alpha=0.8)
    ax1.plot(time_hours, agent_departures, 'b-', linewidth=2, label='RL Agent', alpha=0.8)
    ax1.fill_between(time_hours, baseline_departures, alpha=0.3, color='red')
    ax1.fill_between(time_hours, agent_departures, alpha=0.3, color='blue')
    ax1.set_title(f'Traffic Comparison\n{baseline_data["total_departures"]:,} vs {int(np.sum(agent_departures)):,} vehicles')
    ax1.set_xlabel('Time (Hours)')
    ax1.set_ylabel('Vehicles per 15-min slot')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(range(0, 25, 4))
    ax1.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 4)])

    # Plot 2: Improvement metrics
    ax2 = axes[0, 1]
    metrics = ['Variance\nImprovement', 'Peak\nReduction', 'Std Dev\nImprovement']
    values = [improvements['variance_improvement_pct'],
              improvements['peak_reduction_pct'],
              improvements['std_improvement_pct']]
    colors = ['green' if v > 0 else 'red' for v in values]
    bars = ax2.bar(metrics, values, color=colors, alpha=0.7)
    ax2.set_title('Traffic Improvement Metrics')
    ax2.set_ylabel('Improvement (%)')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)

    # Add value labels
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 1 if height >= 0 else height - 3,
                f'{value:.1f}%', ha='center', va='bottom' if height >= 0 else 'top', fontweight='bold')

    # Plot 3: Peak hours focus
    ax3 = axes[1, 0]
    morning_start, morning_end = 28, 36  # 7:00-9:00 AM (slots)
    evening_start, evening_end = 68, 76  # 17:00-19:00 PM (slots)

    # Morning peak
    ax3.plot(time_hours[morning_start:morning_end], baseline_departures[morning_start:morning_end],
             'r-', linewidth=3, label='Baseline Morning')
    ax3.plot(time_hours[morning_start:morning_end], agent_departures[morning_start:morning_end],
             'b-', linewidth=3, label='Agent Morning')

    # Evening peak
    ax3.plot(time_hours[evening_start:evening_end], baseline_departures[evening_start:evening_end],
             'r--', linewidth=3, label='Baseline Evening')
    ax3.plot(time_hours[evening_start:evening_end], agent_departures[evening_start:evening_end],
             'b--', linewidth=3, label='Agent Evening')

    ax3.set_title('Peak Hours Comparison')
    ax3.set_xlabel('Time (Hours)')
    ax3.set_ylabel('Vehicles per slot')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Plot 4: Statistics summary
    ax4 = axes[1, 1]
    ax4.axis('off')

    stats_text = f"""Episode {episode_num} Results:

Baseline Stats:
• Total vehicles: {baseline_data['total_departures']:,}
• Peak: {np.max(baseline_departures):,.0f} vehicles
• Variance: {np.var(baseline_departures):,.0f}
• Std: {np.std(baseline_departures):.0f}

Agent Stats:
• Total vehicles: {int(np.sum(agent_departures)):,}
• Peak: {np.max(agent_departures):,.0f} vehicles
• Variance: {np.var(agent_departures):,.0f}
• Std: {np.std(agent_departures):.0f}

Improvements:
• Variance: {improvements['variance_improvement_pct']:+.1f}%
• Peak: {improvements['peak_reduction_pct']:+.1f}%
• Std Dev: {improvements['std_improvement_pct']:+.1f}%"""

    ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8))

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"   📊 Plot saved: {output_file}")

def smart_training_system(
    num_episodes: int = 100,
    eval_frequency: int = 10,
    training_duration_hours: float = 2.0,
    training_periods: List[str] = ["morning_peak", "afternoon_peak", "mid_afternoon"]
):
    """Main smart training system."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Initialize WandB
    config = {
        'num_episodes': num_episodes,
        'eval_frequency': eval_frequency,
        'training_duration_hours': training_duration_hours,
        'training_periods': training_periods,
        'model_architecture': 'PPO-256-4layers',
        'approach': 'smart_training_with_full_evaluation'
    }

    run = wandb.init(
        project="smart-rl-traffic-training",
        config=config,
        name=f"smart_training_{timestamp}"
    )

    print("🧠 SMART TRAINING WITH FULL EVALUATION")
    print("=" * 60)
    print(f"📊 Episodes: {num_episodes}")
    print(f"🔄 Full evaluation every {eval_frequency} episodes")
    print(f"⏱️ Training duration: {training_duration_hours} hours per episode")
    print(f"🎯 Training periods: {', '.join(training_periods)}")

    # Load real baseline data
    baseline_data, baseline_departures = load_real_baseline_data()

    # Log baseline as artifact
    baseline_artifact = wandb.Artifact('real_baseline_24h', type='dataset')
    baseline_artifact.add_file('baseline_24h_merged.json')
    baseline_artifact.add_file('baseline_24h_merged.png')
    run.log_artifact(baseline_artifact)

    # Create initial training environment
    training_period = random.choice(training_periods)
    env = create_training_environment(training_period, training_duration_hours)

    # Create PPO agent
    print("🤖 Creating PPO agent...")
    agent = PPO(
        gamma=0.99,
        lamb=0.95,
        eps_clip=0.2,
        K_epochs=5,
        observation_space=env.observation_space,
        action_space=env.action_space,
        num_cells=256,
        layer_num=4,
        actor_lr=3e-4,
        critic_lr=1e-3,
        memory_size=128,
        minibatch_size=32,
        max_training_iter=200,
        cal_total_loss=True,
        c1=1.0,
        c2=0.01,
        early_stop=False,
        kl_threshold=0.15,
        parameters_hardshare=True,
        max_grad_norm=0.5,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        use_wandb=False
    )

    print(f"🔧 Device: {agent.device}")

    # Training metrics tracking
    best_overall_improvement = -float('inf')
    best_model = None
    training_start_time = time.time()

    # Training loop
    for episode in range(1, num_episodes + 1):
        episode_start_time = time.time()

        print(f"\n📈 Episode {episode}/{num_episodes}")

        # Randomly select training period
        training_period = random.choice(training_periods)

        # Create new environment for this episode (fresh SUMO instance)
        if episode > 1:
            env.close()
        env = create_training_environment(training_period, training_duration_hours)

        # Run training episode
        episode_reward, episode_info = run_training_episode(agent, env)
        episode_time = time.time() - episode_start_time

        print(f"   🎯 Period: {training_period}")
        print(f"   🎖️ Reward: {episode_reward:.2f}")
        print(f"   🚗 Departures: {episode_info.get('total_departures', 0):,}")
        print(f"   ⏱️ Time: {episode_time:.1f}s")

        # Log training metrics
        wandb.log({
            'episode': episode,
            'training/reward': episode_reward,
            'training/departures': episode_info.get('total_departures', 0),
            'training/variance': episode_info.get('demand_variance', 0),
            'training/period': training_period,
            'training/episode_time': episode_time,
            'training/avg_reward_per_step': episode_info.get('avg_reward_per_step', 0)
        })

        # Full evaluation every N episodes
        if episode % eval_frequency == 0:
            print(f"\n🌅 FULL 24-HOUR EVALUATION (Episode {episode})")

            eval_results = run_full_evaluation(agent, baseline_data, baseline_departures, episode)

            # Calculate overall improvement score
            overall_improvement = (
                eval_results['variance_improvement_pct'] +
                eval_results['peak_reduction_pct'] +
                eval_results['std_improvement_pct']
            ) / 3

            # Check if this is the best model
            if overall_improvement > best_overall_improvement:
                best_overall_improvement = overall_improvement
                best_model = agent.actor_critic.state_dict().copy()

                # Save best model
                model_path = f"best_smart_model_episode_{episode}_{timestamp}.pt"
                torch.save(agent.actor_critic.state_dict(), model_path)

                print(f"   🏆 NEW BEST MODEL! Overall improvement: {overall_improvement:.2f}%")
                print(f"   💾 Saved: {model_path}")

            # Log evaluation results
            wandb.log({
                'episode': episode,
                'eval/variance_improvement_pct': eval_results['variance_improvement_pct'],
                'eval/peak_reduction_pct': eval_results['peak_reduction_pct'],
                'eval/std_improvement_pct': eval_results['std_improvement_pct'],
                'eval/cv_improvement_pct': eval_results['cv_improvement_pct'],
                'eval/overall_improvement': overall_improvement,
                'eval/agent_total_departures': eval_results['total_departures'],
                'eval/baseline_total_departures': baseline_data['total_departures'],
                'eval/evaluation_time': eval_results['evaluation_time'],
                'eval/total_reward': eval_results['total_reward'],
                'eval/comparison_plot': wandb.Image(eval_results['plot_file']),
                'eval/best_overall_improvement': best_overall_improvement
            })

            print(f"   📊 Overall improvement: {overall_improvement:.2f}%")
            print(f"   🏅 Best so far: {best_overall_improvement:.2f}%")

    # Final summary
    total_training_time = time.time() - training_start_time

    print("\n" + "=" * 60)
    print("🎉 SMART TRAINING COMPLETED!")
    print(f"   ⏱️ Total time: {total_training_time/60:.1f} minutes")
    print(f"   🏆 Best overall improvement: {best_overall_improvement:.2f}%")
    print(f"   🎯 Episodes completed: {num_episodes}")
    print(f"   📊 Full evaluations: {num_episodes // eval_frequency}")
    print("=" * 60)

    # Save final model
    final_model_path = f"final_smart_model_{timestamp}.pt"
    torch.save(agent.actor_critic.state_dict(), final_model_path)

    # Final metrics
    wandb.log({
        'final/total_training_time_minutes': total_training_time / 60,
        'final/best_overall_improvement': best_overall_improvement,
        'final/episodes_completed': num_episodes,
        'final/evaluations_completed': num_episodes // eval_frequency
    })

    env.close()
    wandb.finish()

    return {
        'best_improvement': best_overall_improvement,
        'best_model_path': f"best_smart_model_episode_{num_episodes}_{timestamp}.pt",
        'final_model_path': final_model_path,
        'total_time': total_training_time
    }

def main():
    """Main function with configuration options."""

    print("🧠 SMART TRAINING WITH FULL EVALUATION")
    print("Choose training configuration:")
    print("1. Quick Test (30 episodes, eval every 5)")
    print("2. Standard Training (100 episodes, eval every 10)")
    print("3. Extended Training (200 episodes, eval every 15)")
    print("4. Marathon Training (500 episodes, eval every 20)")
    print("5. Custom")

    try:
        choice = input("\nEnter choice (1-5): ").strip()

        if choice == "1":
            print("🧪 Quick Test Configuration")
            results = smart_training_system(num_episodes=30, eval_frequency=5, training_duration_hours=1.5)
        elif choice == "2":
            print("🚀 Standard Training Configuration")
            results = smart_training_system(num_episodes=100, eval_frequency=10, training_duration_hours=2.0)
        elif choice == "3":
            print("💪 Extended Training Configuration")
            results = smart_training_system(num_episodes=200, eval_frequency=15, training_duration_hours=2.5)
        elif choice == "4":
            print("🏃‍♂️ Marathon Training Configuration")
            results = smart_training_system(num_episodes=500, eval_frequency=20, training_duration_hours=2.0)
        elif choice == "5":
            episodes = int(input("Number of episodes: "))
            eval_freq = int(input("Evaluation frequency: "))
            duration = float(input("Training duration (hours): "))
            results = smart_training_system(num_episodes=episodes, eval_frequency=eval_freq,
                                          training_duration_hours=duration)
        else:
            print("❌ Invalid choice")
            return

        print(f"\n🎉 Training completed!")
        print(f"   🏆 Best improvement: {results['best_improvement']:.2f}%")
        print(f"   ⏱️ Total time: {results['total_time']/60:.1f} minutes")

    except KeyboardInterrupt:
        print("\n👋 Training interrupted by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()