#!/usr/bin/env python3
"""
🚀 ENHANCED SIMPLE OPTIMIZED TRAINING
Fast training with full day evaluation every X episodes
"""

import os
import sys
import time
import numpy as np
import torch
import wandb
import json
import pickle
from typing import Dict, Optional
from datetime import datetime
import matplotlib.pyplot as plt

# Add current directory to path
sys.path.append(os.getcwd())
from sumo_env import SumoEnv
from ppo_components import PPO

class FullDayEvaluator:
    """Handles full day evaluation with baseline comparison"""

    def __init__(self, cache_dir: str = "evaluation_cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.baseline_24h = None

    def get_baseline_cache_path(self) -> str:
        return os.path.join(self.cache_dir, "baseline_24h.pkl")

    def load_or_create_baseline(self) -> Dict:
        """Load cached baseline or create new one"""
        cache_path = self.get_baseline_cache_path()

        if os.path.exists(cache_path):
            try:
                with open(cache_path, 'rb') as f:
                    baseline = pickle.load(f)
                print(f"📋 Loaded cached 24h baseline: {baseline['total_departures']:.0f} departures")
                return baseline
            except Exception as e:
                print(f"⚠️ Failed to load baseline cache: {e}")

        print("📊 Creating new 24h baseline...")
        return self.create_baseline()

    def create_baseline(self) -> Dict:
        """Create 24h baseline by running no-toll simulation"""
        env = create_full_day_environment()

        results = []
        for run in range(3):
            print(f"   Baseline run {run + 1}/3...")
            obs, _ = env.reset()
            zero_action = np.zeros(env.action_space.shape)

            done = False
            while not done:
                obs, _, terminated, truncated, _ = env.step(zero_action)
                done = terminated or truncated

            # Extract departure data
            num_slots = env.num_time_slots
            departures = np.zeros(num_slots)
            for _, count, slot_idx in env.departed_vehicles_log:
                if 0 <= slot_idx < num_slots:
                    departures[slot_idx] += count

            results.append({
                'departures': departures,
                'total_departures': departures.sum(),
                'variance': np.var(departures)
            })

        env.close()

        # Aggregate baseline
        all_departures = np.array([r['departures'] for r in results])
        baseline = {
            'average_departures': np.mean(all_departures, axis=0),
            'total_departures': np.mean([r['total_departures'] for r in results]),
            'average_variance': np.mean([r['variance'] for r in results]),
            'num_slots': num_slots
        }

        # Cache the baseline
        try:
            with open(self.get_baseline_cache_path(), 'wb') as f:
                pickle.dump(baseline, f)
            print(f"💾 Cached 24h baseline")
        except Exception as e:
            print(f"⚠️ Failed to cache baseline: {e}")

        print(f"📊 Baseline created: {baseline['total_departures']:.0f} departures, variance={baseline['average_variance']:.1f}")
        return baseline

    def run_full_day_evaluation(self, ppo_agent: PPO, episode_num: int) -> Dict:
        """Run comprehensive 24h evaluation"""
        print(f"🌅 Full day evaluation (episode {episode_num})...")

        # Get baseline if not loaded
        if self.baseline_24h is None:
            self.baseline_24h = self.load_or_create_baseline()

        # Run agent on full day
        env = create_full_day_environment()

        obs, _ = env.reset()
        done = False
        total_reward = 0

        eval_start_time = time.time()
        while not done:
            with torch.no_grad():
                action_tensor, _, _ = ppo_agent.actor_critic.act(torch.FloatTensor(obs).unsqueeze(0))
            action = action_tensor.detach().cpu().numpy().flatten() if ppo_agent.continous_action else action_tensor.item()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        eval_time = time.time() - eval_start_time

        # Extract agent departures
        num_slots = env.num_time_slots
        agent_departures = np.zeros(num_slots)
        for _, count, slot_idx in env.departed_vehicles_log:
            if 0 <= slot_idx < num_slots:
                agent_departures[slot_idx] += count

        env.close()

        # Calculate comprehensive metrics
        baseline_departures = self.baseline_24h['average_departures']
        baseline_variance = self.baseline_24h['average_variance']
        agent_variance = np.var(agent_departures)

        variance_improvement = ((baseline_variance - agent_variance) / baseline_variance) * 100
        peak_reduction = ((np.max(baseline_departures) - np.max(agent_departures)) / np.max(baseline_departures)) * 100

        # Traffic smoothness metrics
        agent_peak = np.max(agent_departures)
        baseline_peak = np.max(baseline_departures)
        agent_std = np.std(agent_departures)
        baseline_std = np.std(baseline_departures)
        std_improvement = ((baseline_std - agent_std) / baseline_std) * 100

        metrics = {
            'episode': episode_num,
            'evaluation_time_seconds': eval_time,
            'total_reward': total_reward,
            'agent_total_departures': agent_departures.sum(),
            'baseline_total_departures': self.baseline_24h['total_departures'],
            'agent_variance': agent_variance,
            'baseline_variance': baseline_variance,
            'variance_improvement_pct': variance_improvement,
            'agent_peak': agent_peak,
            'baseline_peak': baseline_peak,
            'peak_reduction_pct': peak_reduction,
            'agent_std': agent_std,
            'baseline_std': baseline_std,
            'std_improvement_pct': std_improvement,
            'agent_departures': agent_departures.tolist(),
            'baseline_departures': baseline_departures.tolist()
        }

        print(f"🌅 Full eval results:")
        print(f"   ⚡ Evaluation time: {eval_time:.1f}s")
        print(f"   📊 Variance improvement: {variance_improvement:.1f}%")
        print(f"   📉 Peak reduction: {peak_reduction:.1f}%")
        print(f"   📈 Std improvement: {std_improvement:.1f}%")

        # Create comparison plot
        self.create_comparison_plot(baseline_departures, agent_departures, metrics)

        return metrics

    def create_comparison_plot(self, baseline_departures: np.ndarray, agent_departures: np.ndarray, metrics: Dict):
        """Create and log comparison plot"""
        plt.figure(figsize=(15, 8))

        hours = np.arange(len(baseline_departures)) * 0.25  # 15-minute slots to hours

        plt.plot(hours, baseline_departures, label='Baseline (No Tolls)', linewidth=2, alpha=0.8, color='red')
        plt.plot(hours, agent_departures, label='Agent Policy', linewidth=2, alpha=0.8, color='blue')

        plt.title(f'Full Day Traffic Comparison - Episode {metrics["episode"]}\n'
                  f'Variance Improvement: {metrics["variance_improvement_pct"]:.1f}%, '
                  f'Peak Reduction: {metrics["peak_reduction_pct"]:.1f}%')
        plt.xlabel('Hour of Day')
        plt.ylabel('Vehicle Departures')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 24)

        # Add peak hour annotations
        plt.axvline(7.5, color='orange', linestyle='--', alpha=0.5, label='Morning Rush')
        plt.axvline(17.5, color='orange', linestyle='--', alpha=0.5, label='Evening Rush')

        plt.tight_layout()

        # Save and log plot
        plot_path = f"full_day_eval_ep{metrics['episode']}.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')

        wandb.log({
            "full_day_evaluation/comparison_plot": wandb.Image(plt),
            "full_day_evaluation/variance_improvement_pct": metrics["variance_improvement_pct"],
            "full_day_evaluation/peak_reduction_pct": metrics["peak_reduction_pct"],
            "full_day_evaluation/std_improvement_pct": metrics["std_improvement_pct"],
            "full_day_evaluation/evaluation_time_seconds": metrics["evaluation_time_seconds"],
            "full_day_evaluation/episode": metrics["episode"]
        })

        plt.close()
        print(f"   📊 Comparison plot saved: {plot_path}")

def create_fast_environment(duration_hours: float = 4.0) -> SumoEnv:
    """Create a fast training environment"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sumo_cfg = os.path.join(script_dir, "ITS", "workspace", "M50_simulation.sumo.cfg")

    if not os.path.exists(sumo_cfg):
        project_root_path = os.path.join(os.getcwd(), "04_workspace", "ITS", "workspace", "M50_simulation.sumo.cfg")
        if os.path.exists(project_root_path):
            sumo_cfg = project_root_path
        else:
            raise FileNotFoundError(f"SUMO config not found")

    episode_seconds = duration_hours * 3600
    slot_seconds = 15 * 60  # 15-minute slots

    print(f"🏗️ Fast environment: {duration_hours}h → {episode_seconds} seconds, {int(episode_seconds/slot_seconds)} slots")

    env = SumoEnv(
        sumo_cfg_file=sumo_cfg,
        sumo_gui=False,
        sim_max_steps=episode_seconds,
        time_slot_duration=slot_seconds,
        driver_flexibility_prob=0.25,
        max_toll_value=15.0,
        seed=42,
        alpha=1.2,
        beta=0.2,
        gamma=0.05
    )

    return env

def create_full_day_environment() -> SumoEnv:
    """Create 24h evaluation environment"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sumo_cfg = os.path.join(script_dir, "ITS", "workspace", "M50_simulation.sumo.cfg")

    if not os.path.exists(sumo_cfg):
        project_root_path = os.path.join(os.getcwd(), "04_workspace", "ITS", "workspace", "M50_simulation.sumo.cfg")
        if os.path.exists(project_root_path):
            sumo_cfg = project_root_path
        else:
            raise FileNotFoundError(f"SUMO config not found")

    episode_seconds = 24 * 3600  # 24 hours
    slot_seconds = 15 * 60  # 15-minute slots

    env = SumoEnv(
        sumo_cfg_file=sumo_cfg,
        sumo_gui=False,
        sim_max_steps=episode_seconds,
        time_slot_duration=slot_seconds,
        driver_flexibility_prob=0.30,  # Full day average
        max_toll_value=15.0,
        seed=42,
        alpha=1.2,
        beta=0.2,
        gamma=0.05
    )

    return env

def enhanced_fast_training(
    duration_hours: float = 4.0,
    num_episodes: int = 20,
    quick_eval_frequency: int = 5,
    full_day_eval_frequency: int = 10
) -> Dict:
    """Run fast training with comprehensive full day evaluation"""

    print(f"🚀 ENHANCED FAST TRAINING")
    print(f"Episode duration: {duration_hours} hours")
    print(f"Number of episodes: {num_episodes}")
    print(f"Quick evaluation every: {quick_eval_frequency} episodes")
    print(f"Full day evaluation every: {full_day_eval_frequency} episodes")
    print("=" * 60)

    # Initialize wandb
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wandb.init(
        project="Enhanced-Optimized-Traffic-RL",
        name=f"enhanced-training-{timestamp}",
        config={
            "duration_hours": duration_hours,
            "num_episodes": num_episodes,
            "quick_eval_frequency": quick_eval_frequency,
            "full_day_eval_frequency": full_day_eval_frequency,
            "approach": "enhanced_fast_training"
        }
    )

    # Create evaluator
    evaluator = FullDayEvaluator()

    # Create environment
    env = create_fast_environment(duration_hours)

    # Create PPO agent
    ppo_agent = PPO(
        gamma=0.99,
        lamb=0.95,
        eps_clip=0.2,
        K_epochs=5,
        observation_space=env.observation_space,
        action_space=env.action_space,
        num_cells=128,
        layer_num=3,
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
        device=torch.device("cpu")
    )

    # Training metrics
    results = {
        'episodes': [],
        'rewards': [],
        'departures': [],
        'variances': [],
        'training_time': 0,
        'best_reward': float('-inf'),
        'full_day_evaluations': [],
        'best_variance_improvement': float('-inf')
    }

    start_time = time.time()

    # Training loop
    for episode in range(1, num_episodes + 1):
        episode_start = time.time()

        print(f"\n📈 Episode {episode}/{num_episodes}")

        # Training episode
        obs, _ = env.reset()
        done = False

        while not done:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                action_tensor, action_logprob, value = ppo_agent.actor_critic.act(obs_tensor)
                action = action_tensor.cpu().numpy().flatten()
                # Debug print for action
                if step_count < 3:
                    print(f"[DEBUG] PPO action: {action}")

            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            ppo_agent.memory.push(obs, action, reward, value.item(), action_logprob.item())
            obs = next_obs

        # Calculate episode metrics
        episode_reward = ppo_agent.memory.rew_buf.sum()
        episode_time = time.time() - episode_start

        # Update agent
        if len(ppo_agent.memory.rew_buf) >= ppo_agent.minibatch_size:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                last_value = ppo_agent.actor_critic.get_value(obs_tensor).item()
            ppo_agent.memory.GAE_cal(last_value)
            ppo_agent.optimise()
            ppo_agent.memory.clear_memory()

        # Extract episode info
        ep_info = env.get_episode_info()
        departures = ep_info.get('total_departures', 0)
        variance = ep_info.get('demand_variance', 0)

        # Store results
        results['episodes'].append(episode)
        results['rewards'].append(episode_reward)
        results['departures'].append(departures)
        results['variances'].append(variance)

        if episode_reward > results['best_reward']:
            results['best_reward'] = episode_reward
            print(f"🎉 New best reward: {episode_reward:.2f}")

        # Basic logging
        wandb.log({
            'episode': episode,
            'episode_reward': episode_reward,
            'total_departures': departures,
            'demand_variance': variance,
            'episode_time_seconds': episode_time,
            'best_reward': results['best_reward']
        })

        print(f"   Reward: {episode_reward:.2f}, Departures: {departures}, "
              f"Variance: {variance:.1f}, Time: {episode_time:.1f}s")

        # Quick evaluation
        if episode % quick_eval_frequency == 0:
            print(f"⚡ Quick evaluation at episode {episode}")
            recent_rewards = results['rewards'][-quick_eval_frequency:]
            recent_variances = results['variances'][-quick_eval_frequency:]
            avg_reward = np.mean(recent_rewards)
            avg_variance = np.mean(recent_variances)
            reward_trend = recent_rewards[-1] - recent_rewards[0] if len(recent_rewards) > 1 else 0

            print(f"   📈 Avg reward (last {quick_eval_frequency}): {avg_reward:.2f}")
            print(f"   📊 Avg variance (last {quick_eval_frequency}): {avg_variance:.1f}")
            print(f"   📈 Reward trend: {reward_trend:+.2f}")

            wandb.log({
                f'quick_eval/avg_reward_last_{quick_eval_frequency}': avg_reward,
                f'quick_eval/avg_variance_last_{quick_eval_frequency}': avg_variance,
                f'quick_eval/reward_trend': reward_trend,
                'quick_eval/episode': episode
            })

        # Full day evaluation
        if episode % full_day_eval_frequency == 0:
            print(f"🌅 === FULL DAY EVALUATION ===")

            try:
                full_eval_metrics = evaluator.run_full_day_evaluation(ppo_agent, episode)
                results['full_day_evaluations'].append(full_eval_metrics)

                # Track best variance improvement
                variance_improvement = full_eval_metrics['variance_improvement_pct']
                if variance_improvement > results['best_variance_improvement']:
                    results['best_variance_improvement'] = variance_improvement
                    print(f"🎯 New best variance improvement: {variance_improvement:.1f}%")

                    # Save best model
                    best_model_path = f"best_enhanced_model_{timestamp}.pt"
                    torch.save(ppo_agent.actor_critic.state_dict(), best_model_path)
                    print(f"💾 Best model saved: {best_model_path}")

                # Log full evaluation metrics
                wandb.log({
                    **{f"full_day_eval/{k}": v for k, v in full_eval_metrics.items() if isinstance(v, (int, float))},
                    'best_variance_improvement': results['best_variance_improvement']
                })

            except Exception as e:
                print(f"❌ Full day evaluation failed: {e}")

    # Final results
    results['training_time'] = time.time() - start_time

    # Close environment
    env.close()

    # Final full day evaluation
    if num_episodes % full_day_eval_frequency != 0:
        print(f"\n🌅 === FINAL FULL DAY EVALUATION ===")
        try:
            final_eval = evaluator.run_full_day_evaluation(ppo_agent, num_episodes)
            results['full_day_evaluations'].append(final_eval)
            results['final_evaluation'] = final_eval
        except Exception as e:
            print(f"❌ Final evaluation failed: {e}")

    print(f"\n🎯 ENHANCED TRAINING COMPLETED")
    print(f"   Total time: {results['training_time']/60:.1f} minutes")
    print(f"   Best reward: {results['best_reward']:.2f}")
    print(f"   Best variance improvement: {results['best_variance_improvement']:.1f}%")
    print(f"   Full day evaluations: {len(results['full_day_evaluations'])}")

    # Save final model
    final_model_path = f"enhanced_model_final_{timestamp}.pt"
    torch.save(ppo_agent.actor_critic.state_dict(), final_model_path)
    print(f"   Final model saved: {final_model_path}")

    wandb.log({
        'final/training_time_minutes': results['training_time']/60,
        'final/best_reward': results['best_reward'],
        'final/best_variance_improvement': results['best_variance_improvement'],
        'final/total_episodes': num_episodes,
        'final/full_day_evaluations_count': len(results['full_day_evaluations'])
    })

    wandb.finish()
    return results

def main():
    """Main function with enhanced training options"""
    print("🚀 ENHANCED OPTIMIZED TRAINING WITH FULL DAY EVALUATION")
    print("1. Quick Test (10 min) - 1h episodes, 8 episodes, full eval every 4")
    print("2. Fast Training (20 min) - 2h episodes, 12 episodes, full eval every 6")
    print("3. Standard Training (45 min) - 4h episodes, 20 episodes, full eval every 10")
    print("4. Extended Training (90 min) - 4h episodes, 40 episodes, full eval every 10")
    print("5. Custom")

    try:
        choice = input("\nEnter choice (1-5): ").strip()

        if choice == "1":
            print("🧪 Quick Test with Full Day Evaluation")
            results = enhanced_fast_training(duration_hours=1.0, num_episodes=8, quick_eval_frequency=2, full_day_eval_frequency=4)
        elif choice == "2":
            print("⚡ Fast Training with Full Day Evaluation")
            results = enhanced_fast_training(duration_hours=2.0, num_episodes=12, quick_eval_frequency=3, full_day_eval_frequency=6)
        elif choice == "3":
            print("🚀 Standard Training with Full Day Evaluation")
            results = enhanced_fast_training(duration_hours=4.0, num_episodes=20, quick_eval_frequency=5, full_day_eval_frequency=10)
        elif choice == "4":
            print("💪 Extended Training with Full Day Evaluation")
            results = enhanced_fast_training(duration_hours=4.0, num_episodes=40, quick_eval_frequency=5, full_day_eval_frequency=10)
        elif choice == "5":
            duration = float(input("Episode duration (hours): "))
            episodes = int(input("Number of episodes: "))
            quick_freq = int(input("Quick evaluation frequency: "))
            full_freq = int(input("Full day evaluation frequency: "))
            results = enhanced_fast_training(duration, episodes, quick_freq, full_freq)
        else:
            print("❌ Invalid choice")
            return

        print("\n🎉 Enhanced training completed successfully!")
        print(f"🎯 Best variance improvement achieved: {results['best_variance_improvement']:.1f}%")

    except KeyboardInterrupt:
        print("\n👋 Training interrupted by user")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
