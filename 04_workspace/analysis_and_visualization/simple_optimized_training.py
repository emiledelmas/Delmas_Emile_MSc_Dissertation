#!/usr/bin/env python3
"""
🚀 SIMPLE OPTIMIZED TRAINING
Fast training with periodic evaluation - avoids connection switching issues
"""

import os
import sys
import time
import numpy as np
import torch
import wandb
from typing import Dict
from datetime import datetime

# Add current directory to path
sys.path.append(os.getcwd())
from sumo_env import SumoEnv
from ppo_components import PPO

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

    # Fast training configuration
    episode_seconds = duration_hours * 3600
    slot_seconds = 15 * 60  # 15-minute slots

    print(f"🏗️ Fast environment: {duration_hours}h → {episode_seconds} seconds, {int(episode_seconds/slot_seconds)} slots")

    env = SumoEnv(
        sumo_cfg_file=sumo_cfg,
        sumo_gui=False,
        sim_max_steps=episode_seconds,
        time_slot_duration=slot_seconds,
        driver_flexibility_prob=0.25,  # Moderate flexibility
        max_toll_value=15.0,
        seed=42,
        alpha=1.2,
        beta=0.2,
        gamma=0.05
    )

    return env

def simple_fast_training(
    duration_hours: float = 4.0,
    num_episodes: int = 20,
    evaluation_frequency: int = 5
) -> Dict:
    """Run fast training with simple evaluation"""

    print(f"🚀 SIMPLE FAST TRAINING")
    print(f"Episode duration: {duration_hours} hours")
    print(f"Number of episodes: {num_episodes}")
    print(f"Evaluation every: {evaluation_frequency} episodes")
    print("=" * 50)

    # Initialize wandb
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wandb.init(
        project="Simple-Optimized-Traffic-RL",
        name=f"fast-training-{timestamp}",
        config={
            "duration_hours": duration_hours,
            "num_episodes": num_episodes,
            "evaluation_frequency": evaluation_frequency,
            "approach": "simple_fast_training"
        }
    )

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
        'best_reward': float('-inf')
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

        # Log to wandb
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

        # Simple evaluation (every N episodes)
        if episode % evaluation_frequency == 0:
            print(f"📊 Evaluation at episode {episode}")

            # Calculate recent performance
            recent_rewards = results['rewards'][-evaluation_frequency:]
            recent_variances = results['variances'][-evaluation_frequency:]

            avg_reward = np.mean(recent_rewards)
            avg_variance = np.mean(recent_variances)
            reward_trend = recent_rewards[-1] - recent_rewards[0] if len(recent_rewards) > 1 else 0

            print(f"   📈 Avg reward (last {evaluation_frequency}): {avg_reward:.2f}")
            print(f"   📊 Avg variance (last {evaluation_frequency}): {avg_variance:.1f}")
            print(f"   📈 Reward trend: {reward_trend:+.2f}")

            # Log evaluation
            wandb.log({
                f'eval/avg_reward_last_{evaluation_frequency}': avg_reward,
                f'eval/avg_variance_last_{evaluation_frequency}': avg_variance,
                f'eval/reward_trend': reward_trend,
                'eval/episode': episode
            })

    # Final results
    results['training_time'] = time.time() - start_time

    # Close environment
    env.close()

    print(f"\n🎯 TRAINING COMPLETED")
    print(f"   Total time: {results['training_time']/60:.1f} minutes")
    print(f"   Best reward: {results['best_reward']:.2f}")
    print(f"   Avg variance: {np.mean(results['variances']):.1f}")
    print(f"   Total departures (last): {results['departures'][-1]}")

    # Save model
    model_path = f"simple_optimized_model_{timestamp}.pt"
    torch.save(ppo_agent.actor_critic.state_dict(), model_path)
    print(f"   Model saved: {model_path}")

    wandb.log({
        'final/training_time_minutes': results['training_time']/60,
        'final/best_reward': results['best_reward'],
        'final/avg_variance': np.mean(results['variances']),
        'final/total_episodes': num_episodes
    })

    wandb.finish()
    return results

def main():
    """Main function with different configurations"""
    print("🚀 SIMPLE OPTIMIZED TRAINING OPTIONS")
    print("1. Quick Test (5 min) - 1h episodes, 5 episodes")
    print("2. Fast Training (15 min) - 2h episodes, 10 episodes")
    print("3. Standard Training (30 min) - 4h episodes, 15 episodes")
    print("4. Extended Training (60 min) - 4h episodes, 30 episodes")
    print("5. Custom")

    try:
        choice = input("\nEnter choice (1-5): ").strip()

        if choice == "1":
            print("🧪 Quick Test")
            results = simple_fast_training(duration_hours=1.0, num_episodes=5, evaluation_frequency=2)
        elif choice == "2":
            print("⚡ Fast Training")
            results = simple_fast_training(duration_hours=2.0, num_episodes=10, evaluation_frequency=3)
        elif choice == "3":
            print("🚀 Standard Training")
            results = simple_fast_training(duration_hours=4.0, num_episodes=15, evaluation_frequency=5)
        elif choice == "4":
            print("💪 Extended Training")
            results = simple_fast_training(duration_hours=4.0, num_episodes=30, evaluation_frequency=5)
        elif choice == "5":
            duration = float(input("Episode duration (hours): "))
            episodes = int(input("Number of episodes: "))
            eval_freq = int(input("Evaluation frequency: "))
            results = simple_fast_training(duration, episodes, eval_freq)
        else:
            print("❌ Invalid choice")
            return

        print("\n🎉 Training completed successfully!")

    except KeyboardInterrupt:
        print("\n👋 Training interrupted by user")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()