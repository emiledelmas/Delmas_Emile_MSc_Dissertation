#!/usr/bin/env python3
"""
Fast PPO Hyperparameter Sweep

Optimized version for quick hyperparameter exploration:
- Shorter episodes (30 instead of 50)
- Less frequent full evaluations (every 15 episodes instead of 10)
- Shorter training periods (1.5 hours instead of 2.0)
- Focus on speed while maintaining meaningful results
"""

import sys
import os
import json
import numpy as np
import torch
import time
import random
from datetime import datetime
from typing import Dict, List, Tuple
import wandb

# Import components
from sumo_env import SumoEnv
from ppo_components.ppo_agent import PPO
from smart_training_with_full_evaluation import (
    load_real_baseline_data,
    create_training_environment,
    create_full_evaluation_environment,
    run_training_episode,
    run_full_evaluation,
    calculate_improvements,
    create_comparison_plot
)

def create_fast_sweep_config():
    """Create WandB sweep configuration optimized for speed."""

    sweep_config = {
        'method': 'bayes',
        'metric': {
            'name': 'eval/overall_improvement',
            'goal': 'maximize'
        },
        'parameters': {
            # Core PPO hyperparameters (focused ranges)
            'gamma': {
                'distribution': 'uniform',
                'min': 0.97,
                'max': 0.999
            },
            'lamb': {
                'distribution': 'uniform',
                'min': 0.92,
                'max': 0.98
            },
            'eps_clip': {
                'distribution': 'uniform',
                'min': 0.15,
                'max': 0.25
            },
            'K_epochs': {
                'values': [4, 5, 6, 8]
            },

            # Learning rates (focused ranges)
            'actor_lr': {
                'distribution': 'log_uniform_values',
                'min': 1e-4,
                'max': 5e-4
            },
            'critic_lr': {
                'distribution': 'log_uniform_values',
                'min': 5e-4,
                'max': 2e-3
            },

            # Network architecture (most impactful)
            'num_cells': {
                'values': [128, 256, 512]
            },
            'layer_num': {
                'values': [3, 4, 5]
            },

            # Buffer sizes (key for stability)
            'memory_size': {
                'values': [128, 256, 512]
            },
            'minibatch_size': {
                'values': [32, 64, 128]
            },

            # Loss coefficients (focused)
            'c1': {
                'distribution': 'uniform',
                'min': 0.8,
                'max': 1.5
            },
            'c2': {
                'distribution': 'log_uniform_values',
                'min': 0.005,
                'max': 0.02
            },

            # Training config (optimized for speed)
            'training_duration_hours': {
                'values': [1.5, 2.0]
            }
        }
    }

    return sweep_config

def fast_sweep_training_run():
    """Fast training run for hyperparameter sweep."""

    # Initialize wandb run
    run = wandb.init()
    config = wandb.config

    print(f"🚀 Fast sweep run starting...")
    print(f"   Config: gamma={config.gamma:.3f}, lr={config.actor_lr:.1e}, cells={config.num_cells}")

    # Optimized parameters for speed
    num_episodes = 30  # Reduced from 50
    eval_frequency = 15  # Less frequent evaluations
    training_periods = ["morning_peak", "afternoon_peak", "mid_afternoon"]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    try:
        # Load baseline data
        baseline_data, baseline_departures = load_real_baseline_data()

        # Create initial environment
        training_period = random.choice(training_periods)
        env = create_training_environment(training_period, config.training_duration_hours)

        # Create PPO agent with sweep hyperparameters
        agent = PPO(
            gamma=config.gamma,
            lamb=config.lamb,
            eps_clip=config.eps_clip,
            K_epochs=config.K_epochs,
            observation_space=env.observation_space,
            action_space=env.action_space,
            num_cells=config.num_cells,
            layer_num=config.layer_num,
            actor_lr=config.actor_lr,
            critic_lr=config.critic_lr,
            memory_size=config.memory_size,
            minibatch_size=config.minibatch_size,
            max_training_iter=200,
            cal_total_loss=True,
            c1=config.c1,
            c2=config.c2,
            early_stop=True,
            kl_threshold=0.15,  # Fixed for stability
            parameters_hardshare=True,
            max_grad_norm=0.5,  # Fixed for stability
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            use_wandb=False
        )

        # Training metrics
        best_overall_improvement = -float('inf')
        training_start_time = time.time()

        # Fast training loop
        for episode in range(1, num_episodes + 1):
            episode_start_time = time.time()

            # Random training period
            training_period = random.choice(training_periods)

            # Create new environment
            if episode > 1:
                env.close()
            env = create_training_environment(training_period, config.training_duration_hours)

            # Run training episode
            episode_reward, episode_info = run_training_episode(agent, env)
            episode_time = time.time() - episode_start_time

            # Log training metrics
            wandb.log({
                'episode': episode,
                'training/reward': episode_reward,
                'training/departures': episode_info.get('total_departures', 0),
                'training/episode_time': episode_time,
                'training/period': training_period
            })

            # Full evaluation (less frequent)
            if episode % eval_frequency == 0:
                print(f"🌅 Evaluation at episode {episode}")

                eval_results = run_full_evaluation(agent, baseline_data, baseline_departures, episode)

                # Calculate overall improvement
                overall_improvement = (
                    eval_results['variance_improvement_pct'] +
                    eval_results['peak_reduction_pct'] +
                    eval_results['std_improvement_pct']
                ) / 3

                # Track best
                if overall_improvement > best_overall_improvement:
                    best_overall_improvement = overall_improvement

                # Log evaluation results
                wandb.log({
                    'episode': episode,
                    'eval/variance_improvement_pct': eval_results['variance_improvement_pct'],
                    'eval/peak_reduction_pct': eval_results['peak_reduction_pct'],
                    'eval/std_improvement_pct': eval_results['std_improvement_pct'],
                    'eval/overall_improvement': overall_improvement,
                    'eval/best_overall_improvement': best_overall_improvement
                })

                print(f"   📊 Improvement: {overall_improvement:.2f}%")

        # Final metrics
        total_time = time.time() - training_start_time

        wandb.log({
            'final/total_time_minutes': total_time / 60,
            'final/best_improvement': best_overall_improvement,
            'final/episodes_completed': num_episodes
        })

        env.close()
        print(f"✅ Fast sweep completed: {best_overall_improvement:.2f}% in {total_time/60:.1f}min")

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        wandb.log({'error': str(e)})
        raise e

    finally:
        wandb.finish()

def start_fast_hyperparameter_sweep(sweep_count: int = 30):
    """Start the fast hyperparameter sweep."""

    print("🚀 FAST PPO HYPERPARAMETER SWEEP")
    print("=" * 60)
    print("⚡ Optimized for speed:")
    print("   - 30 episodes per run")
    print("   - Evaluation every 15 episodes")
    print("   - Focused hyperparameter ranges")
    print("   - ~1-2 hours per run (vs 5+ hours)")
    print("=" * 60)

    # Create sweep configuration
    sweep_config = create_fast_sweep_config()

    # Initialize sweep
    sweep_id = wandb.sweep(
        sweep_config,
        project="ppo-traffic-fast-sweep"
    )

    print(f"📊 Sweep ID: {sweep_id}")
    print(f"🔄 Running {sweep_count} fast runs")
    print("=" * 60)

    # Run sweep
    wandb.agent(sweep_id, fast_sweep_training_run, count=sweep_count)

    print("🎉 Fast hyperparameter sweep completed!")

def main():
    """Main function for fast hyperparameter sweep."""

    print("⚡ FAST PPO HYPERPARAMETER SWEEP")
    print("Choose sweep size:")
    print("1. Quick Test (10 runs, ~10-20 hours)")
    print("2. Standard Fast Sweep (30 runs, ~30-60 hours)")
    print("3. Comprehensive Fast Sweep (50 runs, ~50-100 hours)")

    choice = input("\nEnter your choice (1-3): ").strip()

    if choice == "1":
        start_fast_hyperparameter_sweep(sweep_count=10)
    elif choice == "2":
        start_fast_hyperparameter_sweep(sweep_count=30)
    elif choice == "3":
        start_fast_hyperparameter_sweep(sweep_count=50)
    else:
        print("❌ Invalid choice")

if __name__ == "__main__":
    main()