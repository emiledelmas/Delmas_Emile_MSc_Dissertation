#!/usr/bin/env python3
"""
PPO Hyperparameter Sweep with WandB

This system runs hyperparameter sweeps for the PPO agent using the smart training
system with full evaluation. It explores key PPO hyperparameters to find optimal
configurations for traffic control.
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

def create_sweep_config():
    """Create WandB sweep configuration for PPO hyperparameters."""

    sweep_config = {
        'method': 'bayes',  # Bayesian optimization for efficient search
        'metric': {
            'name': 'eval/overall_improvement',
            'goal': 'maximize'
        },
        'parameters': {
            # Core PPO hyperparameters
            'gamma': {
                'distribution': 'uniform',
                'min': 0.95,
                'max': 0.999
            },
            'lamb': {  # GAE lambda
                'distribution': 'uniform',
                'min': 0.9,
                'max': 0.98
            },
            'eps_clip': {
                'distribution': 'uniform',
                'min': 0.1,
                'max': 0.3
            },
            'K_epochs': {
                'values': [3, 4, 5, 6, 8, 10]
            },

            # Learning rates
            'actor_lr': {
                'distribution': 'log_uniform_values',
                'min': 1e-5,
                'max': 1e-3
            },
            'critic_lr': {
                'distribution': 'log_uniform_values',
                'min': 1e-5,
                'max': 5e-3
            },

            # Network architecture
            'num_cells': {
                'values': [128, 256, 512]
            },
            'layer_num': {
                'values': [3, 4, 5]
            },

            # Buffer and batch sizes
            'memory_size': {
                'values': [64, 128, 256, 512]
            },
            'minibatch_size': {
                'values': [16, 32, 64, 128]
            },

            # Loss coefficients
            'c1': {  # Value loss coefficient
                'distribution': 'uniform',
                'min': 0.5,
                'max': 2.0
            },
            'c2': {  # Entropy loss coefficient
                'distribution': 'log_uniform_values',
                'min': 0.001,
                'max': 0.1
            },

            # Gradient clipping
            'max_grad_norm': {
                'distribution': 'uniform',
                'min': 0.3,
                'max': 1.0
            },

            # KL divergence threshold for early stopping
            'kl_threshold': {
                'distribution': 'uniform',
                'min': 0.01,
                'max': 0.2
            },

            # Training configuration
            'training_duration_hours': {
                'values': [1.5, 2.0, 2.5, 3.0]
            },
            'eval_frequency': {
                'values': [5, 8, 10, 12, 15]
            }
        }
    }

    return sweep_config

def sweep_training_run():
    """Single training run for the sweep."""

    # Initialize wandb run
    run = wandb.init()
    config = wandb.config

    print(f"🔄 Starting sweep run with config:")
    for key, value in config.items():
        print(f"   {key}: {value}")

    # Fixed training parameters
    num_episodes = 50  # Shorter runs for sweep efficiency
    training_periods = ["morning_peak", "afternoon_peak", "mid_afternoon"]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    try:
        # Load real baseline data
        baseline_data, baseline_departures = load_real_baseline_data()

        # Create initial training environment
        training_period = random.choice(training_periods)
        env = create_training_environment(training_period, config.training_duration_hours)

        # Create PPO agent with sweep hyperparameters
        print("🤖 Creating PPO agent with sweep hyperparameters...")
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
            kl_threshold=config.kl_threshold,
            parameters_hardshare=True,
            max_grad_norm=config.max_grad_norm,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            use_wandb=False  # Disable internal wandb to avoid conflicts
        )

        print(f"🔧 Device: {agent.device}")

        # Training metrics tracking
        best_overall_improvement = -float('inf')
        training_start_time = time.time()

        # Training loop
        for episode in range(1, num_episodes + 1):
            episode_start_time = time.time()

            # Randomly select training period
            training_period = random.choice(training_periods)

            # Create new environment for this episode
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
                'training/variance': episode_info.get('demand_variance', 0),
                'training/period': training_period,
                'training/episode_time': episode_time,
                'training/avg_reward_per_step': episode_info.get('avg_reward_per_step', 0)
            })

            # Full evaluation every N episodes
            if episode % config.eval_frequency == 0:
                print(f"🌅 Full evaluation at episode {episode}")

                eval_results = run_full_evaluation(agent, baseline_data, baseline_departures, episode)

                # Calculate overall improvement score
                overall_improvement = (
                    eval_results['variance_improvement_pct'] +
                    eval_results['peak_reduction_pct'] +
                    eval_results['std_improvement_pct']
                ) / 3

                # Track best improvement
                if overall_improvement > best_overall_improvement:
                    best_overall_improvement = overall_improvement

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
                    'eval/best_overall_improvement': best_overall_improvement
                })

                print(f"   📊 Overall improvement: {overall_improvement:.2f}%")

        # Final metrics
        total_training_time = time.time() - training_start_time

        wandb.log({
            'final/total_training_time_minutes': total_training_time / 60,
            'final/best_overall_improvement': best_overall_improvement,
            'final/episodes_completed': num_episodes,
            'final/evaluations_completed': num_episodes // config.eval_frequency
        })

        env.close()

        print(f"✅ Sweep run completed. Best improvement: {best_overall_improvement:.2f}%")

    except Exception as e:
        print(f"❌ Error in sweep run: {str(e)}")
        wandb.log({'error': str(e)})
        raise e

    finally:
        wandb.finish()

def start_hyperparameter_sweep(sweep_count: int = 50):
    """Start the hyperparameter sweep."""

    print("🚀 STARTING PPO HYPERPARAMETER SWEEP")
    print("=" * 60)

    # Create sweep configuration
    sweep_config = create_sweep_config()

    # Initialize sweep
    sweep_id = wandb.sweep(
        sweep_config,
        project="ppo-traffic-hyperparameter-sweep"
    )

    print(f"📊 Sweep ID: {sweep_id}")
    print(f"🔄 Running {sweep_count} sweep runs")
    print(f"🎯 Optimizing: {sweep_config['metric']['name']}")
    print("=" * 60)

    # Run sweep
    wandb.agent(sweep_id, sweep_training_run, count=sweep_count)

    print("🎉 Hyperparameter sweep completed!")
    print(f"📈 Check results at: https://wandb.ai/your-username/ppo-traffic-hyperparameter-sweep/sweeps/{sweep_id}")

def analyze_sweep_results(sweep_id: str):
    """Analyze and display the best hyperparameters from a completed sweep."""

    print(f"📊 ANALYZING SWEEP RESULTS: {sweep_id}")
    print("=" * 60)

    # This would typically use wandb API to fetch results
    # For now, provide instructions for manual analysis
    print("To analyze your sweep results:")
    print("1. Go to your WandB project: ppo-traffic-hyperparameter-sweep")
    print(f"2. Navigate to sweep: {sweep_id}")
    print("3. Sort runs by 'eval/overall_improvement' (descending)")
    print("4. Check the 'Parallel coordinates plot' for parameter relationships")
    print("5. Use 'Parameter importance' to see which hyperparameters matter most")
    print("\nKey metrics to look for:")
    print("- eval/overall_improvement (primary metric)")
    print("- eval/variance_improvement_pct")
    print("- eval/peak_reduction_pct")
    print("- final/best_overall_improvement")

def create_optimized_config_from_sweep(best_params: Dict):
    """Create an optimized configuration file from the best sweep parameters."""

    config = {
        "ppo_hyperparameters": best_params,
        "training_config": {
            "num_episodes": 200,  # Longer training with optimized params
            "eval_frequency": best_params.get("eval_frequency", 10),
            "training_duration_hours": best_params.get("training_duration_hours", 2.0),
            "training_periods": ["morning_peak", "afternoon_peak", "mid_afternoon"]
        },
        "experiment_info": {
            "created_from_sweep": True,
            "creation_date": datetime.now().isoformat(),
            "description": "Optimized configuration from hyperparameter sweep"
        }
    }

    config_file = f"optimized_ppo_config_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)

    print(f"💾 Optimized configuration saved to: {config_file}")
    return config_file

def main():
    """Main function for hyperparameter sweep."""

    print("🧠 PPO HYPERPARAMETER SWEEP")
    print("Choose sweep configuration:")
    print("1. Quick Sweep (20 runs)")
    print("2. Standard Sweep (50 runs)")
    print("3. Comprehensive Sweep (100 runs)")
    print("4. Analyze existing sweep")
    print("5. Create config from best parameters")

    choice = input("\nEnter your choice (1-5): ").strip()

    if choice == "1":
        start_hyperparameter_sweep(sweep_count=20)
    elif choice == "2":
        start_hyperparameter_sweep(sweep_count=50)
    elif choice == "3":
        start_hyperparameter_sweep(sweep_count=100)
    elif choice == "4":
        sweep_id = input("Enter sweep ID: ").strip()
        analyze_sweep_results(sweep_id)
    elif choice == "5":
        print("Enter the best parameters from your sweep (as JSON):")
        print("Example: {'gamma': 0.99, 'lamb': 0.95, 'eps_clip': 0.2, ...}")
        params_str = input("Parameters: ").strip()
        try:
            best_params = json.loads(params_str)
            create_optimized_config_from_sweep(best_params)
        except json.JSONDecodeError:
            print("❌ Invalid JSON format")
    else:
        print("❌ Invalid choice")

if __name__ == "__main__":
    main()