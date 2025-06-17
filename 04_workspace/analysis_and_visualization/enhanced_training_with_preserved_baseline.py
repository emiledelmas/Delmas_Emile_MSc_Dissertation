#!/usr/bin/env python3
"""
Enhanced training system that uses preserved baseline for efficiency.
This script loads the baseline from baseline_24h_merged.json and focuses on training.
"""

import os
import sys
import json
import torch
import numpy as np
import wandb
from datetime import datetime
from pathlib import Path

# Import components
from sumo_env import SUMOEnvironment
from scaled_training_system import PPOAgent, train_ppo, save_model
from evaluate_dynamic_pricing import load_baseline_data, run_dynamic_pricing_simulation, calculate_improvements, create_comparison_plots

def setup_wandb(config, baseline_info):
    """Initialize wandb with baseline information."""

    # Add baseline info to config
    config.update({
        'baseline_vehicles': baseline_info['total_departures'],
        'baseline_peak_hour': baseline_info['peak_hour'],
        'baseline_variance': baseline_info['demand_variance'],
        'uses_preserved_baseline': True
    })

    run = wandb.init(
        project="dynamic-pricing-rl",
        config=config,
        name=f"enhanced_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )

    # Log baseline as artifact
    baseline_artifact = wandb.Artifact('baseline_24h', type='dataset')
    baseline_artifact.add_file('baseline_24h_merged.json')
    baseline_artifact.add_file('baseline_24h_merged.png')
    run.log_artifact(baseline_artifact)

    return run

def enhanced_training_loop(agent, env, baseline_data, config):
    """Enhanced training loop with preserved baseline evaluation."""

    print("🚀 Starting enhanced training with preserved baseline...")

    baseline_departures = np.array(baseline_data['departures_per_slot'])
    best_improvement = -float('inf')
    best_model = None

    for episode in range(config['num_episodes']):
        # Training step
        episode_rewards, episode_info = train_ppo(agent, env, config)

        avg_reward = np.mean(episode_rewards)
        print(f"Episode {episode + 1}: Avg reward = {avg_reward:.3f}")

        # Evaluate against baseline every N episodes
        if episode % config['eval_frequency'] == 0:
            print(f"📊 Evaluating episode {episode + 1} against baseline...")

            # Run evaluation
            dynamic_data = run_dynamic_pricing_simulation(
                agent.policy_net, env,
                num_episodes=3,
                episode_length=config['max_steps']
            )

            # Calculate improvements
            dynamic_departures = np.array(dynamic_data['departures_per_slot'])
            improvements = calculate_improvements(baseline_departures, dynamic_departures)

            # Log to wandb
            wandb.log({
                'episode': episode + 1,
                'avg_reward': avg_reward,
                'variance_improvement_pct': improvements['variance_improvement_pct'],
                'peak_reduction_pct': improvements['peak_reduction_pct'],
                'std_improvement_pct': improvements['std_improvement_pct'],
                'cv_improvement_pct': improvements['cv_improvement_pct'],
                'total_departures': dynamic_data['total_departures'],
                'baseline_variance': improvements['baseline_variance'],
                'dynamic_variance': improvements['dynamic_variance']
            })

            # Save best model based on overall improvement
            overall_improvement = (
                improvements['variance_improvement_pct'] +
                improvements['peak_reduction_pct'] +
                improvements['std_improvement_pct']
            ) / 3

            if overall_improvement > best_improvement:
                best_improvement = overall_improvement
                best_model = agent.policy_net.state_dict().copy()

                # Save checkpoint
                model_path = f"best_model_episode_{episode + 1}.pt"
                save_model(agent.policy_net, model_path)

                print(f"🎯 New best model! Overall improvement: {overall_improvement:.2f}%")

                # Create and log comparison plot
                plot_path = f"comparison_episode_{episode + 1}.png"
                create_comparison_plots(baseline_data, dynamic_data, improvements, plot_path)
                wandb.log({"comparison_plot": wandb.Image(plot_path)})

    return best_model, best_improvement

def main():
    # Configuration
    config = {
        'num_episodes': 50,
        'max_steps': 96,  # 24 hours in 15-min slots
        'eval_frequency': 5,  # Evaluate every 5 episodes
        'learning_rate': 3e-4,
        'batch_size': 64,
        'gamma': 0.99,
        'gae_lambda': 0.95,
        'clip_epsilon': 0.2,
        'entropy_coef': 0.01,
        'value_coef': 0.5,
        'max_grad_norm': 0.5,
        'ppo_epochs': 4,
        'mini_batch_size': 16
    }

    print("🏗️ Enhanced Training with Preserved Baseline")
    print("=" * 50)

    # Step 1: Load preserved baseline
    baseline_data, baseline_departures = load_baseline_data("baseline_24h_merged.json")

    # Step 2: Setup wandb
    wandb_run = setup_wandb(config, baseline_data)

    # Step 3: Initialize environment
    print("🏗️ Initializing SUMO environment...")
    env = SUMOEnvironment(
        config_file="ITS/workspace/M50_simulation.sumo.cfg",
        toll_edge_ids=["106130759", "360361373", "48290550", "4414080#0", "4402297"],
        max_steps=config['max_steps'],
        gui=False
    )

    # Step 4: Initialize PPO agent
    print("🧠 Initializing PPO agent...")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=config['learning_rate'],
        gamma=config['gamma'],
        gae_lambda=config['gae_lambda'],
        clip_epsilon=config['clip_epsilon'],
        entropy_coef=config['entropy_coef'],
        value_coef=config['value_coef']
    )

    # Step 5: Enhanced training
    best_model, best_improvement = enhanced_training_loop(agent, env, baseline_data, config)

    # Step 6: Final evaluation and save
    print("🎯 Final evaluation...")

    # Restore best model
    if best_model is not None:
        agent.policy_net.load_state_dict(best_model)

    # Final evaluation
    final_dynamic_data = run_dynamic_pricing_simulation(
        agent.policy_net, env,
        num_episodes=5,  # More episodes for final eval
        episode_length=config['max_steps']
    )

    final_improvements = calculate_improvements(
        baseline_departures,
        np.array(final_dynamic_data['departures_per_slot'])
    )

    # Final plot
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_plot = f"final_dynamic_pricing_evaluation_{timestamp}.png"
    create_comparison_plots(baseline_data, final_dynamic_data, final_improvements, final_plot)

    # Save final model
    final_model_path = f"final_enhanced_model_{timestamp}.pt"
    save_model(agent.policy_net, final_model_path)

    # Log final results
    wandb.log({
        'final_variance_improvement_pct': final_improvements['variance_improvement_pct'],
        'final_peak_reduction_pct': final_improvements['peak_reduction_pct'],
        'final_std_improvement_pct': final_improvements['std_improvement_pct'],
        'final_overall_improvement': best_improvement,
        'final_comparison_plot': wandb.Image(final_plot)
    })

    print("\n" + "=" * 60)
    print("✅ ENHANCED TRAINING COMPLETE!")
    print(f"   📊 Best overall improvement: {best_improvement:.2f}%")
    print(f"   🎯 Final variance improvement: {final_improvements['variance_improvement_pct']:.1f}%")
    print(f"   📉 Final peak reduction: {final_improvements['peak_reduction_pct']:.1f}%")
    print(f"   🧠 Final model: {final_model_path}")
    print(f"   🖼️ Final plot: {final_plot}")
    print("=" * 60)

    wandb.finish()
    return 0

if __name__ == "__main__":
    sys.exit(main())