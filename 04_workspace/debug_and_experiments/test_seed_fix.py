#!/usr/bin/env python3
"""
Test Seed Fix - Comprehensive test to verify different seeds produce different results
"""

import torch
import numpy as np
from sumo_env import SumoEnv
from ppo_components.ppo_agent import PPO
from smart_training_with_full_evaluation import create_training_environment, create_full_evaluation_environment, run_training_episode

def test_seed_fix():
    """Test if different seeds actually produce different simulation results."""

    print("🔍 TESTING SEED FIX")
    print("=" * 40)

    # Create and train agent first
    env = create_training_environment("morning_peak", 2.0)
    agent = PPO(
        gamma=0.99, lamb=0.95, eps_clip=0.2, K_epochs=5,
        observation_space=env.observation_space,
        action_space=env.action_space,
        num_cells=256, layer_num=4,
        actor_lr=3e-4, critic_lr=1e-3,
        memory_size=128, minibatch_size=32,
        max_training_iter=200, cal_total_loss=True,
        c1=1.0, c2=0.01, early_stop=False,
        kl_threshold=0.15, parameters_hardshare=True,
        max_grad_norm=0.5,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        use_wandb=False
    )

    # Quick training
    print("🏋️ Quick training...")
    for episode in range(1, 5):
        if episode > 1:
            env.close()
        env = create_training_environment("morning_peak", 2.0)

        reward, info = run_training_episode(agent, env)
        if agent.memory.idx == 0:  # Agent updated
            print(f"   ✅ Agent trained after episode {episode}")
            break

    env.close()

    # Test different evaluation seeds with longer runs
    print("\n🎯 TESTING EVALUATION ENVIRONMENTS WITH DIFFERENT SEEDS")

    eval_results = []

    for run in range(3):
        print(f"\n   🌅 Evaluation Run {run+1}")

        # Create evaluation environment with different seed
        eval_env = create_full_evaluation_environment(run * 10)  # More spread out seeds

        obs, _ = eval_env.reset()
        total_reward = 0.0
        step_count = 0

        # Run for more steps to see divergence
        agent.actor_critic.eval()

        for step in range(20):  # Run 20 steps instead of just 1
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                action_tensor, _, _ = agent.actor_critic.act(obs_tensor)
                action = action_tensor.cpu().numpy().flatten()

            next_obs, reward, terminated, truncated, info = eval_env.step(action)

            total_reward += reward
            step_count += 1
            obs = next_obs

            if terminated or truncated:
                break

        agent.actor_critic.train()

        # Get final statistics
        episode_info = eval_env.get_episode_info()

        result = {
            'run': run + 1,
            'seed': 42 + run * 10 * 7,  # Match the seed calculation
            'steps': step_count,
            'total_reward': total_reward,
            'final_obs_sum': np.sum(obs),
            'total_departures': episode_info.get('total_departures', 0),
            'demand_variance': episode_info.get('demand_variance', 0)
        }

        eval_results.append(result)
        eval_env.close()

        print(f"      Seed: {result['seed']}")
        print(f"      Steps: {result['steps']}")
        print(f"      Total reward: {result['total_reward']:.6f}")
        print(f"      Final obs sum: {result['final_obs_sum']:.6f}")
        print(f"      Total departures: {result['total_departures']}")
        print(f"      Demand variance: {result['demand_variance']:.6f}")

    # Compare results
    print("\n📊 COMPARISON ANALYSIS:")

    # Check rewards
    rewards = [r['total_reward'] for r in eval_results]
    if len(set([f"{r:.6f}" for r in rewards])) > 1:
        print("   ✅ Different rewards - environments are producing different results!")
        for i, r in enumerate(eval_results):
            print(f"      Run {i+1}: {r['total_reward']:.6f}")
    else:
        print("   ❌ Identical rewards - still deterministic")
        print(f"      All runs: {rewards[0]:.6f}")

    # Check departures
    departures = [r['total_departures'] for r in eval_results]
    if len(set(departures)) > 1:
        print("   ✅ Different departure counts - traffic patterns vary!")
        for i, r in enumerate(eval_results):
            print(f"      Run {i+1}: {r['total_departures']} departures")
    else:
        print("   ❌ Identical departure counts - traffic still deterministic")
        print(f"      All runs: {departures[0]} departures")

    # Check variance
    variances = [r['demand_variance'] for r in eval_results]
    if len(set([f"{v:.6f}" for v in variances])) > 1:
        print("   ✅ Different demand variances - demand patterns vary!")
        for i, r in enumerate(eval_results):
            print(f"      Run {i+1}: {r['demand_variance']:.6f}")
    else:
        print("   ❌ Identical demand variances - demand still deterministic")
        print(f"      All runs: {variances[0]:.6f}")

    # Overall assessment
    different_rewards = len(set([f"{r:.6f}" for r in rewards])) > 1
    different_departures = len(set(departures)) > 1
    different_variances = len(set([f"{v:.6f}" for v in variances])) > 1

    if different_rewards or different_departures or different_variances:
        print("\n🎉 SUCCESS! Seed fix is working - environments produce different results!")
        print("   Your training should now show varying evaluation results as the agent learns.")
    else:
        print("\n❌ ISSUE PERSISTS! Environments still deterministic despite different seeds.")
        print("   There might be another source of determinism in SUMO configuration.")

    print("\n" + "=" * 40)
    print("🎯 SEED FIX TEST COMPLETE")
    print("=" * 40)

if __name__ == "__main__":
    test_seed_fix()