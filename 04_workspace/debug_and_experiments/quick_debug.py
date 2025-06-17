#!/usr/bin/env python3
"""
Quick Debug - Focus on the core issue

Check if the problem is:
1. Agent not actually changing behavior
2. Evaluation environment determinism
3. Same random seed being used
"""

import torch
import numpy as np
from sumo_env import SumoEnv
from ppo_components.ppo_agent import PPO
from smart_training_with_full_evaluation import create_training_environment, run_training_episode

def quick_debug():
    """Quick debug to identify the core issue."""

    print("🔍 QUICK DEBUG - AGENT BEHAVIOR")
    print("=" * 40)

    # Create agent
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

    # Get test observation
    test_obs, _ = env.reset()

    print("🎯 TESTING AGENT BEHAVIOR CHANGES")

    # Test 1: Check if agent gives same actions before training
    print("\n1️⃣ Testing action consistency (before training):")
    actions_before = []
    for i in range(3):
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(test_obs).unsqueeze(0)
            action_tensor, _, _ = agent.actor_critic.act(obs_tensor)
            action = action_tensor.cpu().numpy().flatten()
            actions_before.append(action[:3])  # First 3 elements
            print(f"   Run {i+1}: [{action[0]:.4f}, {action[1]:.4f}, {action[2]:.4f}]")

    # Check if actions are identical (deterministic)
    if np.allclose(actions_before[0], actions_before[1], atol=1e-6) and \
       np.allclose(actions_before[1], actions_before[2], atol=1e-6):
        print("   ✅ Agent is deterministic (expected)")
    else:
        print("   ⚠️ Agent has randomness")

    # Train agent
    print("\n🏋️ TRAINING AGENT...")
    for episode in range(1, 5):
        if episode > 1:
            env.close()
        env = create_training_environment("morning_peak", 2.0)

        reward, info = run_training_episode(agent, env)
        print(f"   Episode {episode}: Buffer idx={agent.memory.idx}")

        if agent.memory.idx == 0:  # Agent updated
            print(f"   ✅ Agent updated after episode {episode}")
            break

    # Test 2: Check if agent gives different actions after training
    print("\n2️⃣ Testing action changes (after training):")
    actions_after = []
    for i in range(3):
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(test_obs).unsqueeze(0)
            action_tensor, _, _ = agent.actor_critic.act(obs_tensor)
            action = action_tensor.cpu().numpy().flatten()
            actions_after.append(action[:3])
            print(f"   Run {i+1}: [{action[0]:.4f}, {action[1]:.4f}, {action[2]:.4f}]")

    # Compare before vs after
    print("\n📊 COMPARISON:")
    action_diff = np.abs(np.array(actions_after[0]) - np.array(actions_before[0]))
    print(f"   Action differences: [{action_diff[0]:.4f}, {action_diff[1]:.4f}, {action_diff[2]:.4f}]")

    if np.max(action_diff) > 1e-4:
        print("   ✅ Agent behavior changed significantly!")
    else:
        print("   ❌ Agent behavior barely changed!")

    # Test 3: Check evaluation environment determinism
    print("\n3️⃣ Testing evaluation environment:")

    # Check if SUMO has fixed seed
    print("   Checking SUMO randomness...")

    from smart_training_with_full_evaluation import create_full_evaluation_environment

    # Quick test - just check initial state
    eval_results = []
    for run in range(3):
        eval_env = create_full_evaluation_environment(run)  # Different seed per run
        obs, _ = eval_env.reset()

        # Take one step
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action_tensor, _, _ = agent.actor_critic.act(obs_tensor)
            action = action_tensor.cpu().numpy().flatten()

        next_obs, reward, _, _, _ = eval_env.step(action)

        eval_results.append({
            'obs_sum': np.sum(obs),
            'reward': reward,
            'next_obs_sum': np.sum(next_obs)
        })

        eval_env.close()
        print(f"   Run {run+1}: obs_sum={eval_results[-1]['obs_sum']:.3f}, reward={eval_results[-1]['reward']:.3f}")

    # Check determinism
    obs_sums = [r['obs_sum'] for r in eval_results]
    rewards = [r['reward'] for r in eval_results]

    if np.allclose(obs_sums, obs_sums[0], atol=1e-6) and np.allclose(rewards, rewards[0], atol=1e-6):
        print("   ❌ EVALUATION ENVIRONMENT IS DETERMINISTIC!")
        print("   🔍 This explains identical results!")
        print("   💡 SUMO might have a fixed seed")
    else:
        print("   ✅ Evaluation environment has randomness")

    env.close()

    print("\n" + "=" * 40)
    print("🎯 QUICK DEBUG COMPLETE")
    print("=" * 40)

if __name__ == "__main__":
    quick_debug()