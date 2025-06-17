#!/usr/bin/env python3
"""
Investigate Learning

Check if the agent is actually learning by monitoring:
1. Policy parameter changes
2. Action distribution changes
3. Value function changes
"""

import torch
import numpy as np
from sumo_env import SumoEnv
from ppo_components.ppo_agent import PPO
from smart_training_with_full_evaluation import create_training_environment, run_training_episode

def investigate_learning():
    """Investigate if the agent is actually learning."""

    print("🔍 INVESTIGATING AGENT LEARNING")
    print("=" * 50)

    # Create environment and agent
    env = create_training_environment("morning_peak", 2.0)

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

    # Get a test observation
    test_obs, _ = env.reset()

    # Store initial parameters
    initial_params = {}
    for name, param in agent.actor_critic.named_parameters():
        initial_params[name] = param.clone().detach()

    # Get initial action distribution
    with torch.no_grad():
        obs_tensor = torch.FloatTensor(test_obs).unsqueeze(0)
        initial_action, _, initial_value = agent.actor_critic.act(obs_tensor)
        initial_action = initial_action.cpu().numpy().flatten()

    print(f"🎯 Initial action sample: {initial_action[:5]}")
    print(f"💰 Initial value estimate: {initial_value.item():.6f}")

    # Run several training episodes
    for episode in range(1, 6):
        print(f"\n📈 Episode {episode}")

        # Create fresh environment
        if episode > 1:
            env.close()
        env = create_training_environment("morning_peak", 2.0)

        # Run training episode
        reward, info = run_training_episode(agent, env)

        print(f"   Reward: {reward:.3f}, Steps: {info['step_count']}")
        print(f"   Buffer idx: {agent.memory.idx}")

        # Check if agent updated
        if agent.memory.idx == 0:  # Buffer was cleared = agent updated
            print("   ✅ Agent updated this episode")

            # Check parameter changes
            total_change = 0
            for name, param in agent.actor_critic.named_parameters():
                change = torch.abs(param - initial_params[name]).sum().item()
                total_change += change

            print(f"   📊 Total parameter change: {total_change:.6f}")

            # Check action changes
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(test_obs).unsqueeze(0)
                new_action, _, new_value = agent.actor_critic.act(obs_tensor)
                new_action = new_action.cpu().numpy().flatten()

            action_diff = np.abs(new_action - initial_action).mean()
            value_diff = abs(new_value.item() - initial_value.item())

            print(f"   🎯 Action change: {action_diff:.6f}")
            print(f"   💰 Value change: {value_diff:.6f}")

            if total_change > 1e-6:
                print("   ✅ Parameters changed - learning detected!")
            else:
                print("   ❌ Parameters unchanged - no learning!")

            if action_diff > 1e-6:
                print("   ✅ Actions changed - policy evolved!")
            else:
                print("   ❌ Actions unchanged - policy static!")
        else:
            print("   ⏸️ Agent did not update this episode")

    env.close()

    print("\n" + "=" * 50)
    print("🎯 LEARNING INVESTIGATION COMPLETE")
    print("=" * 50)

if __name__ == "__main__":
    investigate_learning()