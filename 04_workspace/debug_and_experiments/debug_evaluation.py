#!/usr/bin/env python3
"""
Debug Evaluation

Check why evaluation results are identical despite agent learning.
Possible issues:
1. Evaluation environment not using trained agent properly
2. Agent not in correct mode during evaluation
3. Deterministic behavior in evaluation
4. Baseline comparison issue
"""

import torch
import numpy as np
from sumo_env import SumoEnv
from ppo_components.ppo_agent import PPO
from smart_training_with_full_evaluation import (
    create_training_environment,
    create_full_evaluation_environment,
    run_training_episode,
    load_real_baseline_data,
    calculate_improvements
)

def debug_evaluation():
    """Debug evaluation to find why results are identical."""

    print("🔍 DEBUGGING EVALUATION RESULTS")
    print("=" * 50)

    # Load baseline data
    baseline_data, baseline_departures = load_real_baseline_data()
    print(f"📊 Baseline total vehicles: {baseline_data['total_departures']:,}")

    # Create agent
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

    # Store initial parameters for comparison
    initial_params = {}
    for name, param in agent.actor_critic.named_parameters():
        initial_params[name] = param.clone().detach()

    print("\n🎯 RUNNING INITIAL EVALUATION (untrained agent)")
    eval_results_initial = run_evaluation_debug(agent, baseline_data, baseline_departures, "initial")

    # Train agent for a few episodes
    print("\n🏋️ TRAINING AGENT...")
    for episode in range(1, 5):
        if episode > 1:
            env.close()
        env = create_training_environment("morning_peak", 2.0)

        reward, info = run_training_episode(agent, env)
        print(f"   Episode {episode}: Reward={reward:.3f}, Buffer idx={agent.memory.idx}")

        if agent.memory.idx == 0:  # Agent updated
            print(f"   ✅ Agent updated after episode {episode}")
            break

    # Check parameter changes
    total_change = 0
    for name, param in agent.actor_critic.named_parameters():
        change = torch.abs(param - initial_params[name]).sum().item()
        total_change += change

    print(f"   📊 Total parameter change: {total_change:.6f}")

    print("\n🎯 RUNNING POST-TRAINING EVALUATION (trained agent)")
    eval_results_trained = run_evaluation_debug(agent, baseline_data, baseline_departures, "trained")

    # Compare results
    print("\n📊 COMPARISON:")
    print(f"   Initial variance improvement: {eval_results_initial['variance_improvement_pct']:.3f}%")
    print(f"   Trained variance improvement: {eval_results_trained['variance_improvement_pct']:.3f}%")
    print(f"   Difference: {eval_results_trained['variance_improvement_pct'] - eval_results_initial['variance_improvement_pct']:.6f}%")

    print(f"   Initial total vehicles: {eval_results_initial['total_departures']:,}")
    print(f"   Trained total vehicles: {eval_results_trained['total_departures']:,}")
    print(f"   Difference: {eval_results_trained['total_departures'] - eval_results_initial['total_departures']:,}")

    # Check if departures are identical
    initial_deps = np.array(eval_results_initial['agent_departures'])
    trained_deps = np.array(eval_results_trained['agent_departures'])

    if np.allclose(initial_deps, trained_deps, atol=1e-6):
        print("   ❌ IDENTICAL DEPARTURES - Agent behavior unchanged in evaluation!")
        print("   🔍 Investigating evaluation environment...")

        # Debug evaluation environment
        debug_evaluation_environment(agent)
    else:
        print("   ✅ Different departures - Agent behavior changed!")
        max_diff = np.max(np.abs(trained_deps - initial_deps))
        print(f"   📈 Max departure difference: {max_diff:.1f} vehicles")

    env.close()

def run_evaluation_debug(agent, baseline_data, baseline_departures, label):
    """Run evaluation with debug info."""

    print(f"   🌅 Running {label} evaluation...")

    # Create evaluation environment
    eval_env = create_full_evaluation_environment()

    # Run evaluation
    obs, _ = eval_env.reset()
    total_reward = 0.0
    done = False
    step_count = 0

    # Store some actions for debugging
    actions_sample = []

    agent.actor_critic.eval()  # Evaluation mode

    while not done:
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action_tensor, _, _ = agent.actor_critic.act(obs_tensor)
            action = action_tensor.cpu().numpy().flatten()

        # Store first few actions
        if step_count < 5:
            actions_sample.append(action.copy())

        next_obs, reward, terminated, truncated, info = eval_env.step(action)
        done = terminated or truncated

        total_reward += reward
        step_count += 1
        obs = next_obs

    agent.actor_critic.train()  # Back to training mode

    # Extract departure data
    agent_departures = np.zeros(96)
    if hasattr(eval_env, 'departed_vehicles_log') and eval_env.departed_vehicles_log:
        for time_sec, departures, slot_idx in eval_env.departed_vehicles_log:
            if 0 <= slot_idx < 96:
                agent_departures[slot_idx] += departures

    # Calculate improvements
    improvements = calculate_improvements(baseline_departures, agent_departures)

    print(f"   📊 {label.capitalize()} results:")
    print(f"      Steps: {step_count}")
    print(f"      Total reward: {total_reward:.3f}")
    print(f"      Total vehicles: {np.sum(agent_departures):,.0f}")
    print(f"      Variance improvement: {improvements['variance_improvement_pct']:.3f}%")
    print(f"      Sample actions: {[f'{a[0]:.3f}' for a in actions_sample[:3]]}")

    eval_env.close()

    return {
        'agent_departures': agent_departures.tolist(),
        'total_departures': int(np.sum(agent_departures)),
        'total_reward': total_reward,
        'step_count': step_count,
        'actions_sample': actions_sample,
        **improvements
    }

def debug_evaluation_environment(agent):
    """Debug the evaluation environment setup."""

    print("\n🔍 DEBUGGING EVALUATION ENVIRONMENT")

    # Test if evaluation environment is deterministic
    print("   Testing evaluation environment determinism...")

    results = []
    for run in range(3):
        eval_env = create_full_evaluation_environment()
        obs, _ = eval_env.reset()

        # Take same first action
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action_tensor, _, _ = agent.actor_critic.act(obs_tensor)
            action = action_tensor.cpu().numpy().flatten()

        next_obs, reward, _, _, _ = eval_env.step(action)

        results.append({
            'initial_obs_sum': np.sum(obs),
            'action_sum': np.sum(action),
            'next_obs_sum': np.sum(next_obs),
            'reward': reward
        })

        eval_env.close()

    # Check if results are identical
    if all(np.allclose([r['initial_obs_sum'] for r in results], results[0]['initial_obs_sum'], atol=1e-6) and
           np.allclose([r['action_sum'] for r in results], results[0]['action_sum'], atol=1e-6) and
           np.allclose([r['next_obs_sum'] for r in results], results[0]['next_obs_sum'], atol=1e-6) and
           np.allclose([r['reward'] for r in results], results[0]['reward'], atol=1e-6) for r in results):
        print("   ❌ EVALUATION ENVIRONMENT IS DETERMINISTIC!")
        print("   🔍 This could explain identical results")
        print("   💡 Check if SUMO seed is fixed or if environment has randomness")
    else:
        print("   ✅ Evaluation environment has randomness")
        for i, r in enumerate(results):
            print(f"      Run {i+1}: obs_sum={r['initial_obs_sum']:.3f}, action_sum={r['action_sum']:.3f}, reward={r['reward']:.3f}")

if __name__ == "__main__":
    debug_evaluation()