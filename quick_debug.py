#!/usr/bin/env python3
"""
Minimal SUMO environment test - should complete in under 1 minute
"""

import time
import os
from sumo_env import SumoEnv

def main():
    workspace_root = os.getcwd()
    sumo_cfg_file_path = os.path.join(
        workspace_root, "ITSC2020_CAV_impact", "workspace", "M50_simulation.sumo.cfg"
    )

    if not os.path.exists(sumo_cfg_file_path):
        print(f"Error: SUMO config not found")
        return

    print("🚀 Testing SUMO environment performance...")

    # Minimal test configuration
    env = SumoEnv(
        sumo_cfg_file=sumo_cfg_file_path,
        sumo_gui=False,
        sim_max_steps=50,  # Very short episodes
        time_slot_duration=25,  # 2 slots
        driver_flexibility_prob=0.05,
        max_toll_value=2.0,
        seed=42,
        verbose=False,
        performance_mode=True,
    )

    print(f"Action space: {env.action_space.shape}")
    print(f"Observation space: {env.observation_space.shape}")

    start_time = time.time()

    # Test 3 quick episodes
    for episode in range(3):
        episode_start = time.time()

        obs, info = env.reset()
        action = [1.0] * env.action_space.shape[0]  # Simple action

        step_count = 0
        done = False

        while not done and step_count < 50:
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step_count += 1

        episode_time = time.time() - episode_start
        speed = step_count / episode_time if episode_time > 0 else 0

        print(f"Episode {episode + 1}: {step_count} steps, {episode_time:.1f}s, {speed:.1f} steps/s, reward: {reward:.2f}")

    env.close()

    total_time = time.time() - start_time
    print(f"\n✅ Test completed in {total_time:.1f}s")

    if total_time < 30:
        print("🎉 Great! Environment is fast. You can now run PPO training.")
        print("Next: python ppo_sumo.py --debug")
    else:
        print("⚠️  Environment still slow. Check SUMO installation.")

if __name__ == "__main__":
    main()