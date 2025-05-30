#!/usr/bin/env python3
"""
Quick MORL Test - Verify the reward function works correctly
"""

import sys
import os
sys.path.append(os.getcwd())

import numpy as np
from sumo_env import SumoEnv

def test_morl_reward_function():
    """Test the MORL reward function directly."""

    print("🧪 Quick MORL Reward Function Test")
    print("=" * 50)

    # Find SUMO configuration file
    workspace_root = os.getcwd()
    sumo_cfg_file_path = os.path.join(
        workspace_root, "ITSC2020_CAV_impact", "workspace", "M50_simulation.sumo.cfg"
    )

    if not os.path.exists(sumo_cfg_file_path):
        print(f"❌ SUMO config file not found at '{sumo_cfg_file_path}'.")
        return

    print(f"✅ Found SUMO config: {sumo_cfg_file_path}")

    # Test different MORL configurations
    configs = [
        {"name": "Pure Traffic Smoothing", "alpha": 1.0, "beta": 0.0, "gamma": 0.0},
        {"name": "Balanced MORL", "alpha": 1.0, "beta": 0.05, "gamma": 0.01},
        {"name": "Revenue Focus", "alpha": 0.5, "beta": 0.1, "gamma": 0.01},
    ]

    for config in configs:
        print(f"\n🎯 Testing: {config['name']}")
        print(f"   Parameters: α={config['alpha']}, β={config['beta']}, γ={config['gamma']}")

        try:
            # Create environment
            env = SumoEnv(
                sumo_cfg_file=sumo_cfg_file_path,
                sumo_gui=False,
                sim_max_steps=900,  # 15 minutes for quick test
                time_slot_duration=300,
                driver_flexibility_prob=0.2,
                max_toll_value=10.0,
                seed=42,
                alpha=config['alpha'],
                beta=config['beta'],
                gamma=config['gamma'],
            )

            print("   ✅ Environment created successfully")
            print(f"   📊 Action space: {env.action_space}")
            print(f"   📊 Observation space: {env.observation_space}")

            # Test a few environment steps
            obs, info = env.reset()
            print(f"   🔄 Initial observation shape: {obs.shape}")

            # Take a few random actions to test reward calculation
            for step in range(3):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)

                print(f"   Step {step+1}: Action={action[:3] if hasattr(action, '__len__') else action}, Reward={reward:.4f}")

                if terminated or truncated:
                    print(f"   Episode ended at step {step+1}")
                    break

            env.close()
            print(f"   ✅ {config['name']} test completed")

        except Exception as e:
            print(f"   ❌ Error testing {config['name']}: {e}")
            if 'env' in locals():
                try:
                    env.close()
                except:
                    pass

def show_reward_equation():
    """Show the MORL reward equation."""

    print("\n📖 MORL Reward Function:")
    print("=" * 30)
    print("")
    print("reward = -α × variance + β × revenue - γ × penalty")
    print("")
    print("Components:")
    print("• Traffic Smoothing: -α × demand_variance")
    print("  (Lower variance = higher reward)")
    print("")
    print("• Revenue Generation: β × (toll × vehicles)")
    print("  (More toll revenue = higher reward)")
    print("")
    print("• Excessive Toll Penalty: -γ × max(0, toll - threshold)")
    print("  (High tolls = lower reward)")
    print("")
    print("✨ The agent learns to balance these three objectives!")

if __name__ == "__main__":
    show_reward_equation()
    print("")

    response = input("Run quick MORL test? (y/N): ").strip().lower()

    if response in ['y', 'yes']:
        test_morl_reward_function()
    else:
        print("Test cancelled.")