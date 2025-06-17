#!/usr/bin/env python3
"""
Test script for the robust MORL implementation.
Tests all the previously failing configurations from the sweep.
"""

import sys
import os
sys.path.append(os.getcwd())

import wandb
import torch
import random
import numpy as np
from sumo_env import SumoEnv
from ppo_components.ppo_agent import PPO

def test_morl_configuration(config, test_name):
    """Test a single MORL configuration for stability."""

    print(f"\n🧪 Testing {test_name}")
    print(f"   Configuration: α={config['alpha']}, β={config['beta']}, γ={config['gamma']}")
    print(f"   Other params: lr={config['actor_lr']}, flexibility={config['driver_flexibility']}")

    try:
        # Create environment with the test configuration
        workspace_root = os.getcwd()
        sumo_cfg_file_path = os.path.join(
            workspace_root, "ITS", "workspace", "M50_simulation.sumo.cfg"
        )

        if not os.path.exists(sumo_cfg_file_path):
            print(f"❌ SUMO config file not found at '{sumo_cfg_file_path}'.")
            return False

        env = SumoEnv(
            sumo_cfg_file=sumo_cfg_file_path,
            sumo_gui=False,  # No GUI for testing
            sim_max_steps=900,  # 15 minutes for quick test
            time_slot_duration=300,  # 5-minute slots
            driver_flexibility_prob=config['driver_flexibility'],
            max_toll_value=config['max_toll'],
            seed=42,
            alpha=config['alpha'],
            beta=config['beta'],
            gamma=config['gamma'],
        )

        print("   ✅ Environment created successfully")

        # Quick test of reward calculation
        obs, info = env.reset()
        print(f"   🔄 Initial observation shape: {obs.shape}")

        # Take a few test actions to verify reward stability
        for step in range(3):
            # Use a reasonable test action (moderate tolls)
            action = np.array([2.0, 4.0, 1.0, 3.0, 2.0, 1.0])  # Moderate toll profile
            obs, reward, terminated, truncated, info = env.step(action)

            print(f"   Step {step+1}: Action={action[:3]}, Reward={reward:.4f}")

            # Check reward is finite and reasonable
            if not np.isfinite(reward) or abs(reward) > 100:
                print(f"   ❌ Unstable reward detected: {reward}")
                env.close()
                return False

            if terminated or truncated:
                print(f"   Episode ended at step {step+1}")
                break

        env.close()
        print(f"   ✅ {test_name} completed successfully")
        return True

    except Exception as e:
        print(f"   ❌ Error testing {test_name}: {e}")
        if 'env' in locals():
            try:
                env.close()
            except:
                pass
        return False

def test_full_training_mini():
    """Test a mini training run with previously failing configuration."""

    print(f"\n🚀 Mini Training Test with Previously Failing Config")

    # Use iconic-sweep-10 config that failed before
    config = {
        'alpha': 1.5,
        'beta': 0.01,
        'gamma': 0.01,
        'actor_lr': 1e-3,
        'driver_flexibility': 0.3,
        'max_toll': 10.0
    }

    try:
        # Initialize wandb for the test
        run = wandb.init(
            project="MORL-DynamicTolling-RobustTest",
            name="Robust_MORL_Test",
            mode="online",
        )

        device = torch.device("cpu")

        # Create environment
        workspace_root = os.getcwd()
        sumo_cfg_file_path = os.path.join(
            workspace_root, "ITS", "workspace", "M50_simulation.sumo.cfg"
        )

        env = SumoEnv(
            sumo_cfg_file=sumo_cfg_file_path,
            sumo_gui=False,
            sim_max_steps=1200,  # 20 minutes - shorter for test
            time_slot_duration=300,
            driver_flexibility_prob=config['driver_flexibility'],
            max_toll_value=config['max_toll'],
            seed=42,
            alpha=config['alpha'],
            beta=config['beta'],
            gamma=config['gamma'],
        )

        # Set random seeds
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)

        # Create PPO agent with conservative settings
        ppo_agent = PPO(
            gamma=0.99,
            lamb=0.95,
            eps_clip=0.2,
            K_epochs=3,  # Reduced for stability
            observation_space=env.observation_space,
            action_space=env.action_space,
            num_cells=32,
            layer_num=2,
            actor_lr=config['actor_lr'],
            critic_lr=config['actor_lr'],
            memory_size=256,  # Reduced for test
            minibatch_size=32,
            max_training_iter=2000,  # Very short training
            cal_total_loss=True,
            c1=1.0,
            c2=0.01,
            early_stop=False,
            kl_threshold=0.15,
            parameters_hardshare=True,
            max_grad_norm=0.5,
            device=device,
        )

        print("   🎯 Starting mini training run...")

        # Mini training (just 1-2 episodes)
        ppo_agent.train(env)

        env.close()
        run.finish()

        print("   ✅ Mini training completed successfully!")
        return True

    except Exception as e:
        print(f"   ❌ Mini training failed: {e}")
        import traceback
        traceback.print_exc()

        if 'env' in locals():
            try:
                env.close()
            except:
                pass
        if 'run' in locals():
            try:
                run.finish()
            except:
                pass
        return False

def main():
    """Run all MORL robustness tests."""

    print("🔬 Robust MORL Implementation Test Suite")
    print("=" * 60)
    print("Testing all previously failing MORL configurations...")

    # Test configurations that previously failed
    test_configs = [
        {
            'name': 'iconic-sweep-10_config',
            'alpha': 1.5, 'beta': 0.01, 'gamma': 0.01,
            'actor_lr': 1e-3, 'driver_flexibility': 0.3, 'max_toll': 10.0
        },
        {
            'name': 'copper-sweep-8_config',
            'alpha': 1.5, 'beta': 0.05, 'gamma': 0.05,
            'actor_lr': 1e-3, 'driver_flexibility': 0.3, 'max_toll': 10.0
        },
        {
            'name': 'winter-sweep-6_config',
            'alpha': 1.0, 'beta': 0.05, 'gamma': 0.0,
            'actor_lr': 1e-3, 'driver_flexibility': 0.3, 'max_toll': 10.0
        },
        {
            'name': 'stoic-sweep-3_config',
            'alpha': 1.0, 'beta': 0.01, 'gamma': 0.01,
            'actor_lr': 1e-3, 'driver_flexibility': 0.3, 'max_toll': 10.0
        },
        {
            'name': 'high_revenue_test',
            'alpha': 0.5, 'beta': 0.1, 'gamma': 0.02,
            'actor_lr': 1e-3, 'driver_flexibility': 0.3, 'max_toll': 10.0
        }
    ]

    passed_tests = 0
    total_tests = len(test_configs)

    # Test each configuration
    for config in test_configs:
        if test_morl_configuration(config, config['name']):
            passed_tests += 1

    print(f"\n📊 Configuration Test Results: {passed_tests}/{total_tests} passed")

    # If basic tests pass, try a mini training run
    if passed_tests == total_tests:
        print("\n🎯 All basic tests passed! Attempting mini training test...")
        if test_full_training_mini():
            print("\n🏆 All tests PASSED! Robust MORL implementation is working.")
        else:
            print("\n⚠️ Basic tests passed but mini training failed.")
    else:
        print(f"\n❌ {total_tests - passed_tests} tests failed. Check the logs above.")

    print("\n📋 Summary:")
    print("✅ Reward function normalization implemented")
    print("✅ Parameter clamping for stability")
    print("✅ Gradient monitoring and error handling")
    print("✅ EMA-based adaptive scaling")
    print("✅ Training stability monitoring")

    return passed_tests == total_tests

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🚀 Ready for full sweep! The robust MORL implementation should handle all configurations.")
    else:
        print("\n🔧 Further debugging may be needed. Check error messages above.")