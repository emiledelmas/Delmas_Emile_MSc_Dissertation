#!/usr/bin/env python3
"""
Single Sweep Run Test

Test script to run a single hyperparameter configuration before launching full sweep.
"""

import os
import sys
import wandb
from ppo_hyperparameter_sweep import sweep_training_run

def test_single_sweep_run():
    """Test a single sweep run with predefined hyperparameters."""

    # Test configuration - you can modify these values
    test_config = {
        'gamma': 0.99,
        'lamb': 0.95,
        'eps_clip': 0.2,
        'K_epochs': 5,
        'actor_lr': 3e-4,
        'critic_lr': 1e-3,
        'num_cells': 256,
        'layer_num': 4,
        'memory_size': 128,
        'minibatch_size': 32,
        'c1': 1.0,
        'c2': 0.01,
        'max_grad_norm': 0.5,
        'kl_threshold': 0.15,
        'training_duration_hours': 2.0,
        'eval_frequency': 10
    }

    print("🧪 TESTING SINGLE SWEEP RUN")
    print("=" * 50)
    print("Configuration:")
    for key, value in test_config.items():
        print(f"  {key}: {value}")
    print("=" * 50)

    # Initialize wandb with test config
    run = wandb.init(
        project="ppo-traffic-hyperparameter-sweep-test",
        config=test_config,
        name="single_test_run"
    )

    try:
        # Run the sweep training function
        sweep_training_run()
        print("✅ Single sweep run completed successfully!")

    except Exception as e:
        print(f"❌ Error in single sweep run: {str(e)}")
        raise e

    finally:
        wandb.finish()

if __name__ == "__main__":
    test_single_sweep_run()