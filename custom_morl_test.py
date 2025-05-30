#!/usr/bin/env python3
"""
Custom MORL parameter testing script.
Allows you to quickly test different α, β, γ combinations.
"""

import sys
import os
sys.path.append(os.getcwd())

from ppo_sumo import main

def test_custom_morl():
    """Test custom MORL parameters."""

    print("🎯 Custom MORL Parameter Testing")
    print("=" * 50)

    # Define your custom configurations
    custom_configs = [
        {
            "name": "Pure_Traffic_Smoothing",
            "alpha": 1.0,    # Strong traffic smoothing
            "beta": 0.0,     # No revenue focus
            "gamma": 0.0,    # No toll penalty
            "description": "Original objective - variance minimization only"
        },
        {
            "name": "High_Revenue_Focus",
            "alpha": 0.2,    # Minimal traffic smoothing
            "beta": 0.5,     # Very strong revenue focus
            "gamma": 0.02,   # Moderate toll penalty
            "description": "Maximize revenue with minimal smoothing"
        },
        {
            "name": "Strict_Toll_Limits",
            "alpha": 0.8,    # Good traffic smoothing
            "beta": 0.1,     # Some revenue generation
            "gamma": 0.1,    # Strong toll penalty (keeps tolls low)
            "description": "Smooth traffic with revenue but strict toll limits"
        },
        {
            "name": "Custom_Balanced",
            "alpha": 1.0,    # Full traffic smoothing weight
            "beta": 0.03,    # Light revenue generation
            "gamma": 0.005,  # Very light toll penalty
            "description": "Your custom balanced approach"
        }
    ]

    for config in custom_configs:
        print(f"\n🔬 Testing: {config['name']}")
        print(f"   α={config['alpha']}, β={config['beta']}, γ={config['gamma']}")
        print(f"   Description: {config['description']}")
        print("   Running...")

        try:
            main(
                debug=True,
                experiment_name=f"Custom_MORL_{config['name']}",
                alpha=config['alpha'],
                beta=config['beta'],
                gamma_penalty=config['gamma']
            )
            print("   ✅ Completed successfully!")

        except Exception as e:
            print(f"   ❌ Failed: {e}")

    print(f"\n🎉 Custom MORL testing complete!")
    print("Check your wandb dashboard to compare results.")

if __name__ == "__main__":
    test_custom_morl()