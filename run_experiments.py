#!/usr/bin/env python3
"""
Convenience script for running different PPO SUMO experiments.

Usage:
    python run_experiments.py quick        # Quick debug (2-3 episodes)
    python run_experiments.py extended     # Extended debug (20-30 episodes)
    python run_experiments.py sweep        # Full hyperparameter sweep
    python run_experiments.py analysis     # Analyze previous runs
"""

import subprocess
import sys
import os

def run_quick_debug():
    """Run a quick debug session (2-3 episodes)"""
    print("🏃‍♂️ Running QUICK DEBUG - Testing basic functionality...")
    print("Expected duration: 2-5 minutes")
    print("Episodes: 2-3 short episodes")
    print("-" * 50)

    subprocess.run([sys.executable, "ppo_sumo.py", "--debug"])

def run_extended_debug():
    """Run extended debug session (20-30 episodes)"""
    print("🚀 Running EXTENDED DEBUG - Comprehensive training...")
    print("Expected duration: 30-60 minutes")
    print("Episodes: 20-30 longer episodes")
    print("This will give you a better sense of actual performance!")
    print("-" * 50)

    subprocess.run([sys.executable, "ppo_sumo.py", "--extended-debug"])

def run_sweep():
    """Run full hyperparameter sweep"""
    print("🌊 Running HYPERPARAMETER SWEEP - Overnight optimization...")
    print("Expected duration: 8-15 hours")
    print("Runs: 15 different hyperparameter combinations")
    print("This is for final optimization and paper results!")
    print("-" * 50)

    subprocess.run([sys.executable, "ppo_sumo.py"])

def analyze_results():
    """Open wandb dashboard for analysis"""
    print("📊 Opening Weights & Biases dashboard for analysis...")
    print("Check your recent runs at:")
    print("https://wandb.ai/your-username/SUMO-PPO-DynamicTolls-Debug")
    print("-" * 50)

    import webbrowser
    webbrowser.open("https://wandb.ai")

def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return

    command = sys.argv[1].lower()

    if command == "quick":
        run_quick_debug()
    elif command == "extended":
        run_extended_debug()
    elif command == "sweep":
        run_sweep()
    elif command == "analysis":
        analyze_results()
    else:
        print(f"Unknown command: {command}")
        print(__doc__)

if __name__ == "__main__":
    main()