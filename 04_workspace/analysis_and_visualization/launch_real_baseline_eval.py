#!/usr/bin/env python3
"""
Launch Fast Real Baseline Evaluation

Quick launcher for evaluating trained models against real baseline data.
Uses existing baseline_24h_merged.json - no synthetic data!
"""

import os
import sys
import subprocess
import glob
from datetime import datetime

def find_model_files():
    """Find available trained model files."""
    model_patterns = [
        "*.pt",
        "best_model*.pt",
        "final_*model*.pt",
        "model_*.pt"
    ]

    models = []
    for pattern in model_patterns:
        models.extend(glob.glob(pattern))

    return sorted(list(set(models)))

def main():
    print("🚗 Fast Real Baseline Evaluation Launcher")
    print("=" * 50)
    print("This script uses your real baseline data (baseline_24h_merged.json)")
    print("and only runs agent evaluation with SUMO - no synthetic data!")
    print()

    # Check if baseline file exists
    baseline_file = "baseline_24h_merged.json"
    if not os.path.exists(baseline_file):
        print(f"❌ Error: {baseline_file} not found!")
        print("Make sure you're in the directory with your real baseline data.")
        return 1

    print(f"✅ Found real baseline data: {baseline_file}")

    # Find available models
    models = find_model_files()
    if not models:
        print("❌ No trained model files found!")
        print("Looking for files matching: *.pt, best_model*.pt, final_*model*.pt")
        return 1

    print(f"✅ Found {len(models)} trained model(s):")
    for i, model in enumerate(models, 1):
        size_mb = os.path.getsize(model) / (1024 * 1024)
        print(f"   {i}. {model} ({size_mb:.1f} MB)")

    # Select model
    print()
    if len(models) == 1:
        selected_model = models[0]
        print(f"🎯 Using model: {selected_model}")
    else:
        while True:
            try:
                choice = input(f"Select model (1-{len(models)}): ").strip()
                if choice == "":
                    selected_model = models[0]
                    break
                idx = int(choice) - 1
                if 0 <= idx < len(models):
                    selected_model = models[idx]
                    break
                else:
                    print(f"Please enter 1-{len(models)}")
            except ValueError:
                print("Please enter a number")

    print(f"🎯 Selected model: {selected_model}")

    # Configuration options
    print()
    print("⚡ Evaluation Speed Options:")
    print("   1. Ultra Fast  (1 episode, ~2-3 minutes)")
    print("   2. Fast        (3 episodes, ~6-8 minutes)")
    print("   3. Thorough    (5 episodes, ~10-12 minutes)")
    print("   4. Custom")

    speed_configs = {
        "1": {"episodes": 1, "name": "Ultra Fast"},
        "2": {"episodes": 3, "name": "Fast"},
        "3": {"episodes": 5, "name": "Thorough"}
    }

    while True:
        speed_choice = input("Choose speed (1-4, default=2): ").strip()
        if speed_choice == "":
            speed_choice = "2"

        if speed_choice in speed_configs:
            config = speed_configs[speed_choice]
            episodes = config["episodes"]
            print(f"🚀 {config['name']} evaluation: {episodes} episodes")
            break
        elif speed_choice == "4":
            while True:
                try:
                    episodes = int(input("Number of episodes: "))
                    if episodes > 0:
                        break
                    print("Please enter a positive number")
                except ValueError:
                    print("Please enter a number")
            break
        else:
            print("Please enter 1, 2, 3, or 4")

    # Additional options
    print()
    gui_choice = input("Show SUMO GUI? (y/N): ").strip().lower()
    use_gui = gui_choice in ['y', 'yes']

    wandb_choice = input("Log to WandB? (y/N): ").strip().lower()
    use_wandb = wandb_choice in ['y', 'yes']

    # Build command
    cmd = [
        "python", "fast_real_baseline_evaluation.py",
        "--model", selected_model,
        "--baseline", baseline_file,
        "--episodes", str(episodes)
    ]

    if use_gui:
        cmd.append("--gui")

    if use_wandb:
        cmd.append("--wandb")

    # Execute
    print()
    print("🚀 Starting evaluation...")
    print(f"Command: {' '.join(cmd)}")
    print("=" * 50)

    start_time = datetime.now()

    try:
        result = subprocess.run(cmd, cwd=".", capture_output=False)
        end_time = datetime.now()
        total_time = (end_time - start_time).total_seconds()

        print()
        print("=" * 50)
        if result.returncode == 0:
            print(f"✅ Evaluation completed successfully!")
            print(f"⏱️ Total time: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
        else:
            print(f"❌ Evaluation failed with return code: {result.returncode}")
            return result.returncode

    except KeyboardInterrupt:
        print("\n🛑 Evaluation interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ Error running evaluation: {e}")
        return 1

    return 0

if __name__ == "__main__":
    sys.exit(main())