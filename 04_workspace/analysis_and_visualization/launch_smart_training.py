#!/usr/bin/env python3
"""
Quick launcher for Smart Training with Full Evaluation

This script launches the smart training system with different configurations.
"""

import subprocess
import sys

def main():
    print("🚀 SMART TRAINING LAUNCHER")
    print("=" * 50)
    print("This training system:")
    print("• Trains on peak periods (morning, afternoon, mid-afternoon)")
    print("• Evaluates against real 24h baseline every X episodes")
    print("• Logs everything to WandB with comparison plots")
    print("• Saves best models based on full-day performance")
    print()

    try:
        # Check if baseline exists
        import os
        if not os.path.exists("baseline_24h_merged.json"):
            print("❌ Error: baseline_24h_merged.json not found!")
            print("Make sure you're in the correct directory.")
            return 1

        print("✅ Found baseline data")
        print()

        # Launch the training
        print("🚀 Starting smart training system...")

        result = subprocess.run([
            sys.executable, "smart_training_with_full_evaluation.py"
        ], cwd=".")

        return result.returncode

    except KeyboardInterrupt:
        print("\n👋 Launcher interrupted by user")
        return 1
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())