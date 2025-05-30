#!/usr/bin/env python3
"""
Test the early stopping configuration to capture Episode 2-style success.

Expected outcome: 20%+ improvement within first 5 episodes.
"""

import subprocess
import time
import os

def run_early_stopping_test():
    print("🎯 EARLY STOPPING TEST")
    print("=" * 50)
    print("🎪 Strategy: Capture Episode 2 success (24.8% improvement)")
    print("⏱️  Expected duration: 20-30 minutes")
    print("🛑 Auto-stop: Prevents policy degradation")
    print("🎯 Target: >20% demand variance reduction")
    print("")

    # Modified hyperparameters for stability:
    print("📊 Key Changes from Previous Run:")
    print("   • Learning rate: 3e-4 → 1e-4 (more conservative)")
    print("   • Training length: 25,000 → 10,000 iterations (early stop)")
    print("   • Value loss weight: 1.0 → 1.5 (more stability)")
    print("   • Exploration: 0.01 → 0.005 (less random exploration)")
    print("")

    print("🚀 Starting early stopping test...")

    # Set up environment with conda path
    env = os.environ.copy()
    env['PATH'] = "/home/veksor/miniconda3/envs/ppo/bin:" + env.get('PATH', '')

    # Run the extended debug with early stopping
    try:
        start_time = time.time()
        result = subprocess.run([
            "python", "ppo_sumo.py", "--extended-debug"
        ], capture_output=True, text=True, timeout=3600, env=env)  # 1 hour timeout

        end_time = time.time()
        duration = (end_time - start_time) / 60  # Convert to minutes

        print(f"✅ Test completed in {duration:.1f} minutes")

        if result.returncode == 0:
            print("🎯 SUCCESS: Early stopping test completed successfully!")
            print("\n📊 Check wandb for results:")
            print("   • Look for demand variance reduction in first 5 episodes")
            print("   • Target: >20% improvement")
            print("   • Expected: Episode 2-3 should show best performance")

            # Print any output for debugging
            if result.stdout:
                print("\n📝 Output preview:")
                print(result.stdout[-500:])  # Last 500 chars
        else:
            print("❌ FAILED: Early stopping test encountered errors")
            print("STDERR:", result.stderr[-500:])  # Last 500 chars
            if result.stdout:
                print("STDOUT:", result.stdout[-500:])

    except subprocess.TimeoutExpired:
        print("⏰ TIMEOUT: Test took longer than expected (>1 hour)")
        print("This might indicate the simulation is running longer than planned")

    except Exception as e:
        print(f"❌ ERROR: {e}")

if __name__ == "__main__":
    run_early_stopping_test()