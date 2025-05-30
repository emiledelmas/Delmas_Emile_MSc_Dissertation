#!/usr/bin/env python3
"""
Check wandb results from the previous early stopping test and run again if needed.
"""

import subprocess
import os
import time

def check_and_run_early_stopping():
    print("🔍 CHECKING PREVIOUS WANDB RESULTS")
    print("=" * 50)

    # First, let's check if wandb is working in the environment
    env = os.environ.copy()
    env['PATH'] = "/home/veksor/miniconda3/envs/ppo/bin:" + env.get('PATH', '')

    try:
        # Test wandb connection
        print("🧪 Testing wandb connection...")
        result = subprocess.run([
            "python", "-c", "import wandb; print(f'wandb version: {wandb.__version__}'); print('✅ wandb import successful')"
        ], capture_output=True, text=True, env=env, timeout=30)

        if result.returncode == 0:
            print("✅ wandb is properly installed and accessible")
            print(result.stdout.strip())
        else:
            print("❌ wandb test failed:")
            print("STDERR:", result.stderr)
            print("STDOUT:", result.stdout)
            return

    except Exception as e:
        print(f"❌ Error testing wandb: {e}")
        return

    print("\n🚀 RUNNING EARLY STOPPING TEST WITH PROPER ENVIRONMENT")
    print("=" * 50)

    # Run the early stopping test with proper environment
    try:
        start_time = time.time()

        # Run with environment variables and real-time output
        process = subprocess.Popen([
            "python", "ppo_sumo.py", "--extended-debug"
        ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
           universal_newlines=True, env=env, bufsize=1)

        print("📊 Real-time output:")
        print("-" * 30)

        # Print output in real-time
        for line in process.stdout:
            print(line.rstrip())

        process.wait()
        end_time = time.time()
        duration = (end_time - start_time) / 60

        print("-" * 30)
        print(f"✅ Test completed in {duration:.1f} minutes")

        if process.returncode == 0:
            print("🎯 SUCCESS: Early stopping test completed!")
            print("\n📊 Next steps:")
            print("   • Check wandb dashboard for demand variance metrics")
            print("   • Look for 'comparison/variance_improvement_pct' > 20%")
            print("   • Verify Episode 2-3 show best performance")
        else:
            print(f"❌ FAILED: Process returned code {process.returncode}")

    except KeyboardInterrupt:
        print("\n⏹️  Test interrupted by user")
        if 'process' in locals():
            process.terminate()
    except Exception as e:
        print(f"❌ ERROR: {e}")

if __name__ == "__main__":
    check_and_run_early_stopping()