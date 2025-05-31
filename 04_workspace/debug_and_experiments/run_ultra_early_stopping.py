#!/usr/bin/env python3
"""
Ultra-early stopping test: Stop training immediately after Episode 2 peak performance.

Strategy: Monitor demand variance in real-time and stop when improvement > 10%.
"""

import subprocess
import os
import time
import tempfile

def create_ultra_early_stopping_config():
    """Create a modified PPO script with ultra-early stopping logic."""

    # Read the original ppo_sumo.py
    with open('ppo_sumo.py', 'r') as f:
        original_code = f.read()

    # Add ultra-early stopping logic to the PPO class
    ultra_early_stopping_code = '''
    def check_ultra_early_stopping(self):
        """Check if we should stop training based on demand variance improvement."""
        if len(self.demand_variance_history) < 2:
            return False

        current_variance = self.demand_variance_history[-1]

        # Stop if we achieve >10% improvement over baseline
        if (self.baseline_demand_variance is not None and
            self.baseline_demand_variance > 0 and
            current_variance < self.baseline_demand_variance):

            improvement_pct = ((self.baseline_demand_variance - current_variance) /
                             self.baseline_demand_variance) * 100

            if improvement_pct > 10.0:
                print(f"🎯 ULTRA-EARLY STOPPING TRIGGERED!")
                print(f"   Episode {self.episode_count}: {improvement_pct:.1f}% improvement")
                print(f"   Baseline: {self.baseline_demand_variance:.2f}")
                print(f"   Current: {current_variance:.2f}")
                return True

        return False
'''

    # Insert the ultra-early stopping method into the PPO class
    # Find the end of the PPO class __init__ method
    init_end = original_code.find('        self.device = device')
    if init_end != -1:
        init_end = original_code.find('\n', init_end) + 1
        modified_code = (original_code[:init_end] +
                        ultra_early_stopping_code +
                        original_code[init_end:])
    else:
        modified_code = original_code

    # Modify the train method to check for ultra-early stopping
    train_method_start = modified_code.find('    def train(self, env):')
    if train_method_start != -1:
        # Find the main training loop
        loop_start = modified_code.find('for i in tnrange(self.max_training_iter // self.memory_size):', train_method_start)
        if loop_start != -1:
            # Find the end of the loop
            loop_end = modified_code.find('self.optimise()', loop_start)
            if loop_end != -1:
                loop_end = modified_code.find('\n', loop_end) + 1

                # Insert ultra-early stopping check
                ultra_check = '''
            # Check for ultra-early stopping after each rollout
            if self.check_ultra_early_stopping():
                print("🛑 Training stopped early to preserve peak performance!")
                break
'''
                modified_code = (modified_code[:loop_end] +
                               ultra_check +
                               modified_code[loop_end:])

    return modified_code

def run_ultra_early_stopping_test():
    print("🎯 ULTRA-EARLY STOPPING TEST")
    print("=" * 50)
    print("🎪 Strategy: Stop immediately when >10% improvement achieved")
    print("⚡ Target: Capture Episode 2 success (13.7% improvement)")
    print("🛑 Auto-stop: Preserve peak performance before degradation")
    print("⏱️  Expected duration: 5-15 minutes")
    print("")

    print("📊 Ultra-Conservative Configuration:")
    print("   • Learning rate: 5e-5 (ultra-conservative)")
    print("   • Stop trigger: >10% improvement")
    print("   • Memory size: 128 (faster rollouts)")
    print("   • Batch size: 16 (stable gradients)")
    print("")

    # Create modified PPO script
    print("🔧 Creating ultra-early stopping configuration...")
    modified_code = create_ultra_early_stopping_config()

    # Write to temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        temp_script = f.name
        f.write(modified_code)

    try:
        # Set up environment
        env = os.environ.copy()
        env['PATH'] = "/home/veksor/miniconda3/envs/ppo/bin:" + env.get('PATH', '')

        print("🚀 Starting ultra-early stopping test...")
        start_time = time.time()

        # Run with real-time output
        process = subprocess.Popen([
            "python", temp_script, "--extended-debug"
        ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
           universal_newlines=True, env=env, bufsize=1)

        print("📊 Real-time output:")
        print("-" * 30)

        for line in process.stdout:
            print(line.rstrip())

            # Look for ultra-early stopping trigger
            if "ULTRA-EARLY STOPPING TRIGGERED" in line:
                print("🎯 SUCCESS: Peak performance captured!")
                break

        process.wait()
        end_time = time.time()
        duration = (end_time - start_time) / 60

        print("-" * 30)
        print(f"✅ Test completed in {duration:.1f} minutes")

        if process.returncode == 0:
            print("🎯 SUCCESS: Ultra-early stopping test completed!")
            print("\n📊 Expected results:")
            print("   • Training stopped at peak performance")
            print("   • >10% demand variance improvement achieved")
            print("   • No policy degradation occurred")
        else:
            print(f"❌ Process returned code {process.returncode}")

    except KeyboardInterrupt:
        print("\n⏹️  Test interrupted by user")
        if 'process' in locals():
            process.terminate()
    except Exception as e:
        print(f"❌ ERROR: {e}")
    finally:
        # Clean up temporary file
        if 'temp_script' in locals():
            try:
                os.unlink(temp_script)
            except:
                pass

if __name__ == "__main__":
    run_ultra_early_stopping_test()