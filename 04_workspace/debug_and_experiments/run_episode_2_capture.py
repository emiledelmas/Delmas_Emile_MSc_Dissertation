#!/usr/bin/env python3
"""
Episode 2 Capture Test: Ultra-conservative training to capture and preserve Episode 2 success.

Strategy: Use minimal training iterations to reach Episode 2, then stop.
"""

import subprocess
import os
import time
import re

def create_episode_2_capture_script():
    """Create a modified PPO script with ultra-short training."""

    with open('ppo_sumo.py', 'r') as f:
        original_code = f.read()

    # Modify the extended debug configuration
    modified_code = original_code

    # Replace the max_training_iter in extended debug mode
    pattern = r'max_training_iter = 10_000  # REDUCED: Early stopping strategy \(was 25,000\)'
    replacement = 'max_training_iter = 3_000  # ULTRA-REDUCED: Episode 2 capture (was 10,000)'
    modified_code = re.sub(pattern, replacement, modified_code)

    # Replace actor learning rate
    pattern = r'actor_lr = 1e-4  # Even more conservative \(was 3e-4\)'
    replacement = 'actor_lr = 5e-5  # Ultra-conservative for Episode 2 capture'
    modified_code = re.sub(pattern, replacement, modified_code)

    # Replace memory size
    pattern = r'memory_size = 256  # Efficient memory usage \(optimal\)'
    replacement = 'memory_size = 128  # Smaller for faster episodes'
    modified_code = re.sub(pattern, replacement, modified_code)

    # Replace minibatch size
    pattern = r'minibatch_size = 32  # Small batch for stable gradients'
    replacement = 'minibatch_size = 16  # Ultra-small for stability'
    modified_code = re.sub(pattern, replacement, modified_code)

    # Update experiment name
    pattern = r'experiment_name="SumoDynamicToll_PPO_ExtendedDebug"'
    replacement = 'experiment_name="Episode2Capture_UltraConservative"'
    modified_code = re.sub(pattern, replacement, modified_code)

    return modified_code

def run_episode_2_capture():
    print("🎯 EPISODE 2 CAPTURE TEST")
    print("=" * 50)
    print("🎪 Strategy: Minimal training to reach Episode 2 peak")
    print("⚡ Target: Capture 13.7% improvement from Episode 2")
    print("🛑 Method: Stop after 3,000 iterations (≈Episode 2-3)")
    print("⏱️  Expected duration: 8-12 minutes")
    print("")

    print("📊 Ultra-Conservative Configuration:")
    print("   • Max iterations: 3,000 (vs 10,000)")
    print("   • Learning rate: 5e-5 (vs 1e-4)")
    print("   • Memory size: 128 (vs 256)")
    print("   • Batch size: 16 (vs 32)")
    print("   • Episodes expected: 2-3")
    print("")

    # Create modified script in current directory
    print("🔧 Creating Episode 2 capture configuration...")
    modified_code = create_episode_2_capture_script()

    script_name = 'ppo_sumo_episode2_capture.py'
    with open(script_name, 'w') as f:
        f.write(modified_code)

    try:
        # Set up environment
        env = os.environ.copy()
        env['PATH'] = "/home/veksor/miniconda3/envs/ppo/bin:" + env.get('PATH', '')

        print("🚀 Starting Episode 2 capture test...")
        start_time = time.time()

        # Run with real-time output
        process = subprocess.Popen([
            "python", script_name, "--extended-debug"
        ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
           universal_newlines=True, env=env, bufsize=1)

        print("📊 Real-time output:")
        print("-" * 30)

        episode_count = 0
        best_improvement = 0.0

        for line in process.stdout:
            print(line.rstrip())

            # Track episodes and improvements
            if "Episode" in line and ":" in line:
                episode_count += 1

            # Look for improvement percentages
            if "improvement" in line and "%" in line:
                try:
                    # Extract improvement percentage
                    match = re.search(r'(\d+\.?\d*)%', line)
                    if match:
                        improvement = float(match.group(1))
                        if improvement > best_improvement:
                            best_improvement = improvement
                            print(f"   🎯 New best: {improvement:.1f}% improvement!")
                except:
                    pass

            # Look for training completion
            if "TRAINING SUMMARY" in line:
                print("🎯 Training completed - analyzing results...")
                break

        process.wait()
        end_time = time.time()
        duration = (end_time - start_time) / 60

        print("-" * 30)
        print(f"✅ Test completed in {duration:.1f} minutes")
        print(f"📊 Episodes completed: ~{episode_count}")
        print(f"🎯 Best improvement seen: {best_improvement:.1f}%")

        if process.returncode == 0:
            print("🎯 SUCCESS: Episode 2 capture test completed!")
            print("\n📊 Check wandb for results:")
            print("   • Look for demand variance in Episodes 1-3")
            print("   • Expected: Episode 2 shows >10% improvement")
            print("   • Target: Preserve peak performance")

            if best_improvement > 10.0:
                print(f"🏆 EXCELLENT: {best_improvement:.1f}% improvement achieved!")
            elif best_improvement > 5.0:
                print(f"✅ GOOD: {best_improvement:.1f}% improvement achieved")
            else:
                print(f"⚠️  MODERATE: {best_improvement:.1f}% improvement - may need adjustment")
        else:
            print(f"❌ Process returned code {process.returncode}")

    except KeyboardInterrupt:
        print("\n⏹️  Test interrupted by user")
        if 'process' in locals():
            process.terminate()
    except Exception as e:
        print(f"❌ ERROR: {e}")
    finally:
        # Clean up the created script
        try:
            if os.path.exists(script_name):
                os.unlink(script_name)
                print(f"🧹 Cleaned up {script_name}")
        except:
            pass

if __name__ == "__main__":
    run_episode_2_capture()