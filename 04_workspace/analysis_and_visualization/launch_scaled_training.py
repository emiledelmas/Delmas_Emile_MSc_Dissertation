#!/usr/bin/env python3
"""
🚀 SCALED TRAINING LAUNCHER
Quick launcher for different training scales and configurations
"""

import os
import sys
import time
from typing import Dict
import argparse

# Add current and parent directory to path
sys.path.append(os.getcwd())
sys.path.append(os.path.dirname(os.getcwd()))

def launch_quick_test():
    """Quick test run - 20 episodes per phase, 1 cycle"""
    print("🧪 LAUNCHING QUICK TEST")
    print("    Configuration: 20 episodes/phase, 1 cycle")
    print("    Estimated time: ~15 minutes")

    # Modify the configuration for quick testing
    from scaled_training_system import ProductionConfig, ProductionTrainingSystem

    config = ProductionConfig()
    config.episodes_per_phase = 20
    config.total_curriculum_cycles = 1
    config.time_compression_ratio = 480.0  # Even faster: 24h → 3 minutes
    config.episode_duration_hours = 8.0    # 8h episodes → 1 minute

    system = ProductionTrainingSystem(config)
    return system.run_training()

def launch_medium_scale():
    """Medium scale run - 50 episodes per phase, 2 cycles"""
    print("🏃 LAUNCHING MEDIUM SCALE")
    print("    Configuration: 50 episodes/phase, 2 cycles")
    print("    Estimated time: ~1.5 hours")

    from scaled_training_system import ProductionConfig, ProductionTrainingSystem

    config = ProductionConfig()
    config.episodes_per_phase = 50
    config.total_curriculum_cycles = 2
    config.time_compression_ratio = 360.0
    config.episode_duration_hours = 10.0

    system = ProductionTrainingSystem(config)
    return system.run_training()

def launch_full_production():
    """Full production scale - 75 episodes per phase, 3 cycles"""
    print("🚀 LAUNCHING FULL PRODUCTION")
    print("    Configuration: 75 episodes/phase, 3 cycles")
    print("    Estimated time: ~3 hours")

    from scaled_training_system import ProductionConfig, ProductionTrainingSystem

    config = ProductionConfig()  # Use default full production config

    system = ProductionTrainingSystem(config)
    return system.run_training()

def launch_extreme_scale():
    """Extreme scale for overnight runs - 150 episodes per phase, 4 cycles"""
    print("🌙 LAUNCHING EXTREME SCALE")
    print("    Configuration: 150 episodes/phase, 4 cycles")
    print("    Estimated time: ~8 hours")
    print("    Perfect for overnight training!")

    from scaled_training_system import ProductionConfig, ProductionTrainingSystem

    config = ProductionConfig()
    config.episodes_per_phase = 150
    config.total_curriculum_cycles = 4
    config.time_compression_ratio = 300.0  # Slightly slower for more realism
    config.episode_duration_hours = 16.0   # Longer episodes
    config.max_training_iterations = 1000  # More training per episode

    system = ProductionTrainingSystem(config)
    return system.run_training()

def launch_debug_test():
    """Debug test with full 24h episodes to see proper departure curves"""
    from scaled_training_system import ProductionConfig, ProductionTrainingSystem

    config = ProductionConfig(
        episode_duration_hours=24.0,   # Full 24h to see complete curves
        episodes_per_phase=3,          # Just 3 episodes per phase
        total_curriculum_cycles=1,     # 1 cycle
        evaluation_interval=1          # Evaluate every episode
    )

    system = ProductionTrainingSystem(config)
    return system.run_training()

def launch_plot_test():
    """Super quick test - just verify plotting works with different curves"""
    from scaled_training_system import ProductionConfig, ProductionTrainingSystem

    config = ProductionConfig(
        episode_duration_hours=4.0,    # 4 hours for faster testing
        episodes_per_phase=1,          # Just 1 episode per phase
        total_curriculum_cycles=1,     # 1 cycle
        evaluation_interval=1          # Evaluate every episode
    )

    system = ProductionTrainingSystem(config)
    return system.run_training()

def display_menu():
    """Display training options menu"""
    print("🚀 SCALED ENHANCED RL TRAINING LAUNCHER")
    print("=" * 60)
    print("Choose your training scale:")
    print()
    print("1. 🧪 Quick Test      - 20 eps/phase, 1 cycle  (~15 min)")
    print("2. 🏃 Medium Scale    - 50 eps/phase, 2 cycles (~1.5 hrs)")
    print("3. 🚀 Full Production - 75 eps/phase, 3 cycles (~3 hrs)")
    print("4. 🌙 Extreme Scale   - 150 eps/phase, 4 cycles (~8 hrs)")
    print("5. 🔍 Debug Test      - 3 eps/phase, 24h, 1 cycle  (~45 min)")
    print("6. 📊 Plot Test       - 1 eps/phase, 4h, 1 cycle  (~45 min)")
    print("7. ❌ Exit")
    print()

def main():
    """Main launcher function"""
    parser = argparse.ArgumentParser(description='Scaled Training Launcher')
    parser.add_argument('--mode', choices=['quick', 'medium', 'full', 'extreme', 'debug', 'plot'],
                       help='Training mode to run directly')
    parser.add_argument('--auto', action='store_true',
                       help='Run without interactive menu')

    args = parser.parse_args()

    if args.mode:
        # Direct mode execution
        if args.mode == 'quick':
            results = launch_quick_test()
        elif args.mode == 'medium':
            results = launch_medium_scale()
        elif args.mode == 'full':
            results = launch_full_production()
        elif args.mode == 'extreme':
            results = launch_extreme_scale()
        elif args.mode == 'debug':
            results = launch_debug_test()
        elif args.mode == 'plot':
            results = launch_plot_test()

        print(f"\n🎯 Training completed in {results['total_time']/3600:.1f} hours")
        print(f"    Best reward: {results['best_reward']:.2f}")
        return

    # Interactive menu
    while True:
        display_menu()

        try:
            choice = input("Enter your choice (1-7): ").strip()

            if choice == '1':
                print("\n" + "="*60)
                start_time = time.time()
                results = launch_quick_test()
                elapsed = time.time() - start_time

                print(f"\n🎯 QUICK TEST COMPLETED!")
                print(f"    Time: {elapsed/60:.1f} minutes")
                print(f"    Episodes: {results['total_episodes']}")
                print(f"    Best reward: {results['best_reward']:.2f}")

                if results['best_data']:
                    best = results['best_data']
                    print(f"    Best performance: {best['phase']}")
                    print(f"    Departures: {best['info']['total_departures']}")
                    print(f"    Variance: {best['info']['demand_variance']:.1f}")

                break

            elif choice == '2':
                print("\n" + "="*60)
                start_time = time.time()
                results = launch_medium_scale()
                elapsed = time.time() - start_time

                print(f"\n🎯 MEDIUM SCALE COMPLETED!")
                print(f"    Time: {elapsed/3600:.1f} hours")
                print(f"    Episodes: {results['total_episodes']}")
                print(f"    Best reward: {results['best_reward']:.2f}")
                break

            elif choice == '3':
                print("\n" + "="*60)
                confirm = input("⚠️  This will run for ~3 hours. Continue? (y/N): ").strip().lower()
                if confirm == 'y':
                    start_time = time.time()
                    results = launch_full_production()
                    elapsed = time.time() - start_time

                    print(f"\n🎯 FULL PRODUCTION COMPLETED!")
                    print(f"    Time: {elapsed/3600:.1f} hours")
                    print(f"    Episodes: {results['total_episodes']}")
                    print(f"    Best reward: {results['best_reward']:.2f}")
                    break
                else:
                    continue

            elif choice == '4':
                print("\n" + "="*60)
                confirm = input("⚠️  This will run for ~8 hours. Continue? (y/N): ").strip().lower()
                if confirm == 'y':
                    start_time = time.time()
                    results = launch_extreme_scale()
                    elapsed = time.time() - start_time

                    print(f"\n🎯 EXTREME SCALE COMPLETED!")
                    print(f"    Time: {elapsed/3600:.1f} hours")
                    print(f"    Episodes: {results['total_episodes']}")
                    print(f"    Best reward: {results['best_reward']:.2f}")
                    break
                else:
                    continue

            elif choice == '5':
                print("\n" + "="*60)
                confirm = input("⚠️  This will run for ~45 minutes (24h episodes). Continue? (y/N): ").strip().lower()
                if confirm == 'y':
                    start_time = time.time()
                    results = launch_debug_test()
                    elapsed = time.time() - start_time

                    print(f"\n🎯 DEBUG TEST COMPLETED!")
                    print(f"    Time: {elapsed/60:.1f} minutes")
                    print(f"    Episodes: {results['total_episodes']}")
                    print(f"    Best reward: {results['best_reward']:.2f}")
                    break
                else:
                    continue

            elif choice == '6':
                print("\n" + "="*60)
                confirm = input("⚠️  This will run for ~45 minutes (4h episodes). Continue? (y/N): ").strip().lower()
                if confirm == 'y':
                    start_time = time.time()
                    results = launch_plot_test()
                    elapsed = time.time() - start_time

                    print(f"\n🎯 PLOT TEST COMPLETED!")
                    print(f"    Time: {elapsed/60:.1f} minutes")
                    print(f"    Episodes: {results['total_episodes']}")
                    print(f"    Best reward: {results['best_reward']:.2f}")
                    break
                else:
                    continue

            elif choice == '7':
                print("👋 Exiting launcher")
                break

            else:
                print("❌ Invalid choice. Please enter 1-7.")

        except KeyboardInterrupt:
            print("\n👋 Interrupted by user")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            break

def show_system_status():
    """Show system status and requirements"""
    print("🔧 SYSTEM STATUS:")
    print(f"    Python: {sys.version.split()[0]}")
    print(f"    Working directory: {os.getcwd()}")

            # Check for required files
    required_files = [
        "sumo_env.py",
        "ppo_components",
        "scaled_training_system.py"
    ]

    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)

    if missing_files:
        print(f"❌ Missing files: {missing_files}")
        return False
    else:
        print("✅ All required files found")
        return True

if __name__ == "__main__":
    print("🚀 SCALED ENHANCED RL TRAINING LAUNCHER")
    print("=" * 60)

    # Check system status
    if not show_system_status():
        print("❌ System check failed. Please ensure all files are present.")
        sys.exit(1)

    print("✅ System ready for scaled training!")
    print()

    main()