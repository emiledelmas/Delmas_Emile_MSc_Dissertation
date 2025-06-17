#!/usr/bin/env python3
"""
🚀 OPTIMIZED TRAINING LAUNCHER
Quick access to different optimized training configurations
"""

import sys
from optimized_training_system import OptimizedConfig, OptimizedTrainingSystem, TrainingPhase


def launch_quick_test():
    """Ultra-fast test to verify system works (15 minutes)"""
    print("🧪 LAUNCHING QUICK TEST")
    print("    Configuration: 2h episodes, 5 episodes/phase, 1 cycle")
    print("    Estimated time: ~15 minutes")

    config = OptimizedConfig(
        training_episode_hours=2.0,        # Very short for testing
        evaluation_episode_hours=4.0,      # Short evaluation too
        episodes_per_phase=5,              # Just 5 episodes per phase
        total_curriculum_cycles=1,         # Single cycle
        full_day_eval_frequency=3,         # Evaluate every 3rd episode
        quick_eval_frequency=2,            # Quick eval every 2nd episode
        memory_size=32,                    # Smaller memory
        minibatch_size=8                   # Smaller batches
    )

    system = OptimizedTrainingSystem(config)
    return system.run_optimized_training()


def launch_development():
    """Development configuration (1-2 hours)"""
    print("🔧 LAUNCHING DEVELOPMENT MODE")
    print("    Configuration: 4h episodes, 10 episodes/phase, 1 cycle")
    print("    Estimated time: ~1-2 hours")

    config = OptimizedConfig(
        training_episode_hours=4.0,        # Standard 4-hour episodes
        evaluation_episode_hours=12.0,     # Half-day evaluation
        episodes_per_phase=10,             # Moderate episode count
        total_curriculum_cycles=1,         # Single cycle for development
        full_day_eval_frequency=8,         # Full eval every 8th episode
        quick_eval_frequency=3             # Quick eval every 3rd episode
    )

    system = OptimizedTrainingSystem(config)
    return system.run_optimized_training()


def launch_production():
    """Production configuration (4-6 hours)"""
    print("🚀 LAUNCHING PRODUCTION MODE")
    print("    Configuration: 4h episodes, 25 episodes/phase, 2 cycles")
    print("    Estimated time: ~4-6 hours")

    # Use default config (already optimized for production)
    config = OptimizedConfig()

    system = OptimizedTrainingSystem(config)
    return system.run_optimized_training()


def launch_intensive():
    """Intensive training for best results (8-12 hours)"""
    print("💪 LAUNCHING INTENSIVE TRAINING")
    print("    Configuration: 6h episodes, 40 episodes/phase, 3 cycles")
    print("    Estimated time: ~8-12 hours")

    config = OptimizedConfig(
        training_episode_hours=6.0,        # Longer episodes for better learning
        evaluation_episode_hours=24.0,     # Full day evaluation
        episodes_per_phase=40,             # More episodes per phase
        total_curriculum_cycles=3,         # More cycles
        full_day_eval_frequency=20,        # Less frequent full eval
        quick_eval_frequency=5,            # Standard quick eval
        max_training_iterations=200,       # More PPO iterations
        memory_size=128,                   # Larger memory
        minibatch_size=32                  # Larger batches
    )

    system = OptimizedTrainingSystem(config)
    return system.run_optimized_training()


def launch_custom_test():
    """Custom configuration for specific testing needs"""
    print("🎛️ LAUNCHING CUSTOM TEST")
    print("    Configuration: Focused on morning rush hour only")
    print("    Estimated time: ~30 minutes")

    config = OptimizedConfig(
        training_episode_hours=3.0,        # 3-hour episodes
        evaluation_episode_hours=6.0,      # 6-hour evaluation
        episodes_per_phase=8,              # 8 episodes per phase
        total_curriculum_cycles=1,         # Single cycle
        full_day_eval_frequency=6,         # Full eval every 6th episode
        quick_eval_frequency=3,            # Quick eval every 3rd episode

        # Focus only on morning rush for specialized training
        training_phases=[TrainingPhase.MORNING_RUSH_SHORT],

        # Optimized for shorter runtime
        memory_size=48,
        minibatch_size=12
    )

    system = OptimizedTrainingSystem(config)
    return system.run_optimized_training()


def show_comparison():
    """Show time comparison with original system"""
    print("\n📊 TIME COMPARISON: ORIGINAL VS OPTIMIZED")
    print("=" * 60)

    print("🐌 ORIGINAL SYSTEM:")
    print("   Training episodes: 50 × 24h = 1200 hours simulation")
    print("   Evaluation: Every 10 episodes × 24h = 120 hours simulation")
    print("   Total simulation time: ~1320 hours")
    print("   Real time estimate: 50-100 hours (with 24h episodes)")
    print("   Status: ❌ IMPRACTICAL")

    print("\n🚀 OPTIMIZED SYSTEM:")
    print("   Training episodes: 150 × 4h = 600 hours simulation")
    print("   Full evaluation: 10 × 24h = 240 hours simulation")
    print("   Quick evaluation: 30 × 4h = 120 hours simulation")
    print("   Total simulation time: ~960 hours")
    print("   Real time estimate: 4-6 hours")
    print("   Status: ✅ PRACTICAL")

    print("\n🎯 IMPROVEMENT:")
    print("   Speed improvement: ~10-20x faster")
    print("   Maintains full-day evaluation quality")
    print("   Enables practical hyperparameter tuning")
    print("   Allows daily training iterations")


def main():
    """Main launcher function"""
    print("🚀 OPTIMIZED RL TRAINING SYSTEM LAUNCHER")
    print("Choose your training configuration:")
    print()
    print("1. Quick Test (15 min) - Verify system works")
    print("2. Development (1-2 hours) - Development and debugging")
    print("3. Production (4-6 hours) - Standard training run")
    print("4. Intensive (8-12 hours) - Best results")
    print("5. Custom Test (30 min) - Morning rush focus")
    print("6. Show comparison - Original vs Optimized")
    print("7. Exit")

    while True:
        try:
            choice = input("\nEnter your choice (1-7): ").strip()

            if choice == "1":
                return launch_quick_test()
            elif choice == "2":
                return launch_development()
            elif choice == "3":
                return launch_production()
            elif choice == "4":
                return launch_intensive()
            elif choice == "5":
                return launch_custom_test()
            elif choice == "6":
                show_comparison()
                continue
            elif choice == "7":
                print("👋 Goodbye!")
                sys.exit(0)
            else:
                print("❌ Invalid choice. Please enter 1-7.")
                continue

        except KeyboardInterrupt:
            print("\n👋 Interrupted by user. Goodbye!")
            sys.exit(0)
        except Exception as e:
            print(f"❌ Error: {e}")
            continue


if __name__ == "__main__":
    main()