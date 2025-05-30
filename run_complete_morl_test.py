#!/usr/bin/env python3
"""
Complete MORL Test - Run the clean implementation for meaningful results.
This script shows how to run the MORL system to completion and get real results.
"""

import sys
import os
import time
sys.path.append(os.getcwd())

from ppo_sumo import main

def run_complete_morl_test():
    """Run a complete MORL test that will actually finish episodes and show results."""

    print("🎯 Complete MORL Test - Clean Implementation")
    print("=" * 60)
    print("This will run a full MORL experiment to completion.")
    print("Expected time: 5-10 minutes for meaningful results.")
    print("")

    # Ask user which configuration to run
    configs = [
        {
            "name": "Pure Traffic Smoothing",
            "alpha": 1.0,
            "beta": 0.0,
            "gamma": 0.0,
            "description": "Original objective - minimize demand variance"
        },
        {
            "name": "Balanced MORL",
            "alpha": 1.0,
            "beta": 0.05,
            "gamma": 0.01,
            "description": "Balance traffic smoothing with light revenue generation"
        },
        {
            "name": "Revenue Focus",
            "alpha": 0.5,
            "beta": 0.1,
            "gamma": 0.01,
            "description": "Focus on revenue generation with moderate smoothing"
        }
    ]

    print("Available MORL configurations:")
    for i, config in enumerate(configs, 1):
        print(f"  {i}. {config['name']}: {config['description']}")
        print(f"     α={config['alpha']}, β={config['beta']}, γ={config['gamma']}")

    print("")
    choice = input("Select configuration (1-3) or press Enter for Balanced MORL: ").strip()

    if choice == "1":
        selected = configs[0]
    elif choice == "3":
        selected = configs[2]
    else:
        selected = configs[1]  # Default to balanced

    print(f"\n🚀 Running: {selected['name']}")
    print(f"   Parameters: α={selected['alpha']}, β={selected['beta']}, γ={selected['gamma']}")
    print(f"   Description: {selected['description']}")
    print("")
    print("⏱️ This will take several minutes to complete...")
    print("   You'll see regular progress updates as episodes complete.")
    print("   Watch for 'DEBUG: About to extract demand data' messages")
    print("")

    start_time = time.time()

    try:
        # Run with longer training for complete results
        print("Starting training...")
        main(
            debug=True,
            experiment_name=f"Complete_MORL_{selected['name'].replace(' ', '_')}",
            alpha=selected['alpha'],
            beta=selected['beta'],
            gamma_penalty=selected['gamma']
        )

        elapsed = time.time() - start_time
        print(f"\n✅ Training completed in {elapsed/60:.1f} minutes!")

    except KeyboardInterrupt:
        elapsed = time.time() - start_time
        print(f"\n⏹️ Training interrupted after {elapsed/60:.1f} minutes")
        print("   Any completed episodes will still be logged to wandb")

    except Exception as e:
        elapsed = time.time() - start_time
        print(f"\n❌ Training failed after {elapsed/60:.1f} minutes: {e}")

    print("\n📊 Next steps:")
    print("1. Check your wandb dashboard for detailed results:")
    print("   https://wandb.ai/your-username/MORL-DynamicTolling-Debug")
    print("2. Look for metrics like:")
    print("   • demand/variance - how smooth the traffic is")
    print("   • demand/total_departures - total vehicles")
    print("   • policy/slot_*_toll - toll values per time slot")
    print("   • comparison/variance_improvement_pct - % improvement")
    print("")
    print("🎯 Key MORL Insights to Look For:")
    print("   • How different α, β, γ values affect toll strategies")
    print("   • Trade-offs between variance reduction and revenue")
    print("   • Which time slots get tolls and why")
    print("   • Overall traffic smoothing effectiveness")

def show_morl_equation():
    """Show the MORL reward equation and explain parameters."""

    print("\n📖 MORL Reward Function Explanation:")
    print("=" * 40)
    print("")
    print("reward = -α × variance + β × revenue - γ × penalty")
    print("")
    print("Where:")
    print("• α (alpha): Weight for traffic smoothing")
    print("  - Higher α = prioritize variance reduction")
    print("  - Typical values: 0.5 - 1.5")
    print("")
    print("• β (beta): Weight for revenue generation")
    print("  - Higher β = prioritize toll revenue")
    print("  - Typical values: 0.0 - 0.1")
    print("")
    print("• γ (gamma): Weight for excessive toll penalty")
    print("  - Higher γ = prevent unreasonably high tolls")
    print("  - Typical values: 0.0 - 0.05")
    print("")
    print("Example configurations:")
    print("• Pure smoothing: α=1.0, β=0.0, γ=0.0")
    print("• Balanced approach: α=1.0, β=0.05, γ=0.01")
    print("• Revenue focused: α=0.5, β=0.1, γ=0.01")

if __name__ == "__main__":
    show_morl_equation()
    print("")
    response = input("Run complete MORL test? (y/N): ").strip().lower()

    if response in ['y', 'yes']:
        run_complete_morl_test()
    else:
        print("Test cancelled. Use 'python run_complete_morl_test.py' to run later.")