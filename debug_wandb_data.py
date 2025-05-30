#!/usr/bin/env python3
"""
Debug wandb data to see what's actually available in our runs.
"""

import wandb

def debug_wandb_data():
    print("🔍 DEBUGGING WANDB DATA")
    print("=" * 50)

    # Initialize wandb API
    api = wandb.Api()

    # Get runs from the project
    project = "SUMO-PPO-DynamicTolls-Debug"
    runs = api.runs(project)

    print(f"📊 Found {len(list(runs))} runs in project '{project}'")

    # Reset the iterator
    runs = api.runs(project)

    # Look at the first few runs
    for i, run in enumerate(runs[:3]):
        print(f"\n🔍 RUN {i+1}: {run.name}")
        print(f"   State: {run.state}")
        print(f"   Created: {run.created_at}")

        # Get summary metrics
        summary = run.summary
        improvement = summary.get("final_summary/overall_improvement_pct", 0)
        print(f"   Improvement: {improvement:.1f}%")

        # Get history
        try:
            history = run.history(pandas=False)
            if history:
                print(f"   History length: {len(history)} episodes")

                # Show available columns from first episode
                if len(history) > 0:
                    first_episode = history[0]
                    all_keys = list(first_episode.keys())

                    print(f"   Total columns: {len(all_keys)}")

                    # Look for demand columns
                    demand_keys = [k for k in all_keys if 'demand' in k.lower()]
                    print(f"   Demand columns ({len(demand_keys)}): {demand_keys[:10]}...")

                    # Look for policy/toll columns
                    policy_keys = [k for k in all_keys if 'policy' in k.lower() or 'toll' in k.lower()]
                    print(f"   Policy columns ({len(policy_keys)}): {policy_keys[:10]}...")

                    # Look for slot columns
                    slot_keys = [k for k in all_keys if 'slot' in k.lower()]
                    print(f"   Slot columns ({len(slot_keys)}): {slot_keys[:10]}...")

                    # Show some actual data
                    if demand_keys:
                        print(f"   Sample demand data: {first_episode.get(demand_keys[0], 'N/A')}")
                    if policy_keys:
                        print(f"   Sample policy data: {first_episode.get(policy_keys[0], 'N/A')}")
            else:
                print(f"   No history data available")

        except Exception as e:
            print(f"   Error getting history: {e}")

        if i == 0:  # Show more detail for the first run
            print(f"\n   📋 ALL COLUMNS IN FIRST EPISODE:")
            if history and len(history) > 0:
                all_keys = sorted(list(history[0].keys()))
                for j, key in enumerate(all_keys):
                    if j < 50:  # Show first 50 columns
                        value = history[0].get(key, 'N/A')
                        print(f"      {j+1:2d}. {key}: {value}")
                    elif j == 50:
                        print(f"      ... and {len(all_keys) - 50} more columns")
                        break

if __name__ == "__main__":
    debug_wandb_data()