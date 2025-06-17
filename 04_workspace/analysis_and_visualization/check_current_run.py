#!/usr/bin/env python3
"""
Quick analysis of a specific or the most recent WandB training run.
Can analyze active or completed runs.
"""

import wandb
import pandas as pd
import numpy as np
import argparse
from datetime import datetime

def analyze_run(run_id=None):
    """
    Fetches and analyzes a specific run by ID, or the latest run if no ID is given.
    """
    print('📈 WANDB RUN ANALYSIS')
    print('='*50)

    try:
        api = wandb.Api()
        run = None

        if run_id:
            try:
                # Fetch a specific run by its ID
                path = f'emile-delmas-trinity-college-dublin/SCALED-Enhanced-Traffic-RL/{run_id}'
                run = api.run(path)
                print(f"🚀 Found specified run: {run.name} (ID: {run.id})")
            except Exception as e:
                print(f"❌ Could not find run with ID '{run_id}'. Please check the ID.")
                print(f"   Error: {e}")
                return
        else:
            # No ID provided, find the latest run (either active or finished)
            runs = api.runs('emile-delmas-trinity-college-dublin/SCALED-Enhanced-Traffic-RL')
            if not runs:
                print("❌ No runs found in the project.")
                return
            run = runs[0]
            print(f"🚀 Found latest run: {run.name} (ID: {run.id})")

        print(f"   State: {run.state}")
        start_time = datetime.fromisoformat(run.created_at)

        if run.state == 'running':
            runtime_seconds = (datetime.now(start_time.tzinfo) - start_time).total_seconds()
            print(f"   Started: {run.created_at}")
            print(f"   Runtime: {runtime_seconds/3600:.2f} hours so far")
        else:
            finished_at = run.summary.get('finished_at', run.created_at)
            print(f"   Finished: {finished_at}")
            print(f"   Total Runtime: {run.summary.get('final/time_hours', run.summary.get('_runtime', 0)/3600):.2f} hours")

        print('-'*50)

        # Get the full history of the run
        history = run.history()

        if history.empty:
            print("⏳ Run has started, but no metrics have been logged yet. Please wait a bit.")
            return

        print("\n📊 OVERALL PERFORMANCE TRENDS:")
        if 'reward' in history.columns:
            rewards = history['reward'].dropna()
            if not rewards.empty:
                print(f"   - Episodes Logged:    {len(rewards)}")
                print(f"   - Max Reward so far:    {rewards.max():.2f}")
                print(f"   - Current Reward:       {rewards.iloc[-1]:.2f}")
                if len(rewards) > 10:
                    rolling_avg = rewards.rolling(window=10).mean().iloc[-1]
                    print(f"   - Reward (10ep avg):  {rolling_avg:.2f}")

        print("\n🚦 PERFORMANCE PER PHASE:")
        if 'phase' in history.columns:
            # Group by phase and get the latest metrics for each
            phases = history.groupby('phase')
            for phase_name, phase_df in phases:
                print(f"\n   🔹 Phase: {phase_name.upper()}")

                phase_rewards = phase_df['reward'].dropna()
                if not phase_rewards.empty:
                    print(f"     - Episodes in Phase: {len(phase_rewards)}")
                    print(f"     - Avg Reward: {phase_rewards.mean():.2f}")
                    print(f"     - Max Reward: {phase_rewards.max():.2f}")

                # Display latest detailed metrics for the phase
                latest_metrics = phase_df.iloc[-1]
                departures = latest_metrics.get('departures')
                variance = latest_metrics.get('variance')
                revenue = latest_metrics.get('revenue')

                if departures is not None:
                    print(f"     - Latest Departures: {int(departures)}")
                if variance is not None:
                    print(f"     - Latest Variance:   {variance:.1f}")
                if revenue is not None:
                    print(f"     - Latest Revenue:    ${revenue:.1f}")
        else:
            print("   - Phase data not available yet.")

        print('\n' + '='*50)
        print("✅ Analysis complete.")

    except Exception as e:
        print(f"❌ An error occurred: {e}")
        print("   Please ensure you are logged into WandB (`wandb login`) and the project path is correct.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Analyze a specific WandB run.')
    parser.add_argument('--id', type=str, help='The ID of the wandb run to analyze (e.g., rnzxvibi).')
    args = parser.parse_args()

    analyze_run(run_id=args.id)