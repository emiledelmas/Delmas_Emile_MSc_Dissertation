#!/usr/bin/env python3
"""
Quick analysis of recent WandB training runs
"""

import wandb
import pandas as pd
from datetime import datetime, timedelta

def analyze_recent_runs():
    print('🔍 RECENT TRAINING ANALYSIS')
    print('='*50)

    # Check latest runs
    api = wandb.Api()
    runs = api.runs('emile-delmas-trinity-college-dublin/SCALED-Enhanced-Traffic-RL')

    print(f'📊 Found {len(runs)} total runs')

    # Get recent runs (last 5)
    recent_runs = runs[:5]

    for i, run in enumerate(recent_runs):
        print(f'\n🚀 Run {i+1}: {run.name}')
        print(f'   Status: {run.state}')
        print(f'   Created: {run.created_at}')

        # Get summary metrics
        summary = run.summary
        print(f'   Episodes: {summary.get("total_episode", "unknown")}')
        print(f'   Best Reward: {summary.get("final/best_reward", "unknown")}')
        print(f'   Time: {summary.get("final/time_hours", "unknown")} hours')

        # Show key final metrics if available
        if 'reward' in summary:
            print(f'   Final Reward: {summary["reward"]:.2f}')
        if 'departures' in summary:
            print(f'   Final Departures: {summary["departures"]}')
        if 'variance' in summary:
            print(f'   Final Variance: {summary["variance"]:.1f}')
        if 'revenue' in summary:
            print(f'   Final Revenue: ${summary["revenue"]:.1f}')

        # Check if this was our recent successful run
        if summary.get("final/episodes") == 80:
            print(f'   ✅ THIS IS OUR RECENT SUCCESSFUL RUN!')
            print(f'   🎯 Performance Summary:')
            print(f'      • Total Episodes: {summary.get("final/episodes")}')
            print(f'      • Training Time: {summary.get("final/time_hours", 0):.1f} hours')
            print(f'      • Best Reward: {summary.get("final/best_reward", 0):.2f}')
            print(f'      • Final Phase: {summary.get("phase", "unknown")}')

if __name__ == "__main__":
    analyze_recent_runs()