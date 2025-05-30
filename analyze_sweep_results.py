#!/usr/bin/env python3
"""
Script to analyze hyperparameter sweep results and find the best configuration.

This script helps you:
1. Download sweep results from wandb
2. Compare all runs systematically
3. Identify the best hyperparameters
4. Provide recommendations for next steps
"""

import wandb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_sweep_results(project_name="SUMO-PPO-DynamicTolls", entity_name=None):
    """
    Analyze all runs from a wandb sweep to find the best hyperparameters.
    """
    print("🔍 Analyzing Hyperparameter Sweep Results...")
    print("=" * 60)

    # Initialize wandb API
    api = wandb.Api()

    # Construct project path
    if entity_name:
        project_path = f"{entity_name}/{project_name}"
    else:
        project_path = project_name

    print(f"📊 Fetching runs from project: {project_path}")

    try:
        # Get all runs from the project
        runs = api.runs(project_path)
        print(f"✅ Found {len(runs)} runs")

        # Extract run data
        run_data = []

        for run in runs:
            # Skip runs that didn't complete properly
            if run.state != "finished":
                continue

            # Extract key metrics and hyperparameters
            summary = run.summary
            config = run.config

            run_info = {
                'run_id': run.id,
                'run_name': run.name,
                'state': run.state,
                'duration_minutes': (run.summary.get('_runtime', 0)) / 60,

                # Performance metrics
                'episodes_completed': summary.get('final_summary/total_episodes', 0),
                'final_demand_variance': summary.get('final_demand_variance', float('inf')),
                'best_demand_variance': summary.get('best_demand_variance', float('inf')),
                'baseline_demand_variance': summary.get('baseline_demand_variance', 0),
                'overall_improvement_pct': summary.get('overall_improvement_pct', 0),
                'performance_class': summary.get('performance_class', 'Unknown'),
                'training_consistency': summary.get('training_consistency', 0),

                # Hyperparameters
                'actor_lr': config.get('actor_lr', 0),
                'critic_lr': config.get('critic_lr', 0),
                'k_epochs': config.get('k_epochs', 0),
                'memory_size': config.get('memory_size', 0),
                'minibatch_size': config.get('minibatch_size', 0),
                'c1': config.get('c1', 0),
                'c2': config.get('c2', 0),
                'hidden_dim': config.get('hidden_dim', 0),
                'layer_num': config.get('layer_num', 0),
                'max_iterations': config.get('max_iterations', 0),
                'gamma': config.get('gamma', 0),
                'lam': config.get('lam', 0),
                'eps_clip': config.get('eps_clip', 0),

                # SUMO-specific parameters
                'sumo_driver_flexibility_prob': config.get('sumo_driver_flexibility_prob', 0),
                'sumo_max_toll_value': config.get('sumo_max_toll_value', 0),
            }

            run_data.append(run_info)

        # Convert to DataFrame for analysis
        df = pd.DataFrame(run_data)

        if df.empty:
            print("❌ No completed runs found!")
            return None

        print(f"📈 Analyzing {len(df)} completed runs...")

        # Basic statistics
        print(f"\n📊 Basic Statistics:")
        print(f"   Episodes completed: {df['episodes_completed'].min():.0f} - {df['episodes_completed'].max():.0f}")
        print(f"   Runtime: {df['duration_minutes'].min():.1f} - {df['duration_minutes'].max():.1f} minutes")
        print(f"   Improvement range: {df['overall_improvement_pct'].min():.1f}% - {df['overall_improvement_pct'].max():.1f}%")

        # Find best performing runs
        print(f"\n🏆 TOP 5 PERFORMING RUNS:")
        print("=" * 40)

        # Sort by improvement percentage (descending)
        top_runs = df.nlargest(5, 'overall_improvement_pct')

        for idx, (_, run) in enumerate(top_runs.iterrows(), 1):
            print(f"#{idx} Run: {run['run_name']}")
            print(f"    📈 Improvement: {run['overall_improvement_pct']:.2f}%")
            print(f"    📊 Episodes: {run['episodes_completed']:.0f}")
            print(f"    🎯 Final variance: {run['final_demand_variance']:.1f}")
            print(f"    ⚙️  Key params: lr={run['actor_lr']:.0e}, c1={run['c1']}, c2={run['c2']}")
            print(f"    🔗 Link: https://wandb.ai/{project_path}/runs/{run['run_id']}")
            print()

        # Hyperparameter analysis
        print(f"\n🔬 HYPERPARAMETER ANALYSIS:")
        print("=" * 40)

        # Correlation analysis
        numeric_cols = ['overall_improvement_pct', 'actor_lr', 'critic_lr', 'k_epochs',
                       'c1', 'c2', 'hidden_dim', 'layer_num', 'episodes_completed']

        corr_with_performance = df[numeric_cols].corr()['overall_improvement_pct'].sort_values(ascending=False)

        print("📈 Correlation with Performance (higher = better):")
        for param, corr in corr_with_performance.items():
            if param != 'overall_improvement_pct':
                strength = "🔴 Strong" if abs(corr) > 0.5 else "🟡 Moderate" if abs(corr) > 0.3 else "⚪ Weak"
                direction = "↗️ Positive" if corr > 0 else "↘️ Negative"
                print(f"   {param}: {corr:.3f} ({strength} {direction})")

        # Best hyperparameter values
        best_run = top_runs.iloc[0]
        print(f"\n🎯 BEST HYPERPARAMETER CONFIGURATION:")
        print("=" * 40)
        print(f"Run: {best_run['run_name']} ({best_run['overall_improvement_pct']:.2f}% improvement)")
        print(f"Learning rates: actor_lr={best_run['actor_lr']:.0e}, critic_lr={best_run['critic_lr']:.0e}")
        print(f"Training: k_epochs={best_run['k_epochs']:.0f}, memory_size={best_run['memory_size']:.0f}")
        print(f"Loss coefficients: c1={best_run['c1']}, c2={best_run['c2']}")
        print(f"Network: hidden_dim={best_run['hidden_dim']:.0f}, layer_num={best_run['layer_num']:.0f}")
        print(f"SUMO: flexibility={best_run['sumo_driver_flexibility_prob']}, max_toll={best_run['sumo_max_toll_value']}")

        # Recommendations
        print(f"\n💡 RECOMMENDATIONS:")
        print("=" * 40)

        if best_run['overall_improvement_pct'] > 5:
            print("✅ Excellent! Found configuration with >5% improvement")
            print("   → Use these hyperparameters for production runs")
        elif best_run['overall_improvement_pct'] > 2:
            print("🟡 Moderate success. Found >2% improvement")
            print("   → Consider running longer training with best config")
        else:
            print("⚠️  Limited improvement found")
            print("   → May need different approach (reward shaping, longer episodes)")

        # Check if any runs didn't complete enough episodes
        incomplete_runs = df[df['episodes_completed'] < 5]
        if len(incomplete_runs) > 0:
            print(f"⚠️  {len(incomplete_runs)} runs completed <5 episodes (may need longer training)")

        return df, best_run

    except Exception as e:
        print(f"❌ Error accessing wandb: {e}")
        print("💡 Tips:")
        print("   1. Make sure you're logged into wandb: wandb login")
        print("   2. Check your project name and entity")
        print("   3. Ensure runs have finished successfully")
        return None, None

def plot_sweep_analysis(df):
    """Create visualizations of the sweep results."""
    if df is None or df.empty:
        return

    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Plot 1: Improvement vs Learning Rate
        ax1 = axes[0, 0]
        ax1.scatter(df['actor_lr'], df['overall_improvement_pct'], alpha=0.7, s=60)
        ax1.set_xlabel('Actor Learning Rate')
        ax1.set_ylabel('Improvement %')
        ax1.set_title('Performance vs Learning Rate')
        ax1.set_xscale('log')

        # Plot 2: Improvement vs Episodes Completed
        ax2 = axes[0, 1]
        ax2.scatter(df['episodes_completed'], df['overall_improvement_pct'], alpha=0.7, s=60)
        ax2.set_xlabel('Episodes Completed')
        ax2.set_ylabel('Improvement %')
        ax2.set_title('Performance vs Training Length')

        # Plot 3: Distribution of improvements
        ax3 = axes[1, 0]
        ax3.hist(df['overall_improvement_pct'], bins=10, alpha=0.7, edgecolor='black')
        ax3.set_xlabel('Improvement %')
        ax3.set_ylabel('Number of Runs')
        ax3.set_title('Distribution of Performance')

        # Plot 4: Hyperparameter heatmap (top correlations)
        ax4 = axes[1, 1]
        param_cols = ['actor_lr', 'k_epochs', 'c1', 'c2', 'hidden_dim']
        if all(col in df.columns for col in param_cols):
            corr_matrix = df[param_cols + ['overall_improvement_pct']].corr()
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax4)
            ax4.set_title('Hyperparameter Correlations')

        plt.tight_layout()
        plt.savefig('sweep_analysis.png', dpi=150, bbox_inches='tight')
        plt.close()

        print(f"📊 Visualization saved as 'sweep_analysis.png'")

    except Exception as e:
        print(f"Could not create plots: {e}")

if __name__ == "__main__":
    # Run the analysis
    df, best_run = analyze_sweep_results()

    if df is not None:
        # Create visualizations
        plot_sweep_analysis(df)

        print(f"\n🚀 NEXT STEPS:")
        print("=" * 40)
        print("1. 📊 Check the wandb dashboard for detailed run comparisons")
        print("2. 🎯 Use the best hyperparameters for your next training run")
        print("3. 📈 Consider running longer training with the best config")
        print("4. 🔍 Analyze individual run details for insights")
    else:
        print("\n🔍 Manual Analysis Steps:")
        print("1. Go to your wandb dashboard")
        print("2. Look at the 'Sweeps' tab")
        print("3. Sort runs by 'overall_improvement_pct' (descending)")
        print("4. Check the hyperparameters of the top-performing runs")