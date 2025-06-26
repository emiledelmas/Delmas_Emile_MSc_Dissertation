#!/usr/bin/env python3
"""
Get Latest Sweep Results and Best Parameters

This script retrieves the most recent hyperparameter sweep results from wandb
and displays the best performing configurations with their metrics.
"""

import wandb
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json

def get_latest_sweep_results(project_name="optimized-rl-traffic-sweep", entity_name=None):
    """
    Retrieve the latest sweep results from wandb.

    Args:
        project_name: The wandb project name
        entity_name: Your wandb username/entity (optional)
    """

    print("🔍 RETRIEVING LATEST SWEEP RESULTS")
    print("=" * 60)

    # Initialize wandb API
    api = wandb.Api()

    # Construct project path
    if entity_name:
        project_path = f"{entity_name}/{project_name}"
    else:
        project_path = project_name

    print(f"📊 Project: {project_path}")

    try:
        # Get all runs from the project (including sweep runs)
        runs = api.runs(project_path)

        if not runs:
            print("❌ No runs found in this project!")
            return None, None

        # Convert to list and filter for completed runs
        all_runs = list(runs)
        print(f"🔍 Found {len(all_runs)} total run(s)")

        # Filter for completed runs that have sweep configuration
        completed_runs = []
        sweep_runs = []

        for run in all_runs:
            if run.state == "finished":
                completed_runs.append(run)
                # Check if this run was part of a sweep
                if run.sweep is not None:
                    sweep_runs.append(run)

        print(f"✅ {len(completed_runs)} completed runs, {len(sweep_runs)} from sweeps")

        if not completed_runs:
            print("❌ No completed runs found!")
            return None, None

        # If we have sweep runs, use those; otherwise use all completed runs
        runs_to_analyze = sweep_runs if sweep_runs else completed_runs

        if sweep_runs:
            print(f"📈 Analyzing {len(sweep_runs)} sweep runs")

            # Get sweep information from the first sweep run
            sweep_info = sweep_runs[0].sweep
            print(f"📊 Latest sweep: {sweep_info.id if sweep_info else 'Unknown'}")
        else:
            print(f"📈 No sweep runs found, analyzing all {len(completed_runs)} completed runs")

        # Analyze runs
        return analyze_runs(runs_to_analyze)

    except Exception as e:
        print(f"❌ Error retrieving results: {e}")
        print("💡 Make sure you're logged into wandb: `wandb login`")
        print("💡 Check that the project name is correct")
        print("💡 Ensure you have access to the project")
        return None, None

def analyze_runs(runs):
    """Analyze the runs and find the best configurations."""

    print(f"\n📊 ANALYZING {len(runs)} RUNS")
    print("=" * 60)

    # Collect run data
    run_data = []

    for run in runs:
        # Get run summary and config
        summary = run.summary
        config = run.config

        # Extract key metrics (handle missing values gracefully)
        run_info = {
            'run_id': run.id,
            'run_name': run.name,
            'state': run.state,
            'duration': summary.get('_runtime', summary.get('_wandb', {}).get('runtime', 0)),
            'created_at': run.created_at,

            # Performance metrics - try different possible names
            'best_quick_score': summary.get('best_quick_score',
                                          summary.get('final_best_quick_score',
                                          summary.get('quick_eval_score',
                                          summary.get('eval/overall_improvement', -999)))),
            'quick_eval_reward': summary.get('quick_eval_reward',
                                           summary.get('training_reward', 0)),
            'final_episodes': summary.get('episode',
                                        summary.get('final_summary/total_episodes', 0)),

            # PPO hyperparameters
            'actor_lr': config.get('actor_lr', 0),
            'critic_lr': config.get('critic_lr', 0),
            'gamma': config.get('gamma', 0),
            'lamb': config.get('lamb', config.get('lam', 0)),
            'eps_clip': config.get('eps_clip', 0),
            'K_epochs': config.get('K_epochs', config.get('k_epochs', 0)),
            'num_cells': config.get('num_cells', config.get('hidden_dim', 0)),
            'layer_num': config.get('layer_num', 0),
            'memory_size': config.get('memory_size', 0),
            'minibatch_size': config.get('minibatch_size', 0),
            'c1': config.get('c1', 0),
            'c2': config.get('c2', 0),
            'max_grad_norm': config.get('max_grad_norm', 0),
            'early_stop': config.get('early_stop', True),
            'kl_threshold': config.get('kl_threshold', 0),

            # Environment parameters
            'minimum_toll_price': config.get('minimum_toll_price', 0),
            'max_toll_change': config.get('max_toll_change', 0),
            'peak_reduction_weight': config.get('peak_reduction_weight', 0),
            'toll_penalty_weight': config.get('toll_penalty_weight', 0),
            'baseline_peak': config.get('baseline_peak', 0),
            'training_duration_hours': config.get('training_duration_hours', 0),

            # Additional metrics that might be present
            'total_reward': summary.get('total_reward', 0),
            'variance_improvement': summary.get('variance_improvement_pct', 0),
            'peak_reduction': summary.get('peak_reduction_pct', 0),
        }

        run_data.append(run_info)

    if not run_data:
        print("❌ No run data could be extracted!")
        return None, None

    # Convert to DataFrame for analysis
    df = pd.DataFrame(run_data)

    print(f"✅ Analyzed {len(df)} runs")

    # Determine the best performance metric to use
    perf_metrics = ['best_quick_score', 'variance_improvement', 'total_reward', 'quick_eval_reward']
    best_metric = None

    for metric in perf_metrics:
        if metric in df.columns and df[metric].max() > -900:  # Exclude placeholder values
            best_metric = metric
            break

    if not best_metric:
        print("❌ No valid performance metrics found!")
        return None, None

    print(f"📈 Using '{best_metric}' as performance metric")
    print(f"📊 Score range: {df[best_metric].min():.2f} to {df[best_metric].max():.2f}")
    print(f"⏱️  Runtime range: {df['duration'].min():.0f}s to {df['duration'].max():.0f}s")

    # Find best runs
    top_runs = df.nlargest(5, best_metric)

    print(f"\n🏆 TOP 5 PERFORMING RUNS:")
    print("=" * 60)

    for idx, (_, run) in enumerate(top_runs.iterrows(), 1):
        print(f"#{idx} {run['run_name']} (ID: {run['run_id']})")
        print(f"    🎯 {best_metric}: {run[best_metric]:.3f}")
        print(f"    📊 Episodes: {run['final_episodes']}")
        print(f"    ⏱️  Runtime: {run['duration']:.0f}s ({run['duration']/60:.1f}min)")
        print(f"    📅 Created: {run['created_at']}")
        print()

    # Get the absolute best run
    best_run = top_runs.iloc[0]

    print(f"🎯 BEST CONFIGURATION FOUND:")
    print("=" * 60)
    print(f"Run: {best_run['run_name']} ({best_metric}: {best_run[best_metric]:.3f})")
    print()

    # Display parameters only if they exist and are non-zero
    print("🧠 PPO HYPERPARAMETERS:")
    if best_run['actor_lr'] > 0:
        print(f"   Learning Rates:")
        print(f"     actor_lr: {best_run['actor_lr']:.1e}")
        if best_run['critic_lr'] > 0:
            print(f"     critic_lr: {best_run['critic_lr']:.1e}")

    if best_run['gamma'] > 0:
        print(f"   Training:")
        print(f"     gamma: {best_run['gamma']:.3f}")
        if best_run['lamb'] > 0:
            print(f"     lambda: {best_run['lamb']:.3f}")
        if best_run['eps_clip'] > 0:
            print(f"     eps_clip: {best_run['eps_clip']:.3f}")
        if best_run['K_epochs'] > 0:
            print(f"     K_epochs: {best_run['K_epochs']}")

    if best_run['num_cells'] > 0:
        print(f"   Network:")
        print(f"     num_cells: {best_run['num_cells']}")
        if best_run['layer_num'] > 0:
            print(f"     layer_num: {best_run['layer_num']}")

    if best_run['memory_size'] > 0:
        print(f"   Buffer:")
        print(f"     memory_size: {best_run['memory_size']}")
        if best_run['minibatch_size'] > 0:
            print(f"     minibatch_size: {best_run['minibatch_size']}")

    if best_run['c1'] > 0 or best_run['c2'] > 0:
        print(f"   Loss Coefficients:")
        if best_run['c1'] > 0:
            print(f"     c1 (value): {best_run['c1']}")
        if best_run['c2'] > 0:
            print(f"     c2 (entropy): {best_run['c2']}")

    if best_run['max_grad_norm'] > 0 or best_run['kl_threshold'] > 0:
        print(f"   Optimization:")
        if best_run['max_grad_norm'] > 0:
            print(f"     max_grad_norm: {best_run['max_grad_norm']}")
        print(f"     early_stop: {best_run['early_stop']}")
        if best_run['kl_threshold'] > 0:
            print(f"     kl_threshold: {best_run['kl_threshold']}")

    # Environment parameters
    env_params_exist = any([
        best_run['minimum_toll_price'] > 0,
        best_run['max_toll_change'] > 0,
        best_run['peak_reduction_weight'] > 0,
        best_run['toll_penalty_weight'] > 0,
        best_run['baseline_peak'] > 0,
        best_run['training_duration_hours'] > 0
    ])

    if env_params_exist:
        print()
        print("🌍 ENVIRONMENT PARAMETERS:")
        if best_run['minimum_toll_price'] > 0:
            print(f"   minimum_toll_price: {best_run['minimum_toll_price']}")
        if best_run['max_toll_change'] > 0:
            print(f"   max_toll_change: {best_run['max_toll_change']}")
        if best_run['peak_reduction_weight'] > 0:
            print(f"   peak_reduction_weight: {best_run['peak_reduction_weight']}")
        if best_run['toll_penalty_weight'] > 0:
            print(f"   toll_penalty_weight: {best_run['toll_penalty_weight']}")
        if best_run['baseline_peak'] > 0:
            print(f"   baseline_peak: {best_run['baseline_peak']}")
        if best_run['training_duration_hours'] > 0:
            print(f"   training_duration_hours: {best_run['training_duration_hours']}")

    # Create configuration dict for easy copying
    best_config = {
        'performance_metric': best_metric,
        'performance_value': float(best_run[best_metric]),
        'run_name': best_run['run_name'],
        'run_id': best_run['run_id'],
        'ppo_params': {},
        'env_params': {},
        'performance': {
            'best_score': float(best_run[best_metric]),
            'runtime_minutes': float(best_run['duration'] / 60),
            'episodes_completed': int(best_run['final_episodes'])
        }
    }

    # Only add non-zero parameters
    ppo_params = [
        'actor_lr', 'critic_lr', 'gamma', 'lamb', 'eps_clip', 'K_epochs',
        'num_cells', 'layer_num', 'memory_size', 'minibatch_size',
        'c1', 'c2', 'max_grad_norm', 'kl_threshold'
    ]

    for param in ppo_params:
        if best_run[param] != 0:
            if param in ['early_stop']:
                best_config['ppo_params'][param] = bool(best_run[param])
            elif param in ['K_epochs', 'num_cells', 'layer_num', 'memory_size', 'minibatch_size']:
                best_config['ppo_params'][param] = int(best_run[param])
            else:
                best_config['ppo_params'][param] = float(best_run[param])

    # Add early_stop separately as it might be boolean
    best_config['ppo_params']['early_stop'] = bool(best_run['early_stop'])

    env_params = [
        'minimum_toll_price', 'max_toll_change', 'peak_reduction_weight',
        'toll_penalty_weight', 'baseline_peak', 'training_duration_hours'
    ]

    for param in env_params:
        if best_run[param] != 0:
            best_config['env_params'][param] = float(best_run[param])

    print(f"\n💾 CONFIGURATION JSON (for easy copying):")
    print("=" * 60)
    print(json.dumps(best_config, indent=2))

    # Save to file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"best_sweep_config_{timestamp}.json"

    with open(filename, 'w') as f:
        json.dump(best_config, f, indent=2)

    print(f"\n💾 Configuration saved to: {filename}")

    print(f"\n🚀 NEXT STEPS:")
    print("=" * 60)
    print("1. 📊 Use the best configuration for extended training")
    print("2. 🎯 Consider running longer episodes with these parameters")
    print("3. 🔍 Run full 24h evaluation with the best config")
    print("4. 📈 Fine-tune parameters around the best values if needed")
    print("5. 💾 Save the best model for production use")
    print(f"6. 🔗 View run details: https://wandb.ai/{best_run['run_id']}")

    return df, best_config

def get_project_list():
    """List available wandb projects to help find the right one."""

    print("🔍 AVAILABLE WANDB PROJECTS:")
    print("=" * 40)

    try:
        api = wandb.Api()
        entity = api.default_entity

        projects = list(api.projects(entity))

        for project in projects:
            print(f"📊 {project.name}")
            if hasattr(project, 'description') and project.description:
                print(f"   Description: {project.description}")
            print()

    except Exception as e:
        print(f"❌ Error listing projects: {e}")

def main():
    """Main function to retrieve and analyze sweep results."""

    print("🔍 LATEST SWEEP RESULTS ANALYZER")
    print("=" * 60)
    print("This script retrieves your most recent hyperparameter sweep results")
    print("and shows you the best performing configurations.")
    print()

    # Ask for project details
    print("📊 Project Configuration:")

    # Try common project names first
    common_projects = [
        "optimized-rl-traffic-sweep",
        "ppo-traffic-hyperparameter-sweep",
        "ppo-traffic-fast-sweep",
        "MORL-DynamicTolling"
    ]

    print("Common project names:")
    for i, proj in enumerate(common_projects, 1):
        print(f"  {i}. {proj}")
    print(f"  {len(common_projects) + 1}. Custom project name")
    print(f"  {len(common_projects) + 2}. List all my projects")

    choice = input(f"\nEnter choice (1-{len(common_projects) + 2}): ").strip()

    try:
        choice_num = int(choice)
        if 1 <= choice_num <= len(common_projects):
            project_name = common_projects[choice_num - 1]
        elif choice_num == len(common_projects) + 1:
            project_name = input("Enter project name: ").strip()
        elif choice_num == len(common_projects) + 2:
            get_project_list()
            project_name = input("Enter project name from the list above: ").strip()
        else:
            print("Invalid choice, using default")
            project_name = "optimized-rl-traffic-sweep"
    except ValueError:
        print("Invalid input, using default")
        project_name = "optimized-rl-traffic-sweep"

    entity_name = input("Enter your wandb username (or press Enter to use default): ").strip() or None

    # Get and analyze results
    df, best_config = get_latest_sweep_results(project_name, entity_name)

    if df is not None and best_config is not None:
        print(f"\n✅ Analysis complete! Best configuration saved and displayed above.")
        print(f"🎯 Ready to use the optimized parameters for your next training run!")
    else:
        print(f"\n❌ Could not retrieve sweep results. Please check:")
        print("1. Wandb login status: `wandb login`")
        print("2. Project name is correct")
        print("3. You have access to the project")
        print("4. The sweep has completed runs")

if __name__ == "__main__":
    main()