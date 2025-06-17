#!/usr/bin/env python3
"""
Analyze the final MORL sweep results.
"""

import wandb

def main():
    api = wandb.Api()
    runs = api.runs('MORL-DynamicTolling')

    target_runs = [
        'golden-sweep-10', 'crisp-sweep-9', 'autumn-sweep-8', 'fast-sweep-7',
        'exalted-sweep-6', 'stellar-sweep-5', 'firm-sweep-4', 'likely-sweep-3',
        'fresh-sweep-2', 'true-sweep-1'
    ]

    found = [r for r in runs if r.name in target_runs]
    found.sort(key=lambda x: target_runs.index(x.name))

    print('🔬 FINAL MORL SWEEP ANALYSIS')
    print('=' * 80)
    print(f'Analyzing {len(found)}/{len(target_runs)} completed runs')
    print()

    # Collect data for analysis
    results = []
    for r in found:
        data = {
            'name': r.name,
            'state': r.state,
            'episodes': r.summary.get('final_summary/total_episodes', 0),
            'improvement': r.summary.get('final_summary/overall_improvement_pct', 0),
            'performance_class': r.summary.get('final_summary/performance_class', 'N/A'),
            'revenue': r.summary.get('revenue/total_revenue', 0),
            'variance': r.summary.get('final_summary/best_demand_variance', 0),
            'baseline_variance': r.summary.get('final_summary/baseline_demand_variance', 0),
            'alpha': r.config.get('alpha', 0),
            'beta': r.config.get('beta', 0),
            'gamma': r.config.get('gamma_penalty', 0),
            'reward_mean': r.summary.get('morl/reward_mean', 0),
            'actor_lr': r.config.get('actor_lr', 0),
            'episodes_completed': r.summary.get('final_summary/total_episodes', 0)
        }
        results.append(data)

    # Print detailed results
    print('📊 INDIVIDUAL RUN RESULTS:')
    print('-' * 80)
    for r in results:
        print(f"🎯 {r['name']}:")
        print(f"   State: {r['state']}")
        print(f"   Episodes: {r['episodes']}")
        print(f"   MORL Config: α={r['alpha']}, β={r['beta']}, γ={r['gamma']}")
        print(f"   Improvement: {r['improvement']:.2f}%")
        print(f"   Performance: {r['performance_class']}")
        print(f"   Revenue: €{r['revenue']:.0f}")
        print(f"   Variance: {r['baseline_variance']:.1f} → {r['variance']:.1f}")
        print(f"   Mean Reward: {r['reward_mean']:.3f}")
        print()

    # Analysis
    successful_runs = [r for r in results if r['state'] == 'finished']

    print(f'📈 SUMMARY ANALYSIS:')
    print('-' * 80)
    print(f"✅ Successful runs: {len(successful_runs)}/{len(results)}")

    if successful_runs:
        # Best performers
        best_improvement = max(successful_runs, key=lambda x: x['improvement'])
        best_revenue = max(successful_runs, key=lambda x: x['revenue'])
        best_reward = max(successful_runs, key=lambda x: x['reward_mean'])

        print(f"🏆 Best improvement: {best_improvement['name']} ({best_improvement['improvement']:.2f}%)")
        print(f"💰 Highest revenue: {best_revenue['name']} (€{best_revenue['revenue']:.0f})")
        print(f"🎖️ Highest reward: {best_reward['name']} ({best_reward['reward_mean']:.3f})")

        # MORL analysis
        avg_improvement = sum(r['improvement'] for r in successful_runs) / len(successful_runs)
        avg_revenue = sum(r['revenue'] for r in successful_runs) / len(successful_runs)

        print(f"📊 Average improvement: {avg_improvement:.2f}%")
        print(f"📊 Average revenue: €{avg_revenue:.0f}")

        # Alpha/Beta analysis
        print()
        print('🔍 MORL OBJECTIVE ANALYSIS:')
        print('-' * 40)
        for r in successful_runs:
            alpha_focus = "Traffic" if r['alpha'] >= 1.0 else "Balanced"
            beta_focus = "High Revenue" if r['beta'] >= 0.05 else "Low Revenue"
            print(f"{r['name']}: {alpha_focus} + {beta_focus} → {r['improvement']:.1f}% improvement, €{r['revenue']:.0f}")

if __name__ == "__main__":
    main()