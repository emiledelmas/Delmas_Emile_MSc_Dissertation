#!/usr/bin/env python3
"""
Reproducibility Validation: Run multiple Episode 2 Optimal tests to confirm consistency.

This script will:
1. Run 5 Episode 2 Optimal tests
2. Measure variance in improvement percentages
3. Establish confidence intervals
4. Validate the reproducibility of our breakthrough
"""

import subprocess
import os
import time
import re
import statistics
from datetime import datetime

def run_reproducibility_validation():
    print("🔬 REPRODUCIBILITY VALIDATION")
    print("=" * 50)
    print("🎯 Running 5 Episode 2 Optimal tests to validate consistency")
    print("📊 Target: Confirm 11.0% ± 2% improvement range")
    print("⏱️  Expected duration: 30-40 minutes total")
    print("")

    # Set up environment
    env = os.environ.copy()
    env['PATH'] = "/home/veksor/miniconda3/envs/ppo/bin:" + env.get('PATH', '')

    results = []

    for run_num in range(1, 6):
        print(f"🚀 VALIDATION RUN {run_num}/5")
        print("-" * 30)

        start_time = time.time()

        try:
            # Run Episode 2 Optimal test
            process = subprocess.Popen([
                "python", "run_episode_2_optimal.py"
            ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
               universal_newlines=True, env=env, bufsize=1)

            best_improvement = 0.0
            final_improvement = 0.0
            episode_count = 0

            print(f"   Starting run {run_num}...")

            for line in process.stdout:
                # Track episodes and improvements (less verbose)
                if "Episode" in line and ("completed" in line or ":" in line):
                    episode_count += 1

                # Look for improvement percentages
                if "improvement" in line and "%" in line:
                    try:
                        match = re.search(r'(\d+\.?\d*)%', line)
                        if match:
                            improvement = float(match.group(1))
                            if improvement > best_improvement:
                                best_improvement = improvement

                    except:
                        pass

                # Look for final summary
                if "Overall improvement:" in line:
                    try:
                        match = re.search(r'(\d+\.?\d*)%', line)
                        if match:
                            final_improvement = float(match.group(1))
                    except:
                        pass

                # Look for training completion
                if "TRAINING SUMMARY" in line:
                    break

            process.wait()
            end_time = time.time()
            duration = (end_time - start_time) / 60

            if process.returncode == 0:
                improvement = final_improvement if final_improvement > 0 else best_improvement
                results.append({
                    'run': run_num,
                    'improvement': improvement,
                    'duration': duration,
                    'episodes': episode_count,
                    'status': 'SUCCESS'
                })

                print(f"   ✅ Run {run_num}: {improvement:.1f}% improvement in {duration:.1f} min")
            else:
                results.append({
                    'run': run_num,
                    'improvement': 0.0,
                    'duration': duration,
                    'episodes': episode_count,
                    'status': 'FAILED'
                })
                print(f"   ❌ Run {run_num}: FAILED (return code {process.returncode})")

        except KeyboardInterrupt:
            print(f"\n⏹️  Validation interrupted at run {run_num}")
            break
        except Exception as e:
            print(f"   ❌ Run {run_num}: ERROR - {e}")
            results.append({
                'run': run_num,
                'improvement': 0.0,
                'duration': 0.0,
                'episodes': 0,
                'status': 'ERROR'
            })

        print("")

    # Analyze results
    analyze_reproducibility_results(results)

def analyze_reproducibility_results(results):
    """Analyze the reproducibility validation results."""

    print("📊 REPRODUCIBILITY ANALYSIS")
    print("=" * 50)

    # Filter successful runs
    successful_runs = [r for r in results if r['status'] == 'SUCCESS' and r['improvement'] > 0]

    if not successful_runs:
        print("❌ No successful runs - reproducibility validation failed")
        return

    improvements = [r['improvement'] for r in successful_runs]
    durations = [r['duration'] for r in successful_runs]

    # Calculate statistics
    mean_improvement = statistics.mean(improvements)
    std_improvement = statistics.stdev(improvements) if len(improvements) > 1 else 0
    min_improvement = min(improvements)
    max_improvement = max(improvements)

    mean_duration = statistics.mean(durations)

    print(f"📈 IMPROVEMENT STATISTICS:")
    print(f"   Successful runs: {len(successful_runs)}/{len(results)}")
    print(f"   Mean improvement: {mean_improvement:.1f}%")
    print(f"   Standard deviation: {std_improvement:.1f}%")
    print(f"   Range: {min_improvement:.1f}% - {max_improvement:.1f}%")
    print(f"   Average duration: {mean_duration:.1f} minutes")
    print("")

    # Detailed results table
    print("📋 DETAILED RESULTS:")
    print("Run | Improvement | Duration | Status")
    print("----|-------------|----------|--------")
    for r in results:
        status_icon = "✅" if r['status'] == 'SUCCESS' else "❌"
        print(f" {r['run']}  |    {r['improvement']:5.1f}%   |  {r['duration']:5.1f}m  | {status_icon} {r['status']}")
    print("")

    # Reproducibility assessment
    print("🎯 REPRODUCIBILITY ASSESSMENT:")

    if len(successful_runs) >= 4:  # At least 80% success rate
        if std_improvement <= 2.0:  # Low variance
            if mean_improvement >= 9.0:  # Close to target
                print("   🏆 EXCELLENT: High reproducibility confirmed")
                print(f"   • {len(successful_runs)}/{len(results)} runs successful")
                print(f"   • Low variance (σ = {std_improvement:.1f}%)")
                print(f"   • Consistent performance near target")
                reproducibility_grade = "A"
            else:
                print("   ✅ GOOD: Reproducible but below target")
                print(f"   • Consistent results but mean < 9%")
                reproducibility_grade = "B"
        else:
            print("   ⚠️  MODERATE: High variance in results")
            print(f"   • High standard deviation (σ = {std_improvement:.1f}%)")
            reproducibility_grade = "C"
    else:
        print("   ❌ POOR: Low success rate")
        print(f"   • Only {len(successful_runs)}/{len(results)} runs successful")
        reproducibility_grade = "D"

    print("")

    # Confidence interval (if enough data)
    if len(improvements) >= 3:
        # 95% confidence interval (approximate)
        margin_of_error = 1.96 * (std_improvement / (len(improvements) ** 0.5))
        ci_lower = mean_improvement - margin_of_error
        ci_upper = mean_improvement + margin_of_error

        print(f"📊 95% CONFIDENCE INTERVAL:")
        print(f"   Expected improvement: {ci_lower:.1f}% - {ci_upper:.1f}%")
        print("")

    # Recommendations
    print("🚀 RECOMMENDATIONS:")

    if reproducibility_grade in ['A', 'B']:
        print("   ✅ DEPLOY: Results are sufficiently reproducible")
        print("   • Proceed with policy documentation")
        print("   • Ready for production testing")
        print("   • Consider model saving for deployment")
    elif reproducibility_grade == 'C':
        print("   ⚠️  INVESTIGATE: High variance needs attention")
        print("   • Run additional tests to understand variance")
        print("   • Consider hyperparameter fine-tuning")
        print("   • May need longer training or different stopping criteria")
    else:
        print("   ❌ REVISE: Low success rate requires investigation")
        print("   • Check environment setup and dependencies")
        print("   • Verify hyperparameter configuration")
        print("   • Consider alternative training strategies")

    # Save results
    save_reproducibility_report(results, {
        'mean_improvement': mean_improvement,
        'std_improvement': std_improvement,
        'success_rate': len(successful_runs) / len(results),
        'grade': reproducibility_grade
    })

def save_reproducibility_report(results, summary):
    """Save detailed reproducibility report."""

    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    report_content = f"""# Reproducibility Validation Report

## Summary
- **Date**: {timestamp}
- **Test Type**: Episode 2 Optimal Reproducibility
- **Runs Completed**: {len(results)}
- **Success Rate**: {summary['success_rate']:.1%}
- **Mean Improvement**: {summary['mean_improvement']:.1f}%
- **Standard Deviation**: {summary['std_improvement']:.1f}%
- **Reproducibility Grade**: {summary['grade']}

## Detailed Results

| Run | Improvement (%) | Duration (min) | Status |
|-----|----------------|----------------|---------|
"""

    for r in results:
        report_content += f"| {r['run']} | {r['improvement']:.1f} | {r['duration']:.1f} | {r['status']} |\n"

    report_content += f"""

## Statistical Analysis

### Performance Metrics
- **Target**: 11.0% improvement
- **Achieved Mean**: {summary['mean_improvement']:.1f}%
- **Variance**: {summary['std_improvement']:.1f}%
- **Range**: {min([r['improvement'] for r in results if r['improvement'] > 0]):.1f}% - {max([r['improvement'] for r in results if r['improvement'] > 0]):.1f}%

### Reproducibility Assessment
- **Grade**: {summary['grade']}
- **Success Rate**: {summary['success_rate']:.1%}
- **Consistency**: {'High' if summary['std_improvement'] <= 2.0 else 'Moderate' if summary['std_improvement'] <= 4.0 else 'Low'}

## Conclusions

Based on {len(results)} validation runs, the Episode 2 Optimal configuration shows:

1. **Reproducibility**: {'Excellent' if summary['grade'] == 'A' else 'Good' if summary['grade'] == 'B' else 'Moderate' if summary['grade'] == 'C' else 'Poor'}
2. **Performance**: {'Meets target' if summary['mean_improvement'] >= 9.0 else 'Below target but significant'}
3. **Consistency**: {'Low variance' if summary['std_improvement'] <= 2.0 else 'High variance'}

## Recommendations

{'✅ READY FOR DEPLOYMENT' if summary['grade'] in ['A', 'B'] else '⚠️ NEEDS FURTHER INVESTIGATION' if summary['grade'] == 'C' else '❌ REQUIRES MAJOR REVISION'}

---

*Generated on {timestamp}*
*Source: Reproducibility Validation Test*
"""

    with open('reproducibility_validation_report.md', 'w') as f:
        f.write(report_content)

    print(f"📄 Detailed report saved to 'reproducibility_validation_report.md'")

if __name__ == "__main__":
    run_reproducibility_validation()