# Workspace - Active Development Area

This is the main working directory containing the core implementation, experiments, and results.

## 🔧 Core Implementation

### Main Files
- **`ppo_sumo.py`** - Main PPO implementation for SUMO traffic simulation
- **`sumo_env.py`** - SUMO environment wrapper and interface
- **`ppo_buffer.py`** - PPO buffer implementation

### ITS/
Data and resources from the ITSC2020_CAV_impact study:
- Traffic simulation data
- Baseline scenarios
- Reference implementations

## 🧪 Subdirectories

### debug_and_experiments/
Development and testing scripts:
- `debug_wandb_data.py` - Weights & Biases debugging
- `minimal_ppo_test.py` - Minimal PPO testing
- `test_morl.py`, `quick_morl_test.py` - Multi-objective RL tests
- `validate_reproducibility.py` - Reproducibility validation
- Various experimental reward shaping and configuration tests

### analysis_and_visualization/
Analysis and plotting scripts:
- `analyze_optimal_policy.py` - Policy analysis tools
- `compare_baseline_vs_optimal.py` - Baseline comparisons
- `create_improvement_visualization.py` - Improvement visualizations
- `plot_baseline_demand.py` - Demand curve plotting
- `analyze_sweep_results.py` - Hyperparameter sweep analysis

### generated_outputs/
Generated files from experiments:
- **Images**: Policy visualizations, comparison plots, training curves
- **Data**: CSV files, JSON results, model checkpoints
- **Logs**: SUMO logs, training logs
- **Reports**: Markdown reports and analyses
- **wandb/**: Weights & Biases experiment tracking data

## 🚀 Quick Start

1. Main training: `python ppo_sumo.py`
2. Environment testing: `python sumo_env.py`
3. Debug wandb: `python debug_and_experiments/debug_wandb_data.py`
4. Analyze results: `python analysis_and_visualization/analyze_results.py`

## 📁 File Organization

- Keep core implementation files in the root of this directory
- Put experimental/debug scripts in `debug_and_experiments/`
- Put analysis scripts in `analysis_and_visualization/`
- Generated outputs automatically go to `generated_outputs/`