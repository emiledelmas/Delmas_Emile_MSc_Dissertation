# PPO Hyperparameter Sweep System

This system provides comprehensive hyperparameter optimization for your PPO traffic control agent using Weights & Biases (WandB) sweeps.

## 🎯 Overview

The hyperparameter sweep system explores the following PPO parameters:

### Core PPO Parameters
- **gamma** (0.95-0.999): Discount factor for future rewards
- **lamb** (0.9-0.98): GAE lambda for bias-variance tradeoff
- **eps_clip** (0.1-0.3): PPO clipping parameter
- **K_epochs** (3,4,5,6,8,10): Number of optimization epochs per update

### Learning Rates
- **actor_lr** (1e-5 to 1e-3): Actor network learning rate
- **critic_lr** (1e-5 to 5e-3): Critic network learning rate

### Network Architecture
- **num_cells** (128,256,512): Hidden layer size
- **layer_num** (3,4,5): Number of hidden layers

### Buffer & Batch Configuration
- **memory_size** (64,128,256,512): Rollout buffer size
- **minibatch_size** (16,32,64,128): Minibatch size for updates

### Loss Coefficients
- **c1** (0.5-2.0): Value loss coefficient
- **c2** (0.001-0.1): Entropy loss coefficient

### Training Configuration
- **training_duration_hours** (1.5,2.0,2.5,3.0): Episode duration
- **eval_frequency** (5,8,10,12,15): Full evaluation frequency

## 🚀 Quick Start

### 1. Test Single Configuration
First, test that everything works with a single configuration:

```bash
cd 04_workspace
python run_single_sweep.py
```

### 2. Run Hyperparameter Sweep
Launch the full sweep:

```bash
python ppo_hyperparameter_sweep.py
```

Choose from:
- **Quick Sweep**: 20 runs (~2-4 hours)
- **Standard Sweep**: 50 runs (~5-10 hours)
- **Comprehensive Sweep**: 100 runs (~10-20 hours)

### 3. Monitor Progress
- Check WandB dashboard: `https://wandb.ai/your-username/ppo-traffic-hyperparameter-sweep`
- Monitor the `eval/overall_improvement` metric
- Watch for convergence in the sweep

## 📊 Key Metrics

The sweep optimizes for `eval/overall_improvement`, which combines:
- **Variance Improvement %**: How much traffic variance is reduced
- **Peak Reduction %**: How much peak traffic is smoothed
- **Standard Deviation Improvement %**: Overall traffic flow consistency

Additional metrics tracked:
- `eval/variance_improvement_pct`
- `eval/peak_reduction_pct`
- `eval/cv_improvement_pct`
- `final/best_overall_improvement`

## 🔍 Analyzing Results

### In WandB Dashboard:
1. Go to your sweep page
2. Sort runs by `eval/overall_improvement` (descending)
3. Check **Parallel Coordinates Plot** for parameter relationships
4. Use **Parameter Importance** to see which hyperparameters matter most
5. Look at **Hyperparameter Correlations** heatmap

### Key Analysis Questions:
- Which learning rates work best?
- Does network size (num_cells, layer_num) matter?
- What's the optimal memory_size vs minibatch_size ratio?
- How does training_duration_hours affect performance?

## 🎛️ Sweep Configuration Details

The sweep uses **Bayesian Optimization** (`method: 'bayes'`) for efficient exploration of the hyperparameter space. This is more efficient than grid search or random search.

### Search Distributions:
- **Uniform**: For bounded continuous parameters (gamma, eps_clip, etc.)
- **Log-uniform**: For learning rates and entropy coefficients
- **Discrete**: For categorical choices (K_epochs, num_cells, etc.)

## 🏆 Using Best Results

### 1. Identify Best Configuration
From WandB, copy the hyperparameters of the best-performing run.

### 2. Create Optimized Config
```bash
python ppo_hyperparameter_sweep.py
# Choose option 5: "Create config from best parameters"
# Paste the best hyperparameters as JSON
```

### 3. Run Extended Training
Use the optimized configuration for longer training runs:

```python
# Example optimized parameters
best_params = {
    'gamma': 0.995,
    'lamb': 0.94,
    'eps_clip': 0.18,
    'K_epochs': 6,
    'actor_lr': 2.1e-4,
    'critic_lr': 8.5e-4,
    'num_cells': 256,
    'layer_num': 4,
    'memory_size': 256,
    'minibatch_size': 64,
    'c1': 1.2,
    'c2': 0.015,
    'max_grad_norm': 0.7,
    'kl_threshold': 0.12
}
```

## 🔧 Customization

### Modify Search Space
Edit `create_sweep_config()` in `ppo_hyperparameter_sweep.py`:

```python
# Add new parameter
'new_param': {
    'distribution': 'uniform',
    'min': 0.1,
    'max': 1.0
}

# Change existing ranges
'gamma': {
    'distribution': 'uniform',
    'min': 0.98,  # Narrower range
    'max': 0.999
}
```

### Change Optimization Strategy
```python
sweep_config = {
    'method': 'grid',  # or 'random'
    # ... rest of config
}
```

### Adjust Training Length
For faster sweeps, reduce episodes in `sweep_training_run()`:
```python
num_episodes = 30  # Faster but less reliable
```

## 📈 Expected Results

### Typical Improvements:
- **Baseline Performance**: 0-5% improvement
- **Good Hyperparameters**: 5-15% improvement
- **Optimal Configuration**: 15-25% improvement

### Convergence Signs:
- Best runs cluster around similar hyperparameter values
- Diminishing returns in later sweep runs
- Clear parameter importance patterns emerge

## 🚨 Troubleshooting

### Common Issues:

1. **CUDA Memory Errors**
   - Reduce `num_cells` or `memory_size`
   - Use smaller `minibatch_size`

2. **Slow Convergence**
   - Increase `K_epochs`
   - Adjust learning rates
   - Check `eps_clip` value

3. **Unstable Training**
   - Lower learning rates
   - Increase `max_grad_norm`
   - Adjust `kl_threshold`

4. **WandB Connection Issues**
   - Check internet connection
   - Verify WandB login: `wandb login`
   - Check project permissions

### Performance Tips:
- Run sweeps on GPU-enabled machines
- Use multiple parallel agents if available
- Monitor system resources during sweeps
- Save intermediate results frequently

## 📝 Next Steps After Sweep

1. **Extended Training**: Use best hyperparameters for 200-500 episode runs
2. **Ensemble Methods**: Combine multiple good configurations
3. **Environment Tuning**: Optimize reward function and observation space
4. **Multi-Objective Optimization**: Balance multiple traffic metrics
5. **Transfer Learning**: Apply best parameters to different traffic scenarios

## 🔗 Related Files

- `smart_training_with_full_evaluation.py`: Base training system
- `ppo_components/ppo_agent.py`: PPO implementation
- `sumo_env.py`: Traffic simulation environment
- `baseline_24h_merged.json`: Real-world baseline data

---

**Happy hyperparameter tuning! 🎯**