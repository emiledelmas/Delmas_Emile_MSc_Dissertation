# 🚀 Multi-Objective PPO Dynamic Tolling - Clean Implementation

A clean, minimal implementation of Multi-Objective Reinforcement Learning (MORL) for dynamic tolling using PPO and SUMO traffic simulation.

## 🎯 Features Implemented

### ✅ Core Features
- **Multi-Objective Reinforcement Learning (MORL)** - Balance traffic smoothing and revenue generation
- **Clean PPO Implementation** - Simplified, production-ready code
- **SUMO Integration** - Real traffic simulation environment
- **Wandb Logging** - Comprehensive experiment tracking

### ✅ MORL Objectives
1. **Traffic Smoothing (α)** - Minimize demand variance across time slots
2. **Revenue Generation (β)** - Maximize toll revenue from departed vehicles
3. **Excessive Toll Penalty (γ)** - Prevent unrealistic toll values

**Reward Formula:**
```
reward = -α × variance + β × revenue - γ × penalty
```

## 📁 File Structure

```
├── sumo_env.py          # Clean SUMO environment with MORL support
├── ppo_sumo.py          # Clean PPO implementation with MORL
├── test_morl.py         # Test script for different MORL configurations
├── future-plan.md       # Detailed roadmap for future enhancements
└── README_CLEAN.md      # This file
```

## 🚀 Quick Start

### 1. Environment Test
```bash
python test_morl.py
```

### 2. Debug Mode (Single Run)
```bash
# Pure traffic smoothing (original)
python ppo_sumo.py --debug

# Revenue-focused tolling
python ppo_sumo.py --morl-revenue

# Balanced objectives
python ppo_sumo.py --morl-balanced
```

### 3. Hyperparameter Sweep
```bash
python ppo_sumo.py
```

## 🎛️ MORL Configuration Examples

### Traffic Smoothing Only (Original)
```python
alpha = 1.0    # High weight on variance reduction
beta = 0.0     # No revenue consideration
gamma = 0.0    # No toll penalty
```

### Revenue Focus
```python
alpha = 0.3    # Moderate traffic smoothing
beta = 0.1     # Strong revenue incentive
gamma = 0.01   # Prevent excessive tolls
```

### Balanced Approach
```python
alpha = 1.0    # Strong traffic smoothing
beta = 0.05    # Moderate revenue generation
gamma = 0.01   # Toll reasonableness constraint
```

## 📊 Key Metrics Tracked

### Environment Metrics
- `demand_variance` - Traffic demand variance across time slots
- `total_revenue` - Total revenue generated from tolls
- `total_departures` - Total vehicles that departed
- `avg_toll` - Average toll value across slots

### Training Metrics
- `episode_reward` - MORL reward combining all objectives
- `actor_loss` - Policy gradient loss
- `critic_loss` - Value function loss
- `entropy_loss` - Policy exploration measure

## 🧹 Code Improvements Made

### Removed Debug Code
- ❌ Verbose logging and debug prints
- ❌ Complex plotting and visualization code
- ❌ Performance mode heuristics
- ❌ Extensive data collection overhead

### Simplified Architecture
- ✅ Clean MORL reward function
- ✅ Minimal PPO implementation
- ✅ Streamlined environment interface
- ✅ Essential logging only

### Enhanced Functionality
- ✅ Multi-objective optimization
- ✅ Configurable objective weights
- ✅ Revenue calculation
- ✅ Toll penalty mechanisms

## 🔬 Experimental Results Expected

Based on the future plan, you should expect:

1. **Pure Traffic Smoothing** - Best demand variance reduction
2. **Revenue Focus** - Higher toll revenue, moderate smoothing
3. **Balanced Approach** - Good performance on both objectives

## 🛣️ Future Enhancements (from future-plan.md)

### Priority 1: Advanced Driver Behavior
- Logit choice models for realistic driver decisions
- Heterogeneous driver populations (commuters, business, leisure)
- Value of Time (VoT) differentiation

### Priority 2: Network-Wide Analysis
- Expand to full Dublin network
- Alternative route impact analysis
- Spillover effect measurement

### Priority 3: Predictive Control
- LSTM/GRU for demand forecasting
- Proactive toll setting
- Historical pattern learning

### Priority 4: Robustness Testing
- Weekend vs weekday patterns
- Special event scenarios
- Transfer learning across conditions

## 🔧 Technical Requirements

- Python 3.8+
- PyTorch
- SUMO traffic simulator
- Wandb account for logging
- ITSC2020_CAV_impact SUMO scenario

## 📈 Performance Optimization

The clean implementation focuses on:
- **Faster Training** - Removed debug overhead
- **Better Convergence** - Simplified reward function
- **Easier Tuning** - Clear hyperparameter separation
- **Production Ready** - Minimal, maintainable code

## 🎯 Usage Patterns

### Research & Development
```bash
python test_morl.py  # Quick validation
python ppo_sumo.py --debug  # Single experiment
```

### Production Deployment
```bash
python ppo_sumo.py  # Full hyperparameter optimization
```

### Custom Objectives
Modify the MORL parameters in `main()` function or environment initialization to test different objective combinations.

## 📝 Next Steps

1. **Run the test script** to validate the implementation
2. **Experiment with MORL configurations** using different α, β, γ values
3. **Implement advanced features** from future-plan.md based on your priorities
4. **Scale to larger networks** for real-world deployment

---

This clean implementation provides a solid foundation for multi-objective dynamic tolling research and can be easily extended with the advanced features outlined in the future plan.