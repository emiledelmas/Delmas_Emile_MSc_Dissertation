# Code: Reducing Congestion on Toll Roads using Dynamic Pricing and Reinforcement Learning

**Author:** Emile Delmas
**Institution:** Trinity College Dublin
**Year:** 2025
**GitHub:** [github.com/emiledelmas](https://github.com/emiledelmas)

## System Architecture

### Core Components

- **`sumo_env.py`**: SUMO-based traffic simulation environment with multi-objective reward functions
- **`ppo_components/`**: Complete PPO implementation including actor-critic networks, experience buffer, and training utilities
- **`optimized_smart_training.py`**: Advanced training pipeline with curriculum learning and progressive evaluation

## Technical Implementation

### Environment
- **Simulation Platform**: SUMO (Simulation of Urban Mobility)
- **Network**: M50 motorway Dublin (Edge ID: 48290550)
- **State Space**: 193-dimensional observation including toll profiles and demand patterns
- **Action Space**: Continuous toll adjustments (-€1 to +€1 per time slot)

### Neural Architecture
- **Actor-Critic Network**: Shared parameters with Layer Normalization
- **Hidden Layers**: 3 layers, 128 neurons each
- **Activation**: Tanh activation functions
- **Optimization**: Separate learning rates (Actor: 1e-5, Critic: 5e-5)

### Training Strategy
- **Curriculum Learning**: Progressive complexity from morning peak to full day scenarios
- **Segmented Evaluation**: Quick assessment on AM/PM peaks and late shoulder periods
- **Experience Replay**: PPO with GAE (λ=0.95) and gradient clipping

## Usage

### Prerequisites
```bash
pip install -r requirements.txt
```

Ensure SUMO is installed and `SUMO_HOME` environment variable is set.

### Training
```bash
python optimized_smart_training.py --episodes 100 --quick-eval-freq 5
```

### Key Parameters
- `--episodes`: Number of training episodes (default: 50)
- `--quick-eval-freq`: Evaluation frequency (default: 5)
- `--duration`: Training duration in hours (default: 1.5)
- `--pretrained-weights`: Path to pretrained model weights

## Dependencies

- Python 3.8+
- PyTorch 1.9+
- SUMO 1.8+
- NumPy, Gymnasium, WandB
- CUDA support recommended for training acceleration