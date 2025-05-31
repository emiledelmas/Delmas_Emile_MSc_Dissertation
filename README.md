# Reinforcement Learning Project

This project has been reorganized for better clarity and maintainability. Here's the new structure:

## 📁 Directory Structure

### `01_background_rl/`
Background material and learning examples covering RL techniques from Q-learning to PPO:
- **Q-learning/**: Basic Q-learning implementations and examples
- **Deep Q-learning/**: Deep Q-learning examples (Mountain Car, Cart Pole)
- **A2C/**: Actor-Critic implementations
- **PPO-Single-File-Notebook-Implementation/**: PPO tutorial implementations

### `02_state_of_the_art/`
Research papers and literature review materials related to:
- Dynamic pricing strategies
- Reinforcement learning applications in transportation
- Managed lane optimization
- Multi-agent systems

### `03_project_design/`
Project documentation, design decisions, and plans:
- Project plans and future roadmaps
- Mermaid diagrams and visual documentation
- Progress summaries and explanations
- Design documents and notes

### `04_workspace/`
Active development workspace with:
- **Core files**: `ppo_sumo.py`, `sumo_env.py` (main implementation)
- **ITS/**: Data and resources from ITSC2020_CAV_impact
- **debug_and_experiments/**: Debug scripts, tests, and experimental code
- **analysis_and_visualization/**: Analysis scripts and plotting tools
- **generated_outputs/**: Results, plots, logs, and wandb data

### `05_report/`
Formal report and documentation:
- **overleaf_report/**: LaTeX report and academic documentation

## 🚀 Getting Started

1. The main implementation is in `04_workspace/ppo_sumo.py` and `04_workspace/sumo_env.py`
2. Background learning materials are in `01_background_rl/`
3. Debug and experimental tools are in `04_workspace/debug_and_experiments/`
4. Generated results and visualizations are in `04_workspace/generated_outputs/`
5. Formal reports and documentation are in `05_report/`

## 📊 Key Files

- **Core Implementation**: `04_workspace/ppo_sumo.py`, `04_workspace/sumo_env.py`
- **Data Source**: `04_workspace/ITS/` (formerly ITSC2020_CAV_impact)
- **Debug Tools**: `04_workspace/debug_and_experiments/debug_wandb_data.py`
- **Analysis**: `04_workspace/analysis_and_visualization/`
- **Reports**: `05_report/overleaf_report/`

This organization maintains git history while providing a cleaner, more navigable structure.