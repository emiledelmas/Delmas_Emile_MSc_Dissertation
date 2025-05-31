# -*- coding: utf-8 -*-
"""
---
This implementation is a single file notebook PPO implementation.
The implementation is based on the PPO implementation of [**OpenAI Spinning Up**](https://github.com/openai/spinningup/tree/master)
and [**Stable-Baseline3**](https://github.com/DLR-RM/stable-baselines3). This implementation uses [*wandb*](https://wandb.ai/site)
to log the performance. The performance is evaluated against **Stable-Baseline3** in Mujoco environments. The result can be view
[here](https://api.wandb.ai/links/tcd-clearway/kh37ft8v).

REFACTORED VERSION: Now using modular components from ppo_components package.
"""

import torch
import numpy as np
import wandb
import os
import random
import matplotlib

# Use non-GUI backend for sweep runs
matplotlib.use("Agg")
import argparse
import sys

# Add SumoEnv import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from sumo_env import SumoEnv

# Import PPO components from the modular package
from ppo_components import PPO


# Sweep configuration for multi-objective optimization
sweep_configuration = {
    "method": "bayes",
    "metric": {"goal": "maximize", "name": "episode_reward"},
    "parameters": {
        "actor_lr": {"values": [1e-4, 3e-4, 1e-3]},
        "critic_lr": {"values": [3e-4, 1e-3]},
        "memory_size": {"values": [256, 512]},
        "k_epochs": {"values": [3, 5]},
        "gamma": {"value": 0.99},
        "lam": {"value": 0.95},
        "early_stop": {"value": False},
        "cal_total_loss": {"value": True},
        "seed": {"value": 42},
        "c1": {"values": [0.5, 1.0, 1.5]},
        "c2": {"values": [0, 0.005, 0.01]},
        "minibatch_size": {"values": [32, 64]},
        "kl_threshold": {"value": 0.15},
        "max_grad_norm": {"value": 0.5},
        "eps_clip": {"value": 0.2},
        "hidden_dim": {"values": [32, 64]},
        "layer_num": {"values": [2, 3]},
        "max_iterations": {"distribution": "int_uniform", "min": 5_000, "max": 15_000},
        "parameters_hardshare": {"value": True},
        # MORL parameters
        "alpha": {"values": [0.5, 1.0, 1.5]},  # Traffic smoothing weight
        "beta": {"values": [0.0, 0.01, 0.05, 0.1]},  # Revenue generation weight
        "gamma_penalty": {"values": [0.0, 0.01, 0.05]},  # Excessive toll penalty
        # Environment parameters
        "sumo_driver_flexibility_prob": {"values": [0.2, 0.3]},
        "sumo_max_toll_value": {"values": [5.0, 10.0]},
        "sumo_sim_duration": {"value": 1800},  # 30 minutes
        "sumo_num_time_slots": {"value": 6},
    },
    "early_terminate": {"type": "hyperband", "min_iter": 3, "max_iter": 10, "s": 2},
}


def main(
    debug=False,
    experiment_name="MORL_DynamicTolling",
    alpha=1.0,
    beta=0.0,
    gamma_penalty=0.0,
    use_gui=False,
):
    """
    Main training function with multi-objective support.

    Args:
        debug: Whether to run in debug mode
        experiment_name: Name for the experiment
        alpha: Weight for traffic smoothing objective
        beta: Weight for revenue generation objective
        gamma_penalty: Weight for excessive toll penalty
        use_gui: Whether to run SUMO with GUI
    """
    device = torch.device("cpu")

    if debug:
        run = wandb.init(
            project="MORL-DynamicTolling-Debug",
            name=experiment_name,
            mode="online",
        )

        # Debug configuration
        config = {
            "actor_lr": 1e-4,
            "critic_lr": 3e-4,
            "gamma": 0.99,
            "lam": 0.95,
            "eps_clip": 0.2,
            "max_iterations": 5_000,  # Increased for complete episodes
            "k_epochs": 5,
            "hidden_dim": 32,
            "layer_num": 3,
            "memory_size": 512,  # Larger memory for longer episodes
            "minibatch_size": 32,
            "c1": 1.0,
            "c2": 0.01,
            "kl_threshold": 0.15,
            "early_stop": False,
            "cal_total_loss": True,
            "max_grad_norm": 0.5,
            "parameters_hardshare": True,
            "seed": 42,
            # MORL parameters
            "alpha": alpha,
            "beta": beta,
            "gamma_penalty": gamma_penalty,
            # Environment parameters
            "sumo_driver_flexibility_prob": 0.2,
            "sumo_max_toll_value": 10.0,
            "sumo_use_gui": use_gui,
            "sumo_sim_duration": 1800,  # 30 minutes
            "sumo_num_time_slots": 6,  # 5-minute slots
        }

        wandb.config.update(config)
    else:
        run = wandb.init()
        config = dict(wandb.config)

    # Extract configuration
    gamma = config["gamma"]
    lamb = config["lam"]
    k_epochs = config["k_epochs"]
    actor_lr = config["actor_lr"]
    critic_lr = config.get("critic_lr", actor_lr)
    memory_size = config["memory_size"]
    minibatch_size = config["minibatch_size"]
    c1 = config["c1"]
    c2 = config["c2"]
    kl_threshold = config["kl_threshold"]
    early_stop = config["early_stop"]
    cal_total_loss = config["cal_total_loss"]
    max_grad_norm = config["max_grad_norm"]
    parameters_hardshare = config["parameters_hardshare"]
    seed = config["seed"]
    eps_clip = config["eps_clip"]
    num_cells = config["hidden_dim"]
    layer_num = config["layer_num"]
    max_training_iter = config["max_iterations"]

    # MORL parameters
    alpha = config["alpha"]
    beta = config["beta"]
    gamma_penalty = config["gamma_penalty"]

    # Environment parameters
    sumo_driver_flexibility_prob = config["sumo_driver_flexibility_prob"]
    sumo_max_toll_value = config["sumo_max_toll_value"]
    sumo_use_gui = config.get("sumo_use_gui", use_gui)
    sim_duration_seconds = config["sumo_sim_duration"]
    num_time_slots = config["sumo_num_time_slots"]
    time_slot_duration = sim_duration_seconds // num_time_slots

    # Find SUMO configuration file
    workspace_root = os.getcwd()
    sumo_cfg_file_path = os.path.join(
        workspace_root, "ITS", "workspace", "M50_simulation.sumo.cfg"
    )

    if not os.path.exists(sumo_cfg_file_path):
        print(f"Error: SUMO config file not found at '{sumo_cfg_file_path}'.")
        sys.exit(1)

    print(f"Using SUMO config: {sumo_cfg_file_path}")
    print(f"MORL Configuration: α={alpha}, β={beta}, γ={gamma_penalty}")

    # Create environment with MORL parameters
    env = SumoEnv(
        sumo_cfg_file=sumo_cfg_file_path,
        sumo_gui=sumo_use_gui,
        sim_max_steps=sim_duration_seconds,
        time_slot_duration=time_slot_duration,
        driver_flexibility_prob=sumo_driver_flexibility_prob,
        max_toll_value=sumo_max_toll_value,
        seed=seed,
        alpha=alpha,
        beta=beta,
        gamma=gamma_penalty,
    )

    # Set random seeds
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Create PPO agent
    ppo_agent = PPO(
        gamma=gamma,
        lamb=lamb,
        eps_clip=eps_clip,
        K_epochs=k_epochs,
        observation_space=env.observation_space,
        action_space=env.action_space,
        num_cells=num_cells,
        layer_num=layer_num,
        actor_lr=actor_lr,
        critic_lr=critic_lr,
        memory_size=memory_size,
        minibatch_size=minibatch_size,
        max_training_iter=max_training_iter,
        cal_total_loss=cal_total_loss,
        c1=c1,
        c2=c2,
        early_stop=early_stop,
        kl_threshold=kl_threshold,
        parameters_hardshare=parameters_hardshare,
        max_grad_norm=max_grad_norm,
        device=device,
    )

    # Train the agent
    ppo_agent.train(env)

    env.close()
    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PPO SUMO MORL Training")
    parser.add_argument("--debug", action="store_true", help="Run in debug mode")
    parser.add_argument(
        "--morl-revenue", action="store_true", help="Run MORL with revenue focus"
    )
    parser.add_argument(
        "--morl-balanced", action="store_true", help="Run MORL with balanced objectives"
    )
    parser.add_argument("--gui", action="store_true", help="Enable SUMO GUI")

    args = parser.parse_args()

    if args.debug:
        print("Running in DEBUG mode...")
        main(debug=True, experiment_name="MORL_Debug", use_gui=args.gui)
    elif args.morl_revenue:
        print("Running MORL with revenue focus...")
        main(
            debug=True,
            experiment_name="MORL_Revenue_Focus",
            alpha=0.5,
            beta=0.1,
            gamma_penalty=0.01,
            use_gui=args.gui,
        )
    elif args.morl_balanced:
        print("⚖️ Running MORL with balanced objectives...")
        main(
            debug=True,
            experiment_name="MORL_Balanced",
            alpha=1.0,
            beta=0.05,
            gamma_penalty=0.01,
            use_gui=args.gui,
        )
    elif len(sys.argv) == 1 or (len(sys.argv) == 2 and args.gui):
        if args.gui:
            print(
                "🔄 Running hyperparameter sweep with GUI (GUI will open for each trial if enabled in sweep config)..."
            )
        else:
            print("🔄 Running hyperparameter sweep...")
        sweep_id = wandb.sweep(sweep=sweep_configuration, project="MORL-DynamicTolling")
        wandb.agent(
            sweep_id, function=lambda: main(debug=False, use_gui=args.gui), count=10
        )
    else:
        print(
            "Unknown argument combination. Use --debug, --morl-revenue, --morl-balanced, or run without args for sweep."
        )
        print("   You can also add --gui to any of these commands.")
