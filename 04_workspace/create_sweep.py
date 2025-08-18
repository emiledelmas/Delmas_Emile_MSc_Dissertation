import wandb
from ppo import sumo_sweep_configuration


# This script is meant to be run once to create the sweep.
# It will print the sweep ID to the console.
# You can then use this ID to run multiple agents in parallel.


def create_sweep():
    """Creates the wandb sweep and prints the ID."""
    sweep_id = wandb.sweep(
        sweep=sumo_sweep_configuration, project="sumo-ppo-sweep-parallel"
    )
    print(f"Sweep created successfully. Sweep ID: {sweep_id}")
    print("You can now run agents with:")
    print(f"python ppo.py --sweep_id {sweep_id}")


if __name__ == "__main__":
    create_sweep()
