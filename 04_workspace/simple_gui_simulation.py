#!/usr/bin/env python3
"""
Simple GUI Simulation: Baseline then Agent

This script runs two separate simulations in SUMO GUI:
1. First: Baseline simulation (no toll pricing) starting at specified time
2. Second: Agent simulation with trained model starting at same time

Usage:
    python simple_gui_simulation.py 25200    # Start at 7:00 AM (7*3600 = 25200 seconds)
    python simple_gui_simulation.py 28800    # Start at 8:00 AM (8*3600 = 28800 seconds)
    python simple_gui_simulation.py 61200    # Start at 5:00 PM (17*3600 = 61200 seconds)
"""

import os
import sys
import numpy as np
import torch
import argparse

# Import components
from sumo_env import SumoEnv
from ppo_components.ppo_agent import PPO


def find_best_model():
    """Find the most recent best model."""
    model_dir = "generated_outputs/models/"

    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"Models directory not found: {model_dir}")

    # Look for best full models first
    best_full_models = [f for f in os.listdir(model_dir) if f.startswith("best_full_model")]

    if best_full_models:
        # Get the most recent one (simple sort by filename)
        best_full_models.sort(reverse=True)
        selected_model = best_full_models[0]
        model_type = "full"
    else:
        # Fall back to best quick models
        best_quick_models = [f for f in os.listdir(model_dir) if f.startswith("best_quick_model")]
        if best_quick_models:
            best_quick_models.sort(reverse=True)
            selected_model = best_quick_models[0]
            model_type = "quick"
        else:
            raise FileNotFoundError("No trained models found in models directory!")

    model_path = os.path.join(model_dir, selected_model)
    print(f"🤖 Found best {model_type} model: {selected_model}")
    return model_path


def create_simple_sumo_config(start_time_seconds):
    """Create a simple SUMO config starting at specified time."""
    duration = 86400  # 24 hours
    end_time = start_time_seconds + duration

    # Use the working config from the ITS workspace (without emitters to avoid vehicle type errors)
    config_content = f"""<?xml version="1.0" encoding="UTF-8"?>

<configuration xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/sumoConfiguration.xsd">

    <input>
        <net-file value="M50network.net.xml"/>
        <additional-files value="vtypes.add.xml,M50_routes.rou.xml,M50_detectors.det.xml,M50_detectors.poi.xml,outputs.add.xml"/>
    </input>

    <time>
        <begin value="{start_time_seconds}"/>
        <end value="{end_time}"/>
        <step-length value="1"/>
    </time>

    <gui>
        <start value="true"/>
        <quit-on-end value="false"/>
    </gui>

    <output>
        <tripinfo-output value="output/tripinfo.out.xml"/>
        <device.ssm.file value="output/ssm.out.xml"/>
        <device.ssm.probability value="1"/>
        <device.ssm.deterministic value="True"/>
        <device.ssm.measures value="TTC PET"/>
        <device.ssm.thresholds  value="1.5 2"/>
        <device.ssm.range value="50"/>
        <device.ssm.extratime value="5"/>
        <device.ssm.trajectories value="False"/>
        <device.ssm.geo value="True"/>
    </output>

    <processing>
        <emergencydecel.warning-threshold value="5"/>
        <collision.mingap-factor value="0"/>
    </processing>

</configuration>"""

    config_file = "ITS/workspace/simple_simulation.sumo.cfg"
    with open(config_file, "w") as f:
        f.write(config_content)

    return config_file


def run_baseline_simulation(start_time_seconds):
    """Run baseline simulation (no toll pricing) in GUI mode."""
    print("🚗 BASELINE SIMULATION")
    print("=" * 40)
    print(f"🕐 Start time: {start_time_seconds} seconds ({start_time_seconds/3600:.1f} hours)")
    print("📍 Mode: BASELINE (no toll pricing)")
    print("🎮 GUI Mode: You can close the simulation window when ready")
    print("")

    # Create SUMO config
    config_file = create_simple_sumo_config(start_time_seconds)
    print(f"🔧 Created config: {config_file}")

    # Create environment
    env = SumoEnv(
        sumo_cfg_file=config_file,
        toll_edge_ids=["106130759", "360361373", "48290550", "4414080#0", "4402297"],
        sim_max_steps=86400,  # 24 hours
        start_time_seconds=start_time_seconds,
        time_slot_duration=900,  # 15 minutes
        sumo_gui=True,  # Enable GUI
        seed=42,
        sim_step_length=1,
    )

    print("🚀 Starting baseline simulation...")
    print("⏸️  Close the SUMO GUI window when you want to stop")

    # Run simulation
    obs, _ = env.reset()
    done = False
    step_count = 0

    try:
        while not done:
            # Use zero action (no toll pricing)
            action = np.zeros(env.action_space.shape)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            obs = next_obs
            step_count += 1

            # Progress indicator every 1000 steps
            if step_count % 1000 == 0:
                current_time = start_time_seconds + env.current_sim_step
                hours = int(current_time // 3600)
                minutes = int((current_time % 3600) // 60)
                print(f"   ⏰ Simulation time: {hours:02d}:{minutes:02d} | Steps: {step_count:,}")

    except Exception as e:
        print(f"   ℹ️  Simulation ended: {e}")

    # Get results
    episode_info = env.get_episode_info()
    total_departures = 0
    if hasattr(env, "departed_vehicles_log") and env.departed_vehicles_log:
        for _, departures, _ in env.departed_vehicles_log:
            total_departures += departures

    env.close()

    print(f"\n📊 Baseline Results:")
    print(f"   🚗 Total departures: {total_departures:,}")
    print(f"   📈 Steps completed: {step_count:,}")
    print("   ✅ Baseline simulation completed!")


def run_agent_simulation(start_time_seconds):
    """Run agent simulation with trained model in GUI mode."""
    print("\n🤖 AGENT SIMULATION")
    print("=" * 40)
    print(f"🕐 Start time: {start_time_seconds} seconds ({start_time_seconds/3600:.1f} hours)")
    print("📍 Mode: AGENT (dynamic toll pricing)")
    print("🎮 GUI Mode: You can close the simulation window when ready")
    print("")

    # Find and load model
    try:
        model_path = find_best_model()
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        return

    # Create SUMO config
    config_file = create_simple_sumo_config(start_time_seconds)

    # Create environment
    env = SumoEnv(
        sumo_cfg_file=config_file,
        toll_edge_ids=["106130759", "360361373", "48290550", "4414080#0", "4402297"],
        sim_max_steps=86400,  # 24 hours
        start_time_seconds=start_time_seconds,
        time_slot_duration=900,  # 15 minutes
        sumo_gui=True,  # Enable GUI
        seed=42,  # Same seed as baseline for fair comparison
        sim_step_length=1,
    )

    # Load trained agent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = PPO(
        gamma=0.99,
        lamb=0.95,
        eps_clip=0.2,
        K_epochs=1,
        observation_space=env.observation_space,
        action_space=env.action_space,
        num_cells=128,
        layer_num=3,
        actor_lr=3e-4,
        critic_lr=1e-3,
        memory_size=2048,
        minibatch_size=256,
        max_training_iter=200,
        cal_total_loss=True,
        c1=1.0,
        c2=0.01,
        early_stop=True,
        kl_threshold=0.05,
        parameters_hardshare=True,
        max_grad_norm=0.5,
        device=device,
        use_wandb=False,
    )

    # Load trained weights
    agent.actor_critic.load_state_dict(torch.load(model_path, map_location=device))
    agent.actor_critic.eval()
    print(f"   ✅ Loaded model: {os.path.basename(model_path)}")

    print("🚀 Starting agent simulation...")
    print("⏸️  Close the SUMO GUI window when you want to stop")

    # Run simulation
    obs, _ = env.reset()
    done = False
    step_count = 0
    total_revenue = 0.0

    try:
        while not done:
            # Use trained agent to get action
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                action_tensor, _, _ = agent.actor_critic.act(obs_tensor)
                action = action_tensor.cpu().numpy().flatten()

            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            obs = next_obs
            step_count += 1
            total_revenue += reward

            # Progress indicator every 1000 steps
            if step_count % 1000 == 0:
                current_time = start_time_seconds + env.current_sim_step
                hours = int(current_time // 3600)
                minutes = int((current_time % 3600) // 60)

                # Get current toll price
                current_slot = min(int(env.current_sim_step // 900), len(env.current_toll_profile) - 1)
                current_toll = env.current_toll_profile[current_slot] if hasattr(env, 'current_toll_profile') else 0.0

                print(f"   ⏰ Simulation time: {hours:02d}:{minutes:02d} | Steps: {step_count:,} | Toll: €{current_toll:.2f}")

    except Exception as e:
        print(f"   ℹ️  Simulation ended: {e}")

    # Get results
    episode_info = env.get_episode_info()
    total_departures = 0
    if hasattr(env, "departed_vehicles_log") and env.departed_vehicles_log:
        for _, departures, _ in env.departed_vehicles_log:
            total_departures += departures

    # Calculate total revenue
    agent_revenue = 0.0
    if hasattr(env, 'step_revenue_log'):
        for revenue, _ in env.step_revenue_log:
            agent_revenue += revenue

    env.close()

    print(f"\n📊 Agent Results:")
    print(f"   🚗 Total departures: {total_departures:,}")
    print(f"   💰 Total revenue: €{agent_revenue:,.2f}")
    print(f"   📈 Steps completed: {step_count:,}")
    print("   ✅ Agent simulation completed!")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Simple GUI Simulation: Baseline then Agent",
        epilog="""
Examples:
  python simple_gui_simulation.py 25200    # Start at 7:00 AM (7*3600)
  python simple_gui_simulation.py 28800    # Start at 8:00 AM (8*3600)
  python simple_gui_simulation.py 61200    # Start at 5:00 PM (17*3600)
        """
    )

    parser.add_argument(
        "start_time",
        type=int,
        help="Start time in seconds (e.g., 25200 for 7:00 AM, 28800 for 8:00 AM)"
    )

    args = parser.parse_args()

    # Validate start time
    if args.start_time < 0 or args.start_time >= 86400:
        print(f"❌ Error: Start time must be between 0 and 86400 seconds (0-24 hours)")
        print(f"   Examples: 25200 (7:00 AM), 28800 (8:00 AM), 61200 (17:00 PM)")
        return

    # Convert to hours and minutes for display
    start_hours = args.start_time // 3600
    start_minutes = (args.start_time % 3600) // 60

    print("🎮 SIMPLE GUI SIMULATION")
    print("=" * 50)
    print(f"🕐 Start time: {args.start_time} seconds ({start_hours:02d}:{start_minutes:02d})")
    print("📋 Plan:")
    print("   1. Run baseline simulation (no toll pricing)")
    print("   2. Close GUI window when ready")
    print("   3. Run agent simulation (dynamic pricing)")
    print("   4. Close GUI window when ready")
    print("")

    # Confirm with user
    if os.isatty(0):  # Interactive terminal
        confirm = input("🚀 Start simulations? (y/N): ").strip().lower()
        if confirm != 'y':
            print("Simulations cancelled.")
            return

    try:
        # Run baseline simulation first
        run_baseline_simulation(args.start_time)

        # Ask user if they want to continue to agent simulation
        if os.isatty(0):
            print("\n" + "="*50)
            continue_agent = input("🤖 Run agent simulation now? (y/N): ").strip().lower()
            if continue_agent != 'y':
                print("Agent simulation skipped.")
                return

        # Run agent simulation
        run_agent_simulation(args.start_time)

        print("\n🎉 Both simulations completed!")

    except KeyboardInterrupt:
        print("\n⏹️  Simulations interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    main()