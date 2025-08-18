#!/usr/bin/env python3
"""
Interactive Simulation with GUI: Baseline → Agent Switch

This script runs a 24-hour simulation in SUMO GUI mode, starting with baseline
(no toll pricing) and switching to the best trained agent at a specified time.

Usage:
    python interactive_simulation_gui.py --switch_time 7.5
    python interactive_simulation_gui.py --switch_time 8.0 --scenario typical_weekday
    python interactive_simulation_gui.py --switch_time 17.0 --scenario weekend --duration 12.0
"""

import os
import json
import numpy as np
import torch
import time
import argparse
from datetime import datetime, timedelta
from typing import Dict, Optional

# Import components
from sumo_env import SumoEnv
from ppo_components.ppo_agent import PPO

# Available scenarios (from comprehensive_24h_analysis.py)
BASELINE_SCENARIOS = {
    "typical_weekday": {
        "emitters": "M50_typical_weekday_emitters.emi.xml",
        "routes": "M50_typical_weekday_routes.rou.xml",
        "detectors": "M50_typical_weekday_detectors.poi.xml",
        "baseline_json": "ITS/workspace/eval_typical_weekday.json",
        "description": "Typical weekday traffic pattern"
    },
    "unseen_weekday": {
        "emitters": "M50_unseen_weekday_emitters.emi.xml",
        "routes": "M50_unseen_weekday_routes.rou.xml",
        "detectors": "M50_unseen_weekday_detectors.poi.xml",
        "baseline_json": "cached_baselines/baseline_24h_merged.json",
        "description": "Unseen weekday traffic pattern"
    },
    "special_day": {
        "emitters": "M50_special_day_emitters.emi.xml",
        "routes": "M50_special_day_routes.rou.xml",
        "detectors": "M50_special_day_detectors.poi.xml",
        "baseline_json": "cached_baselines/baseline_24h_merged.json",
        "description": "Special day traffic pattern (e.g., holidays, events)"
    },
    "weekend": {
        "emitters": "M50_weekend_emitters.emi.xml",
        "routes": "M50_weekend_routes.rou.xml",
        "detectors": "M50_weekend_detectors.poi.xml",
        "baseline_json": "cached_baselines/baseline_24h_merged.json",
        "description": "Weekend traffic pattern"
    },
    "default": {
        "emitters": "M50_new_baseline_emitters.emi.xml",
        "routes": "M50_new_baseline_routes.rou.xml",
        "detectors": "M50_new_baseline_detectors.poi.xml",
        "baseline_json": "cached_baselines/baseline_24h_merged.json",
        "description": "Default baseline (original merged baseline)"
    }
}


def create_scenario_sumo_config(scenario="default"):
    """Create a temporary SUMO config file for the specified scenario."""
    if scenario not in BASELINE_SCENARIOS:
        print(f"⚠️  Unknown scenario '{scenario}', using 'default'")
        scenario = "default"

    scenario_info = BASELINE_SCENARIOS[scenario]
    temp_config = f"ITS/workspace/M50_simulation_interactive_{scenario}.sumo.cfg"

    base_config = """<?xml version="1.0" encoding="UTF-8"?>

<configuration xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/sumoConfiguration.xsd">

    <input>
        <net-file value="M50network.net.xml"/>
        <additional-files value="dfrouter-vtypes.add.xml,{routes},{emitters},{detectors},outputs.add.xml"/>
    </input>

    <time>
        <begin value="0"/>
        <end value="{duration}"/>
        <step-length value="1"/>
    </time>

    <gui>
        <gui-settings-file value="gui_settings.xml"/>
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

</configuration>""".format(
        routes=scenario_info["routes"],
        emitters=scenario_info["emitters"],
        detectors=scenario_info["detectors"],
        duration="{duration}"  # Placeholder for actual duration
    )

    return temp_config, base_config


def find_best_model():
    """Find the most recent best model (full model preferred, then quick model)."""
    model_dir = "generated_outputs/models/"

    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"Models directory not found: {model_dir}")

    # Look for best full models first
    best_full_models = [f for f in os.listdir(model_dir) if f.startswith("best_full_model")]

    def extract_datetime(filename):
        """Extract datetime from model filename."""
        parts = filename.split('_')
        if len(parts) >= 6:
            date_str = parts[-2]  # e.g., 20250616
            time_str = parts[-1].replace('.pt', '')  # e.g., 200949
            try:
                return datetime.strptime(f"{date_str}_{time_str}", "%Y%m%d_%H%M%S")
            except ValueError:
                return datetime.min
        return datetime.min

    if best_full_models:
        best_full_models.sort(key=extract_datetime, reverse=True)
        selected_model = best_full_models[0]
        model_type = "full"
    else:
        # Fall back to best quick models
        best_quick_models = [f for f in os.listdir(model_dir) if f.startswith("best_quick_model")]
        if best_quick_models:
            best_quick_models.sort(key=extract_datetime, reverse=True)
            selected_model = best_quick_models[0]
            model_type = "quick"
        else:
            raise FileNotFoundError("No trained models found in models directory!")

    model_path = os.path.join(model_dir, selected_model)
    print(f"🤖 Found best {model_type} model: {selected_model}")
    return model_path


def create_gui_settings():
    """Create GUI settings file for better visualization."""
    gui_settings = """<?xml version="1.0" encoding="UTF-8"?>

<viewsettings>
    <viewport zoom="500" x="0" y="0" angle="0"/>
    <delay value="100"/>
    <coloring>
        <edges>
            <colorScheme name="by speed (relative)" interpolated="1">
                <entry color="1,0,0" val="0.00"/>
                <entry color="1,1,0" val="0.50"/>
                <entry color="0,1,0" val="1.00"/>
            </colorScheme>
        </edges>
        <vehicles>
            <colorScheme name="by speed" interpolated="1">
                <entry color="1,0,0" val="0.00"/>
                <entry color="1,1,0" val="25.00"/>
                <entry color="0,1,0" val="50.00"/>
            </colorScheme>
        </vehicles>
    </coloring>
    <opengl>
        <antialiase value="1"/>
        <dither value="1"/>
    </opengl>
</viewsettings>"""

    gui_settings_path = "ITS/workspace/gui_settings.xml"
    with open(gui_settings_path, "w") as f:
        f.write(gui_settings)

    return gui_settings_path


def load_agent(model_path: str, observation_space, action_space):
    """Load the trained PPO agent."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    agent = PPO(
        gamma=0.99,
        lamb=0.95,
        eps_clip=0.2,
        K_epochs=1,
        observation_space=observation_space,
        action_space=action_space,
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
    return agent


def run_interactive_simulation(
    switch_time_hours: float,
    scenario: str = "default",
    duration_hours: float = 24.0,
    step_delay: float = 0.1
):
    """
    Run interactive simulation with baseline → agent switch.

    Args:
        switch_time_hours: Time in hours when to switch from baseline to agent (e.g., 7.5 for 7:30 AM)
        scenario: Traffic scenario to use
        duration_hours: Total simulation duration in hours
        step_delay: Delay between simulation steps (seconds)
    """

    print("🎮 INTERACTIVE SIMULATION: BASELINE → AGENT SWITCH")
    print("=" * 60)
    print(f"📊 Scenario: {scenario} ({BASELINE_SCENARIOS[scenario]['description']})")
    print(f"🕐 Switch time: {switch_time_hours:.1f} hours ({int(switch_time_hours)}:{int((switch_time_hours % 1) * 60):02d})")
    print(f"⏱️  Total duration: {duration_hours:.1f} hours")
    print(f"🎯 GUI mode: ENABLED")

    # Convert times to seconds
    switch_time_seconds = int(switch_time_hours * 3600)
    duration_seconds = int(duration_hours * 3600)

    # Create GUI settings
    gui_settings_path = create_gui_settings()
    print(f"🎨 Created GUI settings: {gui_settings_path}")

    # Create scenario config
    temp_config_path, base_config = create_scenario_sumo_config(scenario)

    # Write the actual config with duration
    final_config = base_config.format(duration=duration_seconds)
    with open(temp_config_path, "w") as f:
        f.write(final_config)

    print(f"🔧 Created SUMO config: {temp_config_path}")

    # Find and prepare the best model
    try:
        model_path = find_best_model()
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        return

    # Create environment with GUI
    print(f"\n🌐 Creating SUMO environment with GUI...")
    env = SumoEnv(
        sumo_cfg_file=temp_config_path,
        toll_edge_ids=["106130759", "360361373", "48290550", "4414080#0", "4402297"],
        sim_max_steps=duration_seconds,
        time_slot_duration=900,  # 15 minutes
        sumo_gui=True,  # Enable GUI
        seed=42,
        sim_step_length=1,
    )

    # Load agent
    print(f"🤖 Loading trained agent...")
    agent = load_agent(model_path, env.observation_space, env.action_space)

    # Initialize simulation
    obs, _ = env.reset()
    done = False
    step_count = 0
    agent_mode = False

    print(f"\n🚀 Starting simulation...")
    print(f"📍 Current mode: BASELINE (no toll pricing)")
    print(f"🔄 Will switch to AGENT mode at {switch_time_hours:.1f} hours")
    print(f"⏸️  Press Ctrl+C to stop simulation early")

    try:
        while not done:
            current_time_seconds = env.current_sim_step
            current_time_hours = current_time_seconds / 3600.0

            # Check if we should switch to agent mode
            if not agent_mode and current_time_seconds >= switch_time_seconds:
                agent_mode = True
                print(f"\n🔄 SWITCHING TO AGENT MODE at {current_time_hours:.2f} hours!")
                print(f"🤖 Agent is now controlling toll prices...")

            # Choose action based on current mode
            if agent_mode:
                # Use trained agent
                with torch.no_grad():
                    obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                    action_tensor, _, _ = agent.actor_critic.act(obs_tensor)
                    action = action_tensor.cpu().numpy().flatten()
            else:
                # Use baseline (no pricing)
                action = np.zeros(env.action_space.shape)

            # Step the simulation
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            obs = next_obs
            step_count += 1

            # Progress updates every 5 minutes (300 seconds)
            if current_time_seconds % 300 == 0:
                mode_str = "AGENT" if agent_mode else "BASELINE"
                time_str = f"{int(current_time_hours):02d}:{int((current_time_hours % 1) * 60):02d}"
                progress = (current_time_seconds / duration_seconds) * 100

                # Get current toll prices if in agent mode
                toll_info = ""
                if agent_mode and hasattr(env, 'current_toll_profile'):
                    current_slot = min(int(current_time_seconds // 900), len(env.current_toll_profile) - 1)
                    current_toll = env.current_toll_profile[current_slot]
                    toll_info = f" | Toll: €{current_toll:.2f}"

                print(f"⏰ {time_str} | {mode_str} | Progress: {progress:.1f}%{toll_info}")

            # Add delay for visualization
            if step_delay > 0:
                time.sleep(step_delay)

    except KeyboardInterrupt:
        print(f"\n⏹️  Simulation stopped by user at {current_time_hours:.2f} hours")

    # Get final results
    episode_info = env.get_episode_info()

    # Calculate departures
    total_departures = 0
    departures_by_slot = np.zeros(96)  # 24 hours in 15-min slots
    if hasattr(env, "departed_vehicles_log") and env.departed_vehicles_log:
        for time_sec, departures, slot_idx in env.departed_vehicles_log:
            total_departures += departures
            if 0 <= slot_idx < 96:
                departures_by_slot[slot_idx] += departures

    # Calculate revenue if agent was used
    total_revenue = 0.0
    if hasattr(env, 'step_revenue_log'):
        for revenue, _ in env.step_revenue_log:
            total_revenue += revenue

    print(f"\n📊 SIMULATION RESULTS")
    print(f"=" * 30)
    print(f"🚗 Total departures: {total_departures:,}")
    print(f"💰 Total revenue: €{total_revenue:,.2f}")
    print(f"📈 Total steps: {step_count:,}")
    print(f"⏱️  Switch occurred: {'Yes' if agent_mode else 'No'}")

    if agent_mode:
        # Calculate metrics for agent period
        switch_slot = int(switch_time_seconds // 900)
        agent_departures = np.sum(departures_by_slot[switch_slot:])
        baseline_departures = np.sum(departures_by_slot[:switch_slot])

        print(f"📊 Baseline period departures: {baseline_departures:,}")
        print(f"🤖 Agent period departures: {agent_departures:,}")

        if hasattr(env, 'current_toll_profile'):
            avg_toll = np.mean(env.current_toll_profile[switch_slot:])
            print(f"💵 Average toll (agent period): €{avg_toll:.2f}")

    # Clean up
    env.close()

    # Clean up temporary files
    try:
        os.remove(temp_config_path)
        os.remove(gui_settings_path)
        print(f"🧹 Cleaned up temporary files")
    except OSError:
        pass

    print(f"\n✅ Interactive simulation completed!")


def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(
        description="Interactive Simulation: Baseline → Agent Switch",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python interactive_simulation_gui.py --switch_time 7.5
  python interactive_simulation_gui.py --switch_time 8.0 --scenario typical_weekday
  python interactive_simulation_gui.py --switch_time 17.0 --scenario weekend --duration 12.0
  python interactive_simulation_gui.py --switch_time 6.5 --delay 0.05  # Faster simulation
        """
    )

    parser.add_argument(
        "--switch_time",
        type=float,
        required=True,
        help="Time to switch from baseline to agent (hours, e.g., 7.5 for 7:30 AM)"
    )

    parser.add_argument(
        "--scenario",
        type=str,
        default="default",
        choices=list(BASELINE_SCENARIOS.keys()),
        help="Traffic scenario to use. Options: " + ", ".join(BASELINE_SCENARIOS.keys())
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=24.0,
        help="Total simulation duration in hours (default: 24.0)"
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=0.1,
        help="Delay between simulation steps in seconds (default: 0.1, use 0 for fastest)"
    )

    args = parser.parse_args()

    # Validate switch time
    if args.switch_time < 0 or args.switch_time >= args.duration:
        print(f"❌ Error: Switch time ({args.switch_time}) must be between 0 and {args.duration} hours")
        return

    # Show available scenarios
    print(f"📋 Available scenarios:")
    for scenario_key, scenario_info in BASELINE_SCENARIOS.items():
        marker = " ← SELECTED" if scenario_key == args.scenario else ""
        print(f"   • {scenario_key}: {scenario_info['description']}{marker}")

    # Confirm with user in interactive mode
    if os.isatty(0):  # Interactive terminal
        print(f"\n🎯 Configuration:")
        print(f"   Switch time: {args.switch_time:.1f} hours ({int(args.switch_time)}:{int((args.switch_time % 1) * 60):02d})")
        print(f"   Scenario: {args.scenario}")
        print(f"   Duration: {args.duration:.1f} hours")
        print(f"   Step delay: {args.delay}s")

        confirm = input(f"\n🚀 Start simulation? (y/N): ").strip().lower()
        if confirm != 'y':
            print("Simulation cancelled.")
            return

    # Run the simulation
    run_interactive_simulation(
        switch_time_hours=args.switch_time,
        scenario=args.scenario,
        duration_hours=args.duration,
        step_delay=args.delay
    )


if __name__ == "__main__":
    main()