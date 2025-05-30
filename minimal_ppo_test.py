#!/usr/bin/env python3
"""
Ultra-minimal PPO test with data collection and visualization
"""

import os
import sys
import numpy as np
import torch
import random
import matplotlib.pyplot as plt
import time
from collections import defaultdict

# Add the current directory to Python path
sys.path.append(os.getcwd())

from sumo_env import SumoEnv
from ppo_sumo import PPO
import wandb

def ultra_fast_ppo_test():
    """Run ultra-fast PPO test with data collection and plotting"""

    # Disable wandb for fastest test
    wandb.init(mode="disabled")

    # Find SUMO config
    workspace_root = os.getcwd()
    sumo_cfg_file_path = os.path.join(
        workspace_root, "ITSC2020_CAV_impact", "workspace", "M50_simulation.sumo.cfg"
    )

    if not os.path.exists(sumo_cfg_file_path):
        print(f"Error: SUMO config not found")
        return

    print("🚀 Ultra-fast PPO test with visualization starting...")

    # Ultra-minimal environment
    env = SumoEnv(
        sumo_cfg_file=sumo_cfg_file_path,
        sumo_gui=False,
        sim_max_steps=50,  # Slightly longer episodes for better demand data
        time_slot_duration=25,  # 2 slots of 25 seconds each
        driver_flexibility_prob=0.05,  # Some processing for demand shifting
        max_toll_value=3.0,
        seed=42,
        verbose=False,
        performance_mode=True,
    )

    print(f"Environment: {env.sim_max_steps} steps/episode, {env.num_time_slots} time slots")

    # Data collection containers
    training_data = {
        'episode_rewards': [],
        'episode_numbers': [],
        'global_steps': [],
        'actor_losses': [],
        'critic_losses': [],
        'optimization_steps': []
    }

    demand_data = {
        'all_episodes': [],  # Will store demand patterns for each episode
        'episode_actions': [],  # Will store actions (toll policies) for each episode
    }

    # Ultra-minimal PPO configuration
    device = torch.device("cpu")

    # Seed everything
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    env.action_space.seed(42)
    env.observation_space.seed(42)

    # Monkey patch PPO to collect training data
    class DataCollectingPPO(PPO):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.episode_actions = []  # Track actions for each episode

        def roll_out(self, env):
            """Override rollout to collect episode data"""
            # Store the action used in this rollout
            current_action = None

            # Call parent rollout
            assert self._last_obs is not None, "No previous observation"

            action_shape = env.action_space.shape
            episode_demand_log = []

            # Run the policy for T timestep
            for step in range(self.memory_size):
                with torch.no_grad():
                    obs_tensor = torch.tensor(
                        self._last_obs, dtype=torch.float32, device=self.device
                    ).unsqueeze(0)

                    action, action_logprob, value = self.actor_critic.act(obs_tensor)

                if self.continous_action:
                    action = action.cpu().numpy().reshape(action_shape)
                else:
                    action = action.item()

                action_logprob = action_logprob.item()
                value = value.item()

                # Store the first action of this rollout
                if step == 0:
                    current_action = action.copy() if hasattr(action, 'copy') else action

                clipped_action = action
                if self.continous_action:
                    clipped_action = np.clip(
                        action, self.action_space.low, self.action_space.high
                    )

                next_obs, reward, terminated, truncated, info = env.step(clipped_action)
                self.global_step += 1
                self.memory.push(self._last_obs, action, reward, value, action_logprob)
                self._last_obs = next_obs
                self._episode_reward += reward

                if terminated or truncated:
                    if truncated:
                        with torch.no_grad():
                            input_tensor = torch.tensor(
                                next_obs, dtype=torch.float32, device=self.device
                            )
                            last_value = self.actor_critic.get_value(input_tensor)
                    else:
                        last_value = 0

                    self.memory.GAE_cal(last_value)

                    # Collect episode data
                    training_data['episode_rewards'].append(self._episode_reward)
                    training_data['episode_numbers'].append(self.episode_count)
                    training_data['global_steps'].append(self.global_step)

                    # Collect demand data for this episode
                    episode_demand = []
                    for time_sec, num_departed in env.departed_vehicles_log:
                        episode_demand.append((time_sec, num_departed))

                    demand_data['all_episodes'].append({
                        'episode': self.episode_count,
                        'action': current_action.copy() if hasattr(current_action, 'copy') else current_action,
                        'demand_log': episode_demand.copy(),
                        'reward': self._episode_reward
                    })

                    self._last_obs, _ = env.reset()
                    self.episode_count += 1
                    self._episode_reward = 0

            with torch.no_grad():
                input_tensor = torch.tensor(next_obs, dtype=torch.float32, device=self.device)
                last_value = self.actor_critic.get_value(input_tensor)
            self.memory.GAE_cal(last_value)

        def optimise(self):
            """Override optimize to collect training metrics"""
            entropy_loss_list = []
            actor_loss_list = []
            critic_loss_list = []

            for _ in range(self.K_epochs):
                data = self.memory.sample(self.minibatch_size, self.device)

                for minibatch in data:
                    actor_loss, critic_loss, entropy_loss, kl_apx = self.compute_loss(minibatch)

                    entropy_loss_list.append(-entropy_loss.item())
                    actor_loss_list.append(actor_loss.item())
                    critic_loss_list.append(critic_loss.item())

                    if self.early_stop and kl_apx > self.kl_threshold:
                        self._early_stop_count += 1
                        continue

                    self.actor_critic_opt.zero_grad()
                    if self.cal_total_loss:
                        total_loss = actor_loss + self.c1 * critic_loss - self.c2 * entropy_loss
                        total_loss.backward()
                    else:
                        actor_loss.backward()
                        critic_loss.backward()

                    torch.nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                    self.actor_critic_opt.step()

            # Store optimization metrics
            training_data['actor_losses'].append(np.mean(actor_loss_list))
            training_data['critic_losses'].append(np.mean(critic_loss_list))
            training_data['optimization_steps'].append(len(training_data['optimization_steps']))

            self.memory.reset()

    ppo = DataCollectingPPO(
        gamma=0.99,
        lamb=0.95,
        eps_clip=0.2,
        K_epochs=2,  # Only 2 epochs
        observation_space=env.observation_space,
        action_space=env.action_space,
        num_cells=16,  # Tiny network
        layer_num=2,
        actor_lr=3e-4,
        critic_lr=3e-4,
        memory_size=64,  # Tiny buffer - only 64 steps
        minibatch_size=16,  # Tiny batches
        max_training_iter=300,  # Increased slightly for better data
        cal_total_loss=True,
        c1=0.5,
        c2=0.01,
        early_stop=False,
        kl_threshold=0.15,
        parameters_hardshare=False,
        max_grad_norm=0.5,
        device=device,
    )

    print("Starting ultra-fast training...")
    print(f"Total steps: {ppo.max_training_iter}")
    print(f"Episodes needed: ~{ppo.max_training_iter // env.sim_max_steps}")

    # Start training
    start_time = time.time()
    ppo.train(env)
    total_time = time.time() - start_time

    env.close()

    print(f"\n✅ Training completed in {total_time:.1f} seconds!")
    print(f"Total episodes: {ppo.episode_count}")

    # Create comprehensive plots
    create_comprehensive_plots(training_data, demand_data, env.num_time_slots, env.time_slot_duration)

    if total_time < 300:  # 5 minutes
        print("🎉 Great! PPO training is working efficiently.")
        print("📊 Check the generated plots for training progress and demand analysis!")
    else:
        print("⚠️  Still slow. Consider running overnight or optimizing further.")

def create_comprehensive_plots(training_data, demand_data, num_time_slots, time_slot_duration):
    """Create comprehensive plots showing training progress and demand patterns"""

    # Create a figure with multiple subplots
    fig = plt.figure(figsize=(16, 12))

    # 1. Training Progress - Episode Rewards
    plt.subplot(2, 3, 1)
    if training_data['episode_rewards']:
        plt.plot(training_data['episode_numbers'], training_data['episode_rewards'], 'b-', marker='o', markersize=4)
        plt.title('Training Progress: Episode Rewards')
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.grid(True, alpha=0.3)

    # 2. Training Losses
    plt.subplot(2, 3, 2)
    if training_data['actor_losses'] and training_data['critic_losses']:
        steps = range(len(training_data['actor_losses']))
        plt.plot(steps, training_data['actor_losses'], 'r-', label='Actor Loss', marker='o', markersize=3)
        plt.plot(steps, training_data['critic_losses'], 'g-', label='Critic Loss', marker='s', markersize=3)
        plt.title('Training Losses')
        plt.xlabel('Optimization Step')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)

    # 3. Demand Over Time - First Episode vs Last Episode
    plt.subplot(2, 3, 3)
    if len(demand_data['all_episodes']) >= 2:
        first_ep = demand_data['all_episodes'][0]
        last_ep = demand_data['all_episodes'][-1]

        # Convert demand logs to time series
        def process_demand_log(demand_log, max_time):
            times = [0]
            departures = [0]
            for time_sec, num_departed in demand_log:
                times.append(time_sec)
                departures.append(num_departed)
            return times, departures

        max_time = max(first_ep['demand_log'][-1][0] if first_ep['demand_log'] else 50,
                      last_ep['demand_log'][-1][0] if last_ep['demand_log'] else 50)

        first_times, first_departures = process_demand_log(first_ep['demand_log'], max_time)
        last_times, last_departures = process_demand_log(last_ep['demand_log'], max_time)

        plt.plot(first_times, first_departures, 'r-', marker='o', markersize=3,
                label=f'Episode 1 (R={first_ep["reward"]:.1f})')
        plt.plot(last_times, last_departures, 'b-', marker='s', markersize=3,
                label=f'Episode {last_ep["episode"]} (R={last_ep["reward"]:.1f})')

        plt.title('Demand Over Time: First vs Last Episode')
        plt.xlabel('Simulation Time (s)')
        plt.ylabel('Vehicles Departed')
        plt.legend()
        plt.grid(True, alpha=0.3)

    # 4. Demand Distribution by Time Slots
    plt.subplot(2, 3, 4)
    if demand_data['all_episodes']:
        # Aggregate demand by time slots for all episodes
        slot_demands = defaultdict(list)

        for ep_data in demand_data['all_episodes']:
            slot_totals = np.zeros(num_time_slots)
            for time_sec, num_departed in ep_data['demand_log']:
                slot_idx = int((time_sec - 1) / time_slot_duration)  # -1 to account for step timing
                slot_idx = max(0, min(slot_idx, num_time_slots - 1))
                slot_totals[slot_idx] += num_departed

            for slot_idx, total in enumerate(slot_totals):
                slot_demands[slot_idx].append(total)

        # Plot box plots for each slot
        slot_indices = list(range(num_time_slots))
        slot_data = [slot_demands[i] for i in slot_indices]

        plt.boxplot(slot_data, labels=[f'Slot {i+1}' for i in slot_indices])
        plt.title('Demand Distribution by Time Slot')
        plt.xlabel('Time Slot')
        plt.ylabel('Vehicles Departed')
        plt.grid(True, alpha=0.3)

    # 5. Actions (Toll Policies) Over Episodes
    plt.subplot(2, 3, 5)
    if demand_data['all_episodes']:
        episodes = []
        actions_by_slot = [[] for _ in range(num_time_slots)]

        for ep_data in demand_data['all_episodes']:
            episodes.append(ep_data['episode'])
            action = ep_data['action']
            if hasattr(action, '__len__'):  # Array-like action
                for slot_idx, toll in enumerate(action):
                    if slot_idx < num_time_slots:
                        actions_by_slot[slot_idx].append(toll)

        # Plot toll policies over time
        for slot_idx in range(num_time_slots):
            if actions_by_slot[slot_idx]:
                plt.plot(episodes[:len(actions_by_slot[slot_idx])], actions_by_slot[slot_idx],
                        marker='o', markersize=3, label=f'Slot {slot_idx+1}')

        plt.title('Toll Policies Over Episodes')
        plt.xlabel('Episode')
        plt.ylabel('Toll Value')
        plt.legend()
        plt.grid(True, alpha=0.3)

    # 6. Reward vs Demand Variance
    plt.subplot(2, 3, 6)
    if demand_data['all_episodes']:
        rewards = []
        demand_variances = []

        for ep_data in demand_data['all_episodes']:
            rewards.append(ep_data['reward'])

            # Calculate demand variance for this episode
            slot_totals = np.zeros(num_time_slots)
            for time_sec, num_departed in ep_data['demand_log']:
                slot_idx = int((time_sec - 1) / time_slot_duration)
                slot_idx = max(0, min(slot_idx, num_time_slots - 1))
                slot_totals[slot_idx] += num_departed

            demand_variances.append(np.var(slot_totals))

        plt.scatter(demand_variances, rewards, alpha=0.7, s=50)
        plt.title('Reward vs Demand Variance')
        plt.xlabel('Demand Variance (across time slots)')
        plt.ylabel('Episode Reward')
        plt.grid(True, alpha=0.3)

        # Add trend line if enough data
        if len(rewards) > 3:
            z = np.polyfit(demand_variances, rewards, 1)
            p = np.poly1d(z)
            plt.plot(demand_variances, p(demand_variances), "r--", alpha=0.8,
                    label=f'Trend: R = {z[0]:.2f}*Var + {z[1]:.2f}')
            plt.legend()

    plt.tight_layout()

    # Save the plot
    plot_filename = f"ppo_sumo_results_{int(time.time())}.png"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"📊 Comprehensive plot saved as: {plot_filename}")

    # Also create a summary table
    print(f"\n📈 Training Summary:")
    print(f"Episodes completed: {len(demand_data['all_episodes'])}")
    if training_data['episode_rewards']:
        print(f"Best reward: {max(training_data['episode_rewards']):.2f}")
        print(f"Average reward: {np.mean(training_data['episode_rewards']):.2f}")
        print(f"Final reward: {training_data['episode_rewards'][-1]:.2f}")

    # Show the plot
    plt.show()

if __name__ == "__main__":
    ultra_fast_ppo_test()