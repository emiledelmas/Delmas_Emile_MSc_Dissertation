# -*- coding: utf-8 -*-
"""
---
This implementation is a single file notebook PPO implementation.
The implementation is based on the PPO implementation of [**OpenAI Spinning Up**](https://github.com/openai/spinningup/tree/master)
and [**Stable-Baseline3**](https://github.com/DLR-RM/stable-baselines3). This implementation uses [*wandb*](https://wandb.ai/site)
to log the performance. The performance is evaluated against **Stable-Baseline3** in Mujoco environments. The result can be view
[here](https://api.wandb.ai/links/tcd-clearway/kh37ft8v).
"""

from torch import nn
import torch.nn.functional as F
import torch
from torch.distributions import Categorical, Normal
import gymnasium as gym
from tqdm.notebook import tnrange
import numpy as np
import scipy
import wandb
from gymnasium.spaces import Box, Discrete
import os
import random
from gymnasium.wrappers.record_video import RecordVideo
from gymnasium.wrappers import NormalizeObservation
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # FIXED: Use non-GUI backend for sweep runs
import io
from PIL import Image
import argparse

# Add SumoEnv import
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from sumo_env import SumoEnv


def discount_cumsum(x, discount):
    """
    magic from rllab for computing discounted cumulative sums of vectors.

    input:
        vector x,
        [x0,
         x1,
         x2]

    output:
        [x0 + discount * x1 + discount^2 * x2,
         x1 + discount * x2,
         x2]
    """
    return scipy.signal.lfilter([1], [1, float(-discount)], x[::-1], axis=0)[::-1]


def combined_shape(length, shape=None):
    """
    Helper function makes sure the shape of experience is correct for the buffer

    Args:
        length (int): _description_
        shape (tuple[int,int], optional): _description_. Defaults to None.

    Returns:
        tuple[int,int]: correct shape
    """
    if shape is None:
        return (length,)
    return (length, shape) if np.isscalar(shape) else (length, *shape)


# TODO: This buffer cannot recompute GAE. Maybe change it in the future
class PPOBuffer:
    """
    A buffer to store the rollout experience from OpenAI spinningup
    """

    def __init__(self, observation_dim, action_dim, capacity, gamma, lam):
        self.obs_buf = np.zeros(
            combined_shape(capacity, observation_dim), dtype=np.float32
        )
        self.act_buf = np.zeros(combined_shape(capacity, action_dim), dtype=np.float32)
        self.adv_buf = np.zeros(capacity, dtype=np.float32)
        self.rew_buf = np.zeros(capacity, dtype=np.float32)
        self.rtg_buf = np.zeros(capacity, dtype=np.float32)
        self.val_buf = np.zeros(capacity, dtype=np.float32)
        self.logp_buf = np.zeros(capacity, dtype=np.float32)
        self.capacity = capacity
        self.idx = 0
        self.path_idx = 0
        self.gamma = gamma
        self.lam = lam

    def push(self, obs, act, rew, val, logp):
        assert self.idx < self.capacity
        self.obs_buf[self.idx] = obs
        self.act_buf[self.idx] = act
        self.rew_buf[self.idx] = rew
        self.val_buf[self.idx] = val
        self.logp_buf[self.idx] = logp

        self.idx += 1

    def GAE_cal(self, last_val):
        """Calculate the GAE when an episode is ended

        Args:
            last_val (int): last state value, it is zero when the episode is terminated.
            it's v(s_{t+1}) when the state truncate at t.
        """
        path_slice = slice(self.path_idx, self.idx)
        # to make the deltas the same dim
        rewards = np.append(self.rew_buf[path_slice], last_val)
        vals = np.append(self.val_buf[path_slice], last_val)

        deltas = rewards[:-1] + self.gamma * vals[1:] - vals[:-1]
        self.adv_buf[path_slice] = discount_cumsum(deltas, self.gamma * self.lam)

        ### OpenAI spinning up implemetation comment: No ideal, big value loss when episode rewards are large
        # self.rtg_buf[path_slice] = discount_cumsum(rewards, self.gamma)[:-1]

        ### OpenAI stable_baseline3 implementation
        ### in David Silver Lecture 4: https://www.youtube.com/watch?v=PnHCvfgC_ZA
        ### TD(lambda) estimator, see "Telescoping in TD(lambda)"
        self.rtg_buf[path_slice] = self.adv_buf[path_slice] + self.val_buf[path_slice]

        self.path_idx = self.idx

    def sample(self, minibatch_size, device):
        """This method sample a list of minibatches from the memory

        Args:
            minibatch_size (int): size of minibatch, usually 2^n
            device (object): CPU or GPU

        Returns:
            list: a list of minibatches
        """
        assert self.idx == self.capacity, (
            f"The buffer is not full, \
              self.idx:{self.idx} and self.capacity:{self.capacity}"
        )
        # normalise advantage
        self.adv_buf = (self.adv_buf - np.mean(self.adv_buf)) / (
            np.std(self.adv_buf) + 1e-8
        )

        inds = np.arange(self.capacity)

        np.random.shuffle(inds)

        data = []
        for start in range(0, self.capacity, minibatch_size):
            end = start + minibatch_size
            minibatch_inds = inds[start:end]
            minibatch = dict(
                obs=self.obs_buf[minibatch_inds],
                act=self.act_buf[minibatch_inds],
                rtg=self.rtg_buf[minibatch_inds],
                adv=self.adv_buf[minibatch_inds],
                logp=self.logp_buf[minibatch_inds],
            )
            data.append(
                {
                    k: torch.as_tensor(v, dtype=torch.float32, device=device)
                    for k, v in minibatch.items()
                }
            )

        return data

    def reset(self):
        # reset the index
        self.idx, self.path_idx = 0, 0


def layer_init(layer, std=np.sqrt(2)):
    """Init the weights as the stable baseline3 so the performance is comparable.
       But it is not the ideal way to initialise the weights.

    Args:
        layer (_type_): layers
        std (_type_, optional): standard deviation. Defaults to np.sqrt(2).

    Returns:
        _type_: layers after init
    """
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class Actor_Net(nn.Module):
    def __init__(
        self,
        n_observations,
        n_actions,
        num_cells,
        continous_action,
        log_std_init=0.0,
        layer_num=3,
    ):
        super(Actor_Net, self).__init__()

        self.continous_action = continous_action
        self.action_dim = n_actions

        layers = []
        input_dim = n_observations
        for _ in range(layer_num):
            layers.append(layer_init(nn.Linear(input_dim, num_cells)))
            layers.append(nn.LayerNorm(num_cells))
            layers.append(nn.Tanh())
            input_dim = num_cells
        layers.append(layer_init(nn.Linear(num_cells, n_actions), std=0.01))

        self.network = nn.Sequential(*layers)

        if self.continous_action:
            log_std = log_std_init * np.ones(self.action_dim, dtype=np.float32)
            self.log_std = torch.nn.Parameter(
                torch.as_tensor(log_std), requires_grad=True
            )

    def forward(self, x):
        return self.network(x)

    def act(self, x):
        if self.continous_action:
            mu = self.forward(x)
            std = torch.exp(self.log_std)
            dist = Normal(mu, std)
        else:
            log_probs = F.log_softmax(self.forward(x), dim=1)
            dist = Categorical(log_probs)

        action = dist.sample()
        if self.continous_action:
            action_logprob = dist.log_prob(action).sum(axis=-1)
        else:
            action_logprob = dist.log_prob(action)

        return action, action_logprob

    def logprob_ent_from_state_acton(self, x, act):
        if self.continous_action:
            mu = self.forward(x)
            std = torch.exp(self.log_std)
            dist = Normal(mu, std)
            act_logp = dist.log_prob(act).sum(axis=-1)
        else:
            dist = Categorical(F.softmax(self.forward(x), dim=1))
            act_logp = dist.log_prob(act)
        entropy = dist.entropy()

        return entropy, act_logp


class Critic_Net(nn.Module):
    def __init__(self, n_observations, num_cells, layer_num=3):
        super(Critic_Net, self).__init__()

        layers = []
        input_dim = n_observations
        for _ in range(layer_num):
            layers.append(layer_init(nn.Linear(input_dim, num_cells)))
            layers.append(nn.LayerNorm(num_cells))
            layers.append(nn.Tanh())
            input_dim = num_cells
        layers.append(layer_init(nn.Linear(num_cells, 1), std=1.0))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class Actor_Critic_net(nn.Module):
    def __init__(
        self,
        obs_dim,
        act_dim,
        hidden_dim,
        continous_action,
        continous_observation,
        parameters_hardshare,
        log_std_init=0.0,
        layer_num=3,
    ):
        super(Actor_Critic_net, self).__init__()

        self.parameters_hardshare = parameters_hardshare
        self.continous_action = continous_action
        self.continous_observation = continous_observation
        self.action_dim = act_dim
        self.obs_dim = obs_dim

        if self.parameters_hardshare:
            layers = []
            input_dim = obs_dim
            for _ in range(layer_num):
                layers.append(layer_init(nn.Linear(input_dim, hidden_dim)))
                layers.append(nn.LayerNorm(hidden_dim))
                layers.append(nn.Tanh())
                input_dim = hidden_dim

            self.shared_network = nn.Sequential(*layers)
            self.actor_head = layer_init(nn.Linear(hidden_dim, act_dim), std=0.01)
            self.critic_head = layer_init(nn.Linear(hidden_dim, 1), std=1.0)

            if self.continous_action:
                log_std = log_std_init * np.ones(self.action_dim, dtype=np.float32)
                self.log_std = torch.nn.Parameter(
                    torch.as_tensor(log_std), requires_grad=True
                )
        else:
            self.actor = Actor_Net(
                obs_dim, act_dim, hidden_dim, continous_action, log_std_init, layer_num
            )
            self.critic = Critic_Net(obs_dim, hidden_dim, layer_num)

    def forward(self, x):
        if not self.continous_observation:
            x = F.one_hot(x.long(), num_classes=self.obs_dim).float()
        if self.parameters_hardshare:
            x = self.shared_network(x)
            actor_logits = self.actor_head(x)
            value = self.critic_head(x)
        else:
            actor_logits = self.actor(x)
            value = self.critic(x)
        return actor_logits, value

    def get_value(self, x):
        if not self.continous_observation:
            x = F.one_hot(x.long(), num_classes=self.obs_dim).float()

        if self.parameters_hardshare:
            # For shared parameters, use forward method and extract value
            _, value = self.forward(x)
            return value.item()
        else:
            # For separate parameters, use critic directly
            return self.critic(x).item()

    def act(self, x):
        if self.continous_action:
            mu, value = self.forward(x)
            log_std = self.log_std if self.parameters_hardshare else self.actor.log_std
            std = torch.exp(log_std)
            dist = Normal(mu, std)
        else:
            actor_logits, value = self.forward(x)
            log_probs = F.log_softmax(actor_logits, dim=-1)
            dist = Categorical(log_probs)

        action = dist.sample()
        if self.continous_action:
            action_logprob = dist.log_prob(action).sum(axis=-1)
        else:
            action_logprob = dist.log_prob(action)

        return action, action_logprob, value

    def logprob_ent_from_state_acton(self, x, action):
        if self.continous_action:
            mu, value = self.forward(x)
            log_std = self.log_std if self.parameters_hardshare else self.actor.log_std
            std = torch.exp(log_std)
            dist = Normal(mu, std)
            action_logp = dist.log_prob(action).sum(axis=-1)
        else:
            actor_logits, value = self.forward(x)
            log_probs = F.log_softmax(actor_logits, dim=-1)
            dist = Categorical(log_probs)
            action_logp = dist.log_prob(action)
        entropy = dist.entropy().sum(axis=-1)

        return entropy, action_logp, value


class PPO:
    def __init__(
        self,
        gamma,
        lamb,
        eps_clip,
        K_epochs,
        observation_space,
        action_space,
        num_cells,
        layer_num,
        actor_lr,
        critic_lr,
        memory_size,
        minibatch_size,
        max_training_iter,
        cal_total_loss,
        c1,
        c2,
        early_stop,
        kl_threshold,
        parameters_hardshare,
        max_grad_norm,
        device,
    ):
        """Init

        Args:
            gamma (float): discount factor of future value
            lamb (float): lambda factor from GAE from 0 to 1
            eps_clip (float): clip range, usually 0.2
            K_epochs (in): how many times learn from one batch
            action_space (tuple[int, int]): action space of environment
            num_cells (int): how many cells per hidden layer
            critic_lr (float): learning rate of the critic
            memory_size (int): the size of rollout buffer
            minibatch_size (int): minibatch size
            cal_total_loss (bool): add entropy loss to the actor loss or not
            c1 (float): coefficient for value loss
            c2 (float): coefficient for entropy loss
            kl_threshold (float): approx kl divergence, use for early stop
            parameters_hardshare (bool): whether to share the first two layers of actor and critic
            device (_type_): tf device

        """
        self.gamma = gamma
        self.lamb = lamb
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.max_training_iter = max_training_iter

        self.observation_space = observation_space
        self.action_space = action_space
        self.memory_size = memory_size
        self.minibatch_size = minibatch_size

        self.cal_total_loss = cal_total_loss
        self.c1 = c1
        self.c2 = c2
        self.early_stop = early_stop
        self.kl_threshold = kl_threshold

        self.parameters_hardshare = parameters_hardshare
        self.episode_count = 1
        self.max_grad_norm = max_grad_norm
        self.global_step = 0

        self._last_obs = None
        self._episode_reward = 0
        self._early_stop_count = 0

        # Initialize demand tracking for baseline comparison
        self.baseline_demand_variance = None  # Will be set from first few episodes
        self.demand_variance_history = []
        self.best_demand_variance = float('inf')
        self.best_episode_data = None

        if isinstance(action_space, Box):
            self.continous_action = True
        elif isinstance(action_space, Discrete):
            self.continous_action = False
        else:
            raise AssertionError(f"action space is not valid {action_space}")

        if isinstance(observation_space, Box):
            self.continous_observation = True
        elif isinstance(observation_space, Discrete):
            self.continous_observation = False
        else:
            raise AssertionError(f"observation space is not valid {observation_space}")

        self.actor_critic = Actor_Critic_net(
            observation_space.shape[0]
            if self.continous_observation
            else observation_space.n,
            action_space.shape[0] if self.continous_action else action_space.n,
            num_cells,
            self.continous_action,
            self.continous_observation,
            parameters_hardshare,
            layer_num=layer_num,
        ).to(device)

        if parameters_hardshare:
            ### eps=1e-5 follows stable-baseline3
            self.actor_critic_opt = torch.optim.Adam(
                self.actor_critic.parameters(), lr=actor_lr, eps=1e-5
            )

        else:
            self.actor_critic_opt = torch.optim.Adam(
                [
                    {
                        "params": self.actor_critic.actor.parameters(),
                        "lr": actor_lr,
                        "eps": 1e-5,
                    },
                    {
                        "params": self.actor_critic.critic.parameters(),
                        "lr": critic_lr,
                        "eps": 1e-5,
                    },
                ]
            )

        self.memory = PPOBuffer(
            observation_space.shape, action_space.shape, memory_size, gamma, lamb
        )

        self.device = device

        # Monitor weights and gradients - handle both shared and separate parameter cases
        if parameters_hardshare:
            # For shared parameters, watch the entire actor_critic network
            wandb.watch(self.actor_critic, log="all", log_freq=1000)
        else:
            # For separate parameters, watch actor and critic separately
            wandb.watch(self.actor_critic.actor, log="all", log_freq=1000, idx=1)
            wandb.watch(self.actor_critic.critic, log="all", log_freq=1000, idx=2)

    def roll_out(self, env):
        """rollout for experience

        Args:
            env (gymnasium.Env): environment from gymnasium
        """

        assert self._last_obs is not None, "No previous observation"

        action_shape = env.action_space.shape
        # Run the policy for T timestep
        for _ in range(self.memory_size):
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

            ### Clipping actions when they are reals is important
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
                        input_tensor = (
                            torch.tensor(
                                next_obs, dtype=torch.float32, device=self.device
                            )
                            if self.continous_observation
                            else torch.tensor(
                                next_obs, dtype=torch.long, device=self.device
                            )
                        )
                        last_value = self.actor_critic.get_value(input_tensor)
                else:
                    last_value = 0

                self.memory.GAE_cal(last_value)

                # FIXED: Extract demand data BEFORE reset while data is still available
                print(f"DEBUG: About to extract demand data for episode {self.episode_count}")
                try:
                    demand_log_data = self._extract_and_log_demand_data(env)
                    log_data = {"episode_reward": self._episode_reward}
                    log_data.update(demand_log_data)
                    print(f"DEBUG: Successfully extracted {len(demand_log_data)} demand metrics")
                except Exception as e:
                    print(f"Warning: Could not extract demand data: {e}")
                    import traceback
                    traceback.print_exc()

                # NOW reset the environment (this clears the departed_vehicles_log)
                self._last_obs, _ = env.reset()

                wandb.log(log_data, step=self.global_step)

                self.episode_count += 1

                print(
                    f"WANDB LOG: Logging episode_reward: {self._episode_reward} at global_step: {self.global_step}"
                )  # DEBUG PRINT

                self._episode_reward = 0

        with torch.no_grad():
            input_tensor = (
                torch.tensor(next_obs, dtype=torch.float32, device=self.device)
                if self.continous_observation
                else torch.tensor(next_obs, dtype=torch.long, device=self.device)
            )
            last_value = self.actor_critic.get_value(input_tensor)
        self.memory.GAE_cal(last_value)

    def _extract_and_log_demand_data(self, env):
        """
        Extract comprehensive demand data from the environment and prepare it for wandb logging.

        Args:
            env: The SumoEnv instance

        Returns:
            dict: Dictionary of data to log to wandb
        """
        log_data = {}

        # Skip if no demand data available
        if not hasattr(env, 'departed_vehicles_log'):
            # Only print in debug mode to avoid spam
            if hasattr(env, 'verbose') and env.verbose:
                print(f"DEBUG: Environment has no 'departed_vehicles_log' attribute")
            return log_data

        # Add SUMO debugging information - only in debug/verbose mode
        if hasattr(env, 'verbose') and env.verbose:
            try:
                if hasattr(env, 'traci_connected') and env.traci_connected:
                    import traci
                    vehicle_count = traci.vehicle.getIDCount()
                    sim_time = traci.simulation.getTime()
                    min_expected = traci.simulation.getMinExpectedNumber()
                    print(f"DEBUG: SUMO status - Time: {sim_time:.1f}s, Current vehicles: {vehicle_count}, Min expected: {min_expected}")
            except Exception as e:
                print(f"DEBUG: Could not get SUMO status: {e}")

        if not env.departed_vehicles_log:
            # Production logging: Less verbose but still informative
            print(f"WARNING: No demand data collected for episode {self.episode_count}")
            print(f"Episode duration: {env.current_sim_step} steps ({env.current_sim_step * env.sim_step_length:.1f}s)")
            return log_data

        # Production logging: Concise summary
        total_vehicles = sum(entry[1] for entry in env.departed_vehicles_log)
        print(f"Episode {self.episode_count}: Collected {len(env.departed_vehicles_log)} data points, {total_vehicles} total vehicles")

        # Extract basic parameters from environment
        num_time_slots = getattr(env, 'num_time_slots', 1)
        time_slot_duration = getattr(env, 'time_slot_duration', 300)
        current_toll_profile = getattr(env, 'current_toll_profile', np.zeros(num_time_slots))

        # Print parameters only in debug mode
        if hasattr(env, 'verbose') and env.verbose:
            print(f"DEBUG: num_time_slots={num_time_slots}, time_slot_duration={time_slot_duration}")
            print(f"DEBUG: toll_profile={current_toll_profile}")

        # Process demand data into time slots
        departures_per_slot = np.zeros(num_time_slots)
        demand_over_time = []

        for time_sec, num_departed in env.departed_vehicles_log:
            demand_over_time.append([time_sec, num_departed])

            # Calculate slot index (accounting for simulation step timing)
            if time_slot_duration > 0:
                slot_idx = int((time_sec - 1.0) / time_slot_duration)  # -1 for step timing
                slot_idx = max(0, min(slot_idx, num_time_slots - 1))
                departures_per_slot[slot_idx] += num_departed

        # Print processed data only in debug mode
        if hasattr(env, 'verbose') and env.verbose:
            print(f"DEBUG: departures_per_slot={departures_per_slot}")

        # Calculate demand metrics
        total_departures = np.sum(departures_per_slot)
        demand_variance = np.var(departures_per_slot) if total_departures > 0 else 0.0
        demand_std = np.std(departures_per_slot) if total_departures > 0 else 0.0

        # Print calculated metrics only in debug mode
        if hasattr(env, 'verbose') and env.verbose:
            print(f"DEBUG: total_departures={total_departures}, demand_variance={demand_variance}")

        # Track demand variance history
        self.demand_variance_history.append(demand_variance)

        # Update best performing episode tracking
        if demand_variance < self.best_demand_variance and total_departures > 0:
            self.best_demand_variance = demand_variance
            self.best_episode_data = {
                'episode': self.episode_count,
                'demand_variance': demand_variance,
                'departures_per_slot': departures_per_slot.copy(),
                'toll_profile': current_toll_profile.copy(),
                'total_departures': total_departures
            }

        # Establish baseline from early episodes (episodes 1-3) when tolls are likely minimal/random
        if self.episode_count <= 3:
            if self.baseline_demand_variance is None:
                self.baseline_demand_variance = demand_variance
            else:
                # Average with previous baseline estimates
                self.baseline_demand_variance = (self.baseline_demand_variance + demand_variance) / 2

        # Calculate demand distribution evenness (coefficient of variation)
        mean_demand = np.mean(departures_per_slot) if total_departures > 0 else 0.0
        demand_cv = demand_std / (mean_demand + 1e-8)  # Coefficient of variation

        # Calculate baseline comparison metrics
        variance_improvement = 0.0
        variance_improvement_pct = 0.0
        if self.baseline_demand_variance is not None and self.baseline_demand_variance > 0:
            variance_improvement = self.baseline_demand_variance - demand_variance
            variance_improvement_pct = (variance_improvement / self.baseline_demand_variance) * 100

        # Calculate policy effectiveness score
        total_toll_value = np.sum(current_toll_profile)
        # Effectiveness: variance reduction per unit of toll
        policy_effectiveness = variance_improvement / (total_toll_value + 1e-8) if total_toll_value > 0 else 0.0

        # Log basic demand metrics
        log_data.update({
            "demand/total_departures": total_departures,
            "demand/variance": demand_variance,
            "demand/std": demand_std,
            "demand/coefficient_of_variation": demand_cv,
            "demand/mean_per_slot": mean_demand,
        })

        # Log baseline comparison metrics
        if self.baseline_demand_variance is not None:
            log_data.update({
                "comparison/baseline_variance": self.baseline_demand_variance,
                "comparison/variance_improvement": variance_improvement,
                "comparison/variance_improvement_pct": variance_improvement_pct,
                "comparison/is_better_than_baseline": 1.0 if variance_improvement > 0 else 0.0,
            })

        # Log best episode comparison
        if self.best_episode_data is not None:
            log_data.update({
                "comparison/best_variance_so_far": self.best_demand_variance,
                "comparison/best_episode_number": self.best_episode_data['episode'],
                "comparison/episodes_since_best": self.episode_count - self.best_episode_data['episode'],
            })

        # Log demand per slot
        for i, demand in enumerate(departures_per_slot):
            log_data[f"demand/slot_{i+1}_departures"] = demand

        # Log toll policy
        for i, toll in enumerate(current_toll_profile):
            log_data[f"policy/slot_{i+1}_toll"] = toll

        # Calculate and log toll policy metrics
        toll_variance = np.var(current_toll_profile)
        max_toll = np.max(current_toll_profile)
        min_toll = np.min(current_toll_profile)
        toll_range = max_toll - min_toll

        log_data.update({
            "policy/toll_variance": toll_variance,
            "policy/toll_range": toll_range,
            "policy/max_toll": max_toll,
            "policy/min_toll": min_toll,
            "policy/total_toll_value": total_toll_value,
            "policy/effectiveness_score": policy_effectiveness,
        })

        # Calculate demand smoothness score (lower is better)
        # This measures how "smooth" the demand distribution is
        demand_smoothness = np.sum(np.abs(np.diff(departures_per_slot))) if len(departures_per_slot) > 1 else 0.0
        log_data["demand/smoothness_score"] = demand_smoothness

        # Log rolling average metrics (last 5 episodes)
        if len(self.demand_variance_history) >= 5:
            recent_avg_variance = np.mean(self.demand_variance_history[-5:])
            recent_variance_trend = np.polyfit(range(5), self.demand_variance_history[-5:], 1)[0]  # Slope
            log_data.update({
                "trends/recent_avg_variance": recent_avg_variance,
                "trends/variance_trend_slope": recent_variance_trend,  # Negative is improving
            })

        # Create and log demand visualization every few episodes
        if self.episode_count % 5 == 0 or self.episode_count <= 3:  # Log plots for early episodes and every 5th episode
            try:
                demand_plot = self._create_demand_plot(demand_over_time, departures_per_slot,
                                                     current_toll_profile, time_slot_duration)
                if demand_plot is not None:
                    log_data["demand/demand_over_time_plot"] = demand_plot
                    # Only print success in debug mode
                    if hasattr(env, 'verbose') and env.verbose:
                        print(f"DEBUG: Created demand plot for episode {self.episode_count}")
                # Remove else block to reduce spam in sweep mode
            except Exception as e:
                # Only print errors in debug mode
                if hasattr(env, 'verbose') and env.verbose:
                    print(f"Warning: Could not create demand plot: {e}")

        # Log demand distribution as histogram data
        if total_departures > 0:
            try:
                # Create histogram data for wandb
                slot_labels = [f"Slot {i+1}" for i in range(num_time_slots)]
                log_data["demand/departures_by_slot"] = wandb.Histogram(
                    np_histogram=(departures_per_slot, slot_labels)
                )
                # Only print success in debug mode
                if hasattr(env, 'verbose') and env.verbose:
                    print(f"DEBUG: Created demand histogram")
            except Exception as e:
                # Only print errors in debug mode
                if hasattr(env, 'verbose') and env.verbose:
                    print(f"Warning: Could not create demand histogram: {e}")

        # Log a summary table every 10 episodes
        if self.episode_count % 10 == 0:
            try:
                self._log_summary_table()
                # Only print success in debug mode
                if hasattr(env, 'verbose') and env.verbose:
                    print(f"DEBUG: Created summary table for episode {self.episode_count}")
            except Exception as e:
                # Only print errors in debug mode
                if hasattr(env, 'verbose') and env.verbose:
                    print(f"Warning: Could not create summary table: {e}")

        # Always print the final logging count (important for both debug and sweep)
        if hasattr(env, 'verbose') and env.verbose:
            print(f"DEBUG: Logging {len(log_data)} demand metrics to wandb")

        return log_data

    def _log_summary_table(self):
        """
        Create and log a summary table showing episode progression.
        """
        try:
            # Prepare data for the last 10 episodes or all available episodes
            recent_episodes = min(10, len(self.demand_variance_history))
            if recent_episodes == 0:
                return

            # Create table data
            table_data = []
            start_idx = max(0, len(self.demand_variance_history) - recent_episodes)

            for i, variance in enumerate(self.demand_variance_history[start_idx:], start=start_idx + 1):
                improvement = "N/A"
                if self.baseline_demand_variance is not None and self.baseline_demand_variance > 0:
                    improvement_pct = ((self.baseline_demand_variance - variance) / self.baseline_demand_variance) * 100
                    improvement = f"{improvement_pct:.1f}%"

                is_best = "✓" if variance == self.best_demand_variance else ""

                table_data.append([
                    i,  # Episode
                    f"{variance:.2f}",  # Variance
                    improvement,  # vs Baseline
                    is_best  # Best so far
                ])

            # Create wandb table
            columns = ["Episode", "Demand Variance", "vs Baseline", "Best"]
            table = wandb.Table(data=table_data, columns=columns)

            wandb.log({
                "summary/recent_episodes_table": table,
                "summary/baseline_reference": self.baseline_demand_variance or 0.0,
            }, step=self.global_step)

        except Exception as e:
            print(f"Error creating summary table: {e}")

    def _create_demand_plot(self, demand_over_time, departures_per_slot, toll_profile, time_slot_duration):
        """
        Create a comprehensive demand visualization plot.

        Args:
            demand_over_time: List of [time, departures] pairs
            departures_per_slot: Array of total departures per time slot
            toll_profile: Array of toll values per time slot
            time_slot_duration: Duration of each time slot in seconds

        Returns:
            wandb.Image: Plot as wandb image object
        """
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle(f'Traffic Demand Analysis - Episode {self.episode_count}', fontsize=16)

            # Plot 1: Demand over time (raw data)
            ax1 = axes[0, 0]
            if demand_over_time:
                times = [entry[0] for entry in demand_over_time]
                departures = [entry[1] for entry in demand_over_time]
                ax1.plot(times, departures, 'b-', marker='o', markersize=3, alpha=0.7)

                # Add vertical lines for time slot boundaries
                max_time = max(times) if times else time_slot_duration * len(toll_profile)
                for i in range(1, len(toll_profile)):
                    slot_boundary = i * time_slot_duration
                    if slot_boundary <= max_time:
                        ax1.axvline(x=slot_boundary, color='red', linestyle='--', alpha=0.5)

            ax1.set_title('Demand Over Time')
            ax1.set_xlabel('Simulation Time (s)')
            ax1.set_ylabel('Vehicles Departed per Step')
            ax1.grid(True, alpha=0.3)

            # Plot 2: Demand by time slot (aggregated)
            ax2 = axes[0, 1]
            slot_indices = range(len(departures_per_slot))
            bars = ax2.bar(slot_indices, departures_per_slot, alpha=0.7, color='skyblue', edgecolor='navy')
            ax2.set_title('Total Demand per Time Slot')
            ax2.set_xlabel('Time Slot')
            ax2.set_ylabel('Total Vehicles Departed')
            ax2.set_xticks(slot_indices)
            ax2.set_xticklabels([f'Slot {i+1}' for i in slot_indices])

            # Add value labels on bars
            for bar, value in zip(bars, departures_per_slot):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                        f'{int(value)}', ha='center', va='bottom')

            # Plot 3: Toll policy
            ax3 = axes[1, 0]
            toll_bars = ax3.bar(slot_indices, toll_profile, alpha=0.7, color='orange', edgecolor='red')
            ax3.set_title('Toll Policy by Time Slot')
            ax3.set_xlabel('Time Slot')
            ax3.set_ylabel('Toll Value')
            ax3.set_xticks(slot_indices)
            ax3.set_xticklabels([f'Slot {i+1}' for i in slot_indices])

            # Add value labels on toll bars
            for bar, value in zip(toll_bars, toll_profile):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{value:.2f}', ha='center', va='bottom')

            # Plot 4: Demand vs Toll correlation
            ax4 = axes[1, 1]
            ax4.scatter(toll_profile, departures_per_slot, s=100, alpha=0.7, c='green')

            # Add slot labels to scatter points
            for i, (toll, demand) in enumerate(zip(toll_profile, departures_per_slot)):
                ax4.annotate(f'S{i+1}', (toll, demand), xytext=(5, 5),
                           textcoords='offset points', fontsize=9)

            ax4.set_title('Demand vs Toll Value')
            ax4.set_xlabel('Toll Value')
            ax4.set_ylabel('Total Departures')
            ax4.grid(True, alpha=0.3)

            # Add trend line if we have enough data points
            if len(toll_profile) > 2:
                try:
                    z = np.polyfit(toll_profile, departures_per_slot, 1)
                    p = np.poly1d(z)
                    x_trend = np.linspace(min(toll_profile), max(toll_profile), 100)
                    ax4.plot(x_trend, p(x_trend), "r--", alpha=0.8, linewidth=2)
                    ax4.text(0.05, 0.95, f'Trend: y = {z[0]:.2f}x + {z[1]:.2f}',
                           transform=ax4.transAxes, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
                except:
                    pass  # Skip trend line if calculation fails

            plt.tight_layout()

            # Convert plot to wandb Image
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
            buf.seek(0)

            # Create PIL Image from buffer
            pil_image = Image.open(buf)

            # Create wandb Image
            wandb_image = wandb.Image(pil_image, caption=f"Demand Analysis - Episode {self.episode_count}")

            plt.close(fig)  # Close figure to free memory
            buf.close()

            return wandb_image

        except Exception as e:
            print(f"Error creating demand plot: {e}")
            if 'fig' in locals():
                plt.close(fig)
            return None

    def evaluate_recording(self, env):
        self.actor_critic.eval()

        env_name = env.spec.id

        video_folder = os.path.join(wandb.run.dir, "videos")

        env = RecordVideo(env, video_folder, name_prefix=env_name)

        obs, _ = env.reset()

        done = False

        action_shape = env.action_space.shape

        while not done:
            obs_tensor = torch.tensor(
                obs, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            with torch.no_grad():
                action, _, _ = self.actor_critic.act(obs_tensor)

            if self.continous_action:
                action = action.cpu().numpy().reshape(action_shape)
            else:
                action = action.item()
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            obs = next_obs

        mp4_files = [file for file in os.listdir(video_folder) if file.endswith(".mp4")]

        for mp4_file in mp4_files:
            wandb.log(
                {"Episode_recording": wandb.Video(os.path.join(video_folder, mp4_file))}
            )

        env.close()

    def compute_loss(self, data):
        """compute the loss of state value, policy and entropy

        Args:
            data (List[Dict]): minibatch with experience

        Returns:
            actor_loss : policy loss
            critic_loss : value loss
            entropy_loss : mean entropy of action distribution
        """
        observations, actions, logp_old = data["obs"], data["act"], data["logp"]
        advs, rtgs = data["adv"], data["rtg"]

        # Calculate the pi_theta (a_t|s_t)
        entropy, logp, values = self.actor_critic.logprob_ent_from_state_acton(
            observations, actions
        )
        ratio = torch.exp(logp - logp_old)
        # Kl approx according to http://joschu.net/blog/kl-approx.html
        kl_apx = ((ratio - 1) - (logp - logp_old)).mean()

        clip_advs = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advs
        # Torch Adam implement tation mius the gradient, to plus the gradient, we need make the loss negative
        actor_loss = -(torch.min(ratio * advs, clip_advs)).mean()

        values = values.flatten()  # I used squeeze before, maybe a mistake

        critic_loss = F.mse_loss(values, rtgs)
        # critic_loss = ((values - rtgs) ** 2).mean()

        entropy_loss = entropy.mean()

        return actor_loss, critic_loss, entropy_loss, kl_apx

    def optimise(self):
        entropy_loss_list = []
        actor_loss_list = []
        critic_loss_list = []
        kl_approx_list = []

        # for _ in tnrange(self.K_epochs, desc=f"epochs", position=1, leave=False):
        for _ in range(self.K_epochs):
            # resample the minibatch every epochs
            data = self.memory.sample(self.minibatch_size, self.device)

            for minibatch in data:
                actor_loss, critic_loss, entropy_loss, kl_apx = self.compute_loss(
                    minibatch
                )

                entropy_loss_list.append(-entropy_loss.item())
                actor_loss_list.append(actor_loss.item())
                critic_loss_list.append(critic_loss.item())
                kl_approx_list.append(kl_apx.item())

                if self.cal_total_loss:
                    total_loss = (
                        actor_loss + self.c1 * critic_loss - self.c2 * entropy_loss
                    )

                ### If this update is too big, early stop and try next minibatch
                if self.early_stop and kl_apx > self.kl_threshold:
                    self._early_stop_count += 1
                    ### OpenAI spinning up uses break as they use fullbatch instead of minibatch
                    ### Stable-baseline3 uses break, which is questionable as they drop the rest
                    ### of minibatches.
                    continue

                self.actor_critic_opt.zero_grad()
                if self.cal_total_loss:
                    total_loss.backward()
                    # Used by stable-baseline3, maybe more important for RNN
                    torch.nn.utils.clip_grad_norm_(
                        self.actor_critic.parameters(), self.max_grad_norm
                    )
                    self.actor_critic_opt.step()

                else:
                    actor_loss.backward()
                    critic_loss.backward()
                    # Used by stable-baseline3, maybe more important for RNN
                    torch.nn.utils.clip_grad_norm_(
                        self.actor_critic.parameters(), self.max_grad_norm
                    )
                    self.actor_critic_opt.step()

        self.memory.reset()
        # Logging, use the same metric as stable-baselines3 to compare performance
        with torch.no_grad():
            if self.continous_action:
                if self.parameters_hardshare:
                    # For shared parameters, access log_std directly from actor_critic
                    mean_std = np.exp(self.actor_critic.log_std.mean().item())
                else:
                    # For separate parameters, access log_std from actor
                    mean_std = np.exp(self.actor_critic.actor.log_std.mean().item())

        log_data = {
            "actor_loss": np.mean(actor_loss_list),
            "critic_loss": np.mean(critic_loss_list),
            "entropy_loss": np.mean(entropy_loss_list),
            "KL_approx": np.mean(kl_approx_list),
        }
        if self.continous_action:
            log_data["mean_std"] = mean_std

        print(
            f"WANDB LOG: Logging optimization metrics at global_step: {self.global_step}"
        )  # DEBUG PRINT
        wandb.log(log_data, step=self.global_step)

        if self.early_stop:
            wandb.run.summary["early_stop_count"] = self._early_stop_count

    def train(self, env):
        self.actor_critic.train()

        self._last_obs, _ = env.reset()

        for i in tnrange(self.max_training_iter // self.memory_size):
            self.roll_out(env)

            self.optimise()

        # Log final training summary with demand analysis
        self._log_final_summary()

        # save the model to the wandb run folder
        # PATH = os.path.join(wandb.run.dir, "actor_critic.pt")
        # torch.save(self.actor_critic.state_dict(), PATH)

        wandb.run.summary["total_episode"] = self.episode_count

    def _log_final_summary(self):
        """
        Log comprehensive final summary of training results.
        """
        try:
            print(f"DEBUG: _log_final_summary called with demand_variance_history length: {len(self.demand_variance_history)}")
            if not self.demand_variance_history:
                print("No demand variance history to summarize")
                print(f"DEBUG: demand_variance_history = {self.demand_variance_history}")
                print(f"DEBUG: episode_count = {self.episode_count}")
                return

            # Calculate overall statistics
            final_variance = self.demand_variance_history[-1] if self.demand_variance_history else 0.0
            avg_variance = np.mean(self.demand_variance_history)
            min_variance = np.min(self.demand_variance_history)
            variance_improvement_overall = 0.0

            if self.baseline_demand_variance is not None and self.baseline_demand_variance > 0:
                variance_improvement_overall = ((self.baseline_demand_variance - final_variance) / self.baseline_demand_variance) * 100

            # Log final summary metrics
            final_summary = {
                "final_summary/total_episodes": len(self.demand_variance_history),
                "final_summary/final_demand_variance": final_variance,
                "final_summary/average_demand_variance": avg_variance,
                "final_summary/best_demand_variance": self.best_demand_variance,
                "final_summary/baseline_demand_variance": self.baseline_demand_variance or 0.0,
                "final_summary/overall_improvement_pct": variance_improvement_overall,
                "final_summary/best_episode": self.best_episode_data['episode'] if self.best_episode_data else 0,
            }

            # Calculate consistency metrics
            variance_std = np.std(self.demand_variance_history)
            variance_cv = variance_std / (avg_variance + 1e-8)

            final_summary.update({
                "final_summary/variance_consistency": variance_cv,  # Lower is more consistent
                "final_summary/variance_std": variance_std,
            })

            # Performance classification
            if variance_improvement_overall > 20:
                performance_class = "Excellent"
            elif variance_improvement_overall > 10:
                performance_class = "Good"
            elif variance_improvement_overall > 0:
                performance_class = "Slight Improvement"
            else:
                performance_class = "No Improvement"

            final_summary["final_summary/performance_class"] = performance_class

            # Log to wandb
            wandb.log(final_summary, step=self.global_step)

            # Also update wandb run summary for easy comparison in sweeps
            wandb.run.summary.update({
                "best_demand_variance": self.best_demand_variance,
                "final_demand_variance": final_variance,
                "baseline_demand_variance": self.baseline_demand_variance or 0.0,
                "overall_improvement_pct": variance_improvement_overall,
                "performance_class": performance_class,
                "training_consistency": variance_cv,
            })

            print(f"\n🎯 TRAINING SUMMARY:")
            print(f"Episodes completed: {len(self.demand_variance_history)}")
            print(f"Baseline demand variance: {self.baseline_demand_variance:.3f}" if self.baseline_demand_variance else "Baseline: Not established")
            print(f"Final demand variance: {final_variance:.3f}")
            print(f"Best demand variance: {self.best_demand_variance:.3f} (Episode {self.best_episode_data['episode'] if self.best_episode_data else 'N/A'})")
            print(f"Overall improvement: {variance_improvement_overall:.1f}%")
            print(f"Performance class: {performance_class}")

        except Exception as e:
            print(f"Error creating final summary: {e}")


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
    use_gui=False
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
            "sumo_num_time_slots": 6,   # 5-minute slots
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
        workspace_root, "ITSC2020_CAV_impact", "workspace", "M50_simulation.sumo.cfg"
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
    parser.add_argument("--morl-revenue", action="store_true", help="Run MORL with revenue focus")
    parser.add_argument("--morl-balanced", action="store_true", help="Run MORL with balanced objectives")
    parser.add_argument("--gui", action="store_true", help="Enable SUMO GUI")

    args = parser.parse_args()

    if args.debug:
        print("🚀 Running in DEBUG mode...")
        main(debug=True, experiment_name="MORL_Debug", use_gui=args.gui)
    elif args.morl_revenue:
        print("💰 Running MORL with revenue focus...")
        main(debug=True, experiment_name="MORL_Revenue_Focus", alpha=0.5, beta=0.1, gamma_penalty=0.01, use_gui=args.gui)
    elif args.morl_balanced:
        print("⚖️ Running MORL with balanced objectives...")
        main(debug=True, experiment_name="MORL_Balanced", alpha=1.0, beta=0.05, gamma_penalty=0.01, use_gui=args.gui)
    elif len(sys.argv) == 1 or (len(sys.argv) == 2 and args.gui):
        if args.gui:
            print("🔄 Running hyperparameter sweep with GUI (GUI will open for each trial if enabled in sweep config)...")
        else:
            print("🔄 Running hyperparameter sweep...")
        sweep_id = wandb.sweep(sweep=sweep_configuration, project="MORL-DynamicTolling")
        wandb.agent(sweep_id, function=lambda: main(debug=False, use_gui=args.gui), count=10)
    else:
        print("❓ Unknown argument combination. Use --debug, --morl-revenue, --morl-balanced, or run without args for sweep.")
        print("   You can also add --gui to any of these commands.")
