"""
PPO Agent implementation.
"""

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from tqdm.notebook import tnrange
from gymnasium.spaces import Box, Discrete
from gymnasium.wrappers import RecordVideo
import os
import torch.nn as nn

from .ppo_buffer import PPOBuffer
from .ppo_networks import Actor_Critic_net
from .sumo_callbacks import SumoExperimentLogger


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
        use_wandb: bool = True,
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
            use_wandb (bool): whether to initialize wandb logging

        """
        self.gamma = gamma
        self.lamb = lamb
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.max_training_iter = max_training_iter
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr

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

        # MORL stability tracking
        self._reward_history = []
        self._reward_std_threshold = 5.0  # Flag if reward std exceeds this
        self._episode_reward_sum = 0.0
        self._training_stability_check = True

        # Initialize SUMO experiment logger
        self.sumo_logger = SumoExperimentLogger()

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
            action_space, # NEW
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

        self.use_wandb = use_wandb  # <--- FIX: ensure attribute exists

        if use_wandb:
            # Monitor weights and gradients - handle both shared and separate parameter cases
            if parameters_hardshare:
                # For shared parameters, watch the entire actor_critic network
                wandb.watch(self.actor_critic, log="all", log_freq=1000)
            else:
                # For separate parameters, watch actor and critic separately
                wandb.watch(self.actor_critic.actor, log="all", log_freq=1000, idx=1)
                wandb.watch(self.actor_critic.critic, log="all", log_freq=1000, idx=2)

    def get_metrics(self) -> dict:
        """
        Returns a dictionary of the last recorded PPO metrics.
        """
        if hasattr(self, "_last_losses"):
            return self._last_losses
        # Return empty values if no losses have been recorded yet
        return {
            "actor_loss": 0,
            "critic_loss": 0,
            "entropy_loss": 0,
            "total_loss": 0,
            "kl_div": 0,
        }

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

            self.memory.push(self._last_obs, clipped_action, reward, value, action_logprob)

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

                # MORL stability monitoring
                self._reward_history.append(self._episode_reward)
                if len(self._reward_history) > 10:
                    self._reward_history.pop(0)  # Keep last 10 episodes

                # Check for reward instability (could indicate MORL problems)
                if len(self._reward_history) >= 3:
                    reward_std = np.std(self._reward_history)
                    reward_mean = np.mean(self._reward_history)
                    if reward_std > self._reward_std_threshold:
                        print(
                            f"WARNING: High reward variance detected - std={reward_std:.2f}, mean={reward_mean:.2f}"
                        )
                        print(
                            f"Recent rewards: {[f'{r:.2f}' for r in self._reward_history[-5:]]}"
                        )

                # FIXED: Extract demand data BEFORE reset while data is still available
                print(
                    f"DEBUG: About to extract demand data for episode {self.episode_count}"
                )
                try:
                    demand_log_data = self.sumo_logger.extract_and_log_demand_data(
                        env, self.episode_count, self.global_step
                    )
                    log_data = {"episode_reward": self._episode_reward}
                    log_data.update(demand_log_data)

                    # Add revenue and driver behavior metrics from environment info
                    if info:
                        log_data.update(
                            {
                                "total_departures": info.get("total_departures", 0),
                                "demand_variance": info.get("demand_variance", 0),
                                "total_revenue": info.get("total_revenue", 0),
                                "num_vehicles_shifted": info.get(
                                    "num_vehicles_shifted", 0
                                ),
                            }
                        )

                    wandb.log(log_data)
                except Exception as e:
                    print(f"ERROR: Failed to log demand data - {e}")

                self._last_obs, _ = env.reset()  # Reset env
                print(
                    f"Episode {self.episode_count} finished, reward {self._episode_reward:.2f}"
                )
                self._episode_reward = 0
                self.episode_count += 1

    def evaluate_recording(self, env):
        """Evaluate and record one episode"""
        output_dir = "videos"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Create a new environment instance for recording
        video_env = RecordVideo(
            env,
            f"{output_dir}/ppo_episode_{self.episode_count}",
            episode_trigger=lambda x: True,  # Record the whole episode
            name_prefix=f"eval-ep{self.episode_count}",
        )

        obs, _ = video_env.reset()
        done = False
        total_reward = 0
        while not done:
            with torch.no_grad():
                action, _, _ = self.actor_critic.act(
                    torch.tensor(
                        obs, dtype=torch.float32, device=self.device
                    ).unsqueeze(0)
                )

            if self.continous_action:
                action = action.cpu().numpy()
            else:
                action = action.item()

            obs, reward, terminated, truncated, info = video_env.step(action)
            done = terminated or truncated
            total_reward += reward

        video_env.close()
        print(
            f"Evaluation episode {self.episode_count} finished, reward: {total_reward:.2f}. Video saved."
        )
        return total_reward

    def compute_loss(self, data):
        """calculate the loss of the actor and critic"""
        entropy, new_logprob, new_values = (
            self.actor_critic.logprob_ent_from_state_acton(data["obs"], data["actions"])
        )

        logprobs = data["logp"]
        returns = data["returns"]
        advantages = data["adv"]

        # Ratio of old and new policies
        log_ratio = new_logprob - logprobs
        ratio = log_ratio.exp()

        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

        actor_loss = -torch.min(surr1, surr2).mean()
        critic_loss = F.mse_loss(new_values.squeeze(), returns.squeeze())

        # Approximated KL divergence
        approx_kl = ((ratio - 1) - log_ratio).mean()
        self.kl_div = approx_kl.item()

        # Total loss calculation
        entropy_loss = entropy.mean()
        loss = actor_loss + self.c1 * critic_loss - self.c2 * entropy_loss

        self._last_losses = {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "entropy_loss": entropy_loss.item(),
            "total_loss": loss.item(),
            "kl_div": self.kl_div,
        }

        if self.cal_total_loss:
            return loss
        else:
            return actor_loss, critic_loss

    def optimise(self):
        """update the actor and critic network"""
        data = self.memory.get_all()

        # Convert numpy arrays to tensors
        obs = torch.tensor(data["obs"], dtype=torch.float32, device=self.device)
        act = torch.tensor(data["act"], dtype=torch.float32, device=self.device)
        rtg = torch.tensor(data["rtg"], dtype=torch.float32, device=self.device)
        adv = torch.tensor(data["adv"], dtype=torch.float32, device=self.device)
        logp = torch.tensor(data["logp"], dtype=torch.float32, device=self.device)

        # --- REMOVED DOUBLE NORMALIZATION ---
        # Advantages are already normalized in the buffer's get_all() method
        # Don't normalize again here to avoid double normalization

        num_samples = len(data["obs"])
        if num_samples == 0:
            print("Warning: PPO update called with no data.")
            return

        inds = np.arange(num_samples)

        for _ in range(self.K_epochs):
            np.random.shuffle(inds)
            for start in range(0, num_samples, self.minibatch_size):
                end = start + self.minibatch_size
                minibatch_inds = inds[start:end]

                minibatch = dict(
                    obs=obs[minibatch_inds],
                    actions=act[minibatch_inds],
                    returns=rtg[minibatch_inds],
                    adv=adv[minibatch_inds],
                    logp=logp[minibatch_inds],
                )

                loss = self.compute_loss(minibatch)

                self.actor_critic_opt.zero_grad()
                loss.backward()
                # --- FIX: Apply gradient clipping using the configured max_grad_norm ---
                torch.nn.utils.clip_grad_norm_(
                    self.actor_critic.parameters(), self.max_grad_norm
                )
                self.actor_critic_opt.step()

                if self.cal_total_loss and self.use_wandb:
                    wandb.log({
                        "policy_loss": self._last_losses["actor_loss"],
                        "value_loss": self._last_losses["critic_loss"],
                        "entropy": self._last_losses["entropy_loss"],
                        "total_loss": self._last_losses["total_loss"],
                        "kl_divergence": self._last_losses["kl_div"],
                        "training_step": self.global_step
                    })
                self.global_step += 1

                if self.early_stop:
                    if self.kl_div > self.kl_threshold:
                        self._early_stop_count += 1
                        break

    def train(self, env):
        """Train the agent"""
        self._last_obs, _ = env.reset()
        self._episode_reward = 0

        # Create a progress bar for training iterations
        pbar = tnrange(self.max_training_iter, desc="Training Progress")

        for i in pbar:
            # Rollout to collect experience
            self.roll_out(env)

            # Update the agent
            self.optimise()

            # Update the progress bar with useful info
            pbar.set_postfix(
                {
                    "Episode": self.episode_count,
                    "Last Reward": f"{self._reward_history[-1]:.2f}"
                    if self._reward_history
                    else "N/A",
                    "Early Stops": self._early_stop_count,
                }
            )

            # Evaluate and record a video periodically
            if self.episode_count % 20 == 0:
                self.evaluate_recording(env)

        env.close()
        print("🎉 Training finished 🎉")
