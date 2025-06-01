"""
PPO Agent implementation.
"""

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from tqdm.notebook import tnrange
from gymnasium.spaces import Box, Discrete
from gymnasium.wrappers.record_video import RecordVideo
import os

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
                    demand_log_data = self.sumo_logger.extract_and_log_demand_data(
                        env, self.episode_count, self.global_step
                    )
                    log_data = {"episode_reward": self._episode_reward}
                    log_data.update(demand_log_data)

                    # Add revenue and driver behavior metrics from environment info
                    # We need to get the final episode info before reset
                    episode_info_metrics = {
                        # Revenue metrics
                        "revenue/cumulative_revenue": info.get("cumulative_revenue", 0.0),
                        "revenue/total_revenue": info.get("total_revenue", 0.0),
                        "revenue/revenue_per_vehicle": info.get("revenue_per_vehicle", 0.0),

                        # Driver behavior metrics
                        "driver_behavior/total_vehicles_shifted": info.get("total_vehicles_shifted", 0),
                        "driver_behavior/total_vehicles_emitted": info.get("total_vehicles_emitted", 0),
                        "driver_behavior/shift_rate": info.get("shift_rate", 0.0),
                        "driver_behavior/total_toll_savings": info.get("total_toll_savings", 0.0),
                        "driver_behavior/avg_toll_savings_per_shift": info.get("avg_toll_savings_per_shift", 0.0),

                        # Policy effectiveness
                        "policy/toll_variance": info.get("toll_variance", 0.0),
                        "policy/toll_range": info.get("toll_range", 0.0),
                        "policy/max_toll": info.get("max_toll", 0.0),
                        "policy/min_toll": info.get("min_toll", 0.0),

                        # MORL parameters
                        "morl/alpha": info.get("morl_alpha", 0.0),
                        "morl/beta": info.get("morl_beta", 0.0),
                        "morl/gamma": info.get("morl_gamma", 0.0),

                        # Episode summary metrics
                        "episode/total_departures": info.get("total_departures", 0),
                        "episode/demand_variance": info.get("demand_variance", 0.0),
                        "episode/avg_toll": info.get("avg_toll", 0.0),
                    }

                    log_data.update(episode_info_metrics)
                    print(f"DEBUG: Successfully extracted {len(demand_log_data)} demand metrics and {len(episode_info_metrics)} episode info metrics")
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
        self.sumo_logger.log_final_summary(self.global_step)

        # save the model to the wandb run folder
        # PATH = os.path.join(wandb.run.dir, "actor_critic.pt")
        # torch.save(self.actor_critic.state_dict(), PATH)

        wandb.run.summary["total_episode"] = self.episode_count