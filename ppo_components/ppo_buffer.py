"""
PPO Buffer for storing rollout experience.
"""

import numpy as np
import torch
from .ppo_utils import combined_shape, discount_cumsum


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
        if self.idx >= self.capacity:
            print(
                f"Warning: Buffer full (idx={self.idx}, capacity={self.capacity}). Skipping experience."
            )
            return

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

    def get_all(self):
        """
        Returns all data from the buffer as a dictionary of numpy arrays.
        Handles partially full buffers.
        """
        path_slice = slice(0, self.idx)

        # Normalize advantage buffer before returning
        adv_mean = np.mean(self.adv_buf[path_slice])
        adv_std = np.std(self.adv_buf[path_slice]) + 1e-8
        self.adv_buf[path_slice] = (self.adv_buf[path_slice] - adv_mean) / adv_std

        return dict(
            obs=self.obs_buf[path_slice],
            act=self.act_buf[path_slice],
            rtg=self.rtg_buf[path_slice],
            adv=self.adv_buf[path_slice],
            logp=self.logp_buf[path_slice],
            val=self.val_buf[path_slice],
        )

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

    def clear_memory(self):
        self.idx, self.path_idx = 0, 0

    def is_full(self):
        return self.idx >= self.capacity
