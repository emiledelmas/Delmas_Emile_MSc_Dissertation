"""
Neural network components for PPO implementation.
"""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal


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
        action_space, # NEW
        hidden_dim,
        continous_action,
        continous_observation,
        parameters_hardshare,
        log_std_init=0.0,
        layer_num=3,
    ):
        super(Actor_Critic_net, self).__init__()

        self.action_space = action_space # NEW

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
            # --- NEW: Initialize actor head with small weights for stability ---
            self.actor_head = layer_init(nn.Linear(hidden_dim, act_dim), std=0.01)
            # Initialize critic head with larger weights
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
            return value
        else:
            # For separate parameters, use critic directly
            return self.critic(x)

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

        # --- NEW: Scale and clip the action to the environment's action space ---
        if self.continous_action:
            action_logprob = dist.log_prob(action).sum(axis=-1)
            action = torch.tanh(action) # Squash to [-1, 1]
            # Scale to the action space
            action = action * torch.tensor(self.action_space.high, device=action.device)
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