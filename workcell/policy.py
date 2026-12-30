"""The controllers: CoGrow's PPO policy with one shared layer and a head for each skill, with room for as many heads as the tree may have leaves.

Layers, sizes, starts and the transfer of heads are those of cogrow_core/algorithms/ppo/sb3_policy.py. Only the number of heads differs, which is 3 there.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from cogrow_core.algorithms.ppo.sb3_policy import HeadActorCriticPolicy
from workcell.tree import MAX_LEAVES


class _Heads(nn.Module):
    """The same linear layer for each head. All heads start as exact copies."""

    def __init__(self, heads, input_dim, output_dim, gain):
        super().__init__()
        self.heads = heads
        self.weight = nn.Parameter(torch.empty(heads, output_dim, input_dim))
        self.bias = nn.Parameter(torch.zeros(heads, output_dim))
        nn.init.orthogonal_(self.weight[0], gain=gain)
        with torch.no_grad():
            self.weight[1:].copy_(self.weight[0])

    def forward(self, values, phase):
        used, where = phase.unique(return_inverse=True)  # Only the heads that act are computed
        outputs = F.linear(values, self.weight[used].flatten(0, 1), self.bias[used].flatten()).reshape(len(values), len(used), -1)
        return outputs[torch.arange(len(values), device=values.device), where]


class TreePolicy(HeadActorCriticPolicy):
    def _build(self, lr_schedule):
        state_dim, action_dim = self.observation_space["state"].shape[0], self.action_space.shape[0]
        self.actor_shared = nn.Sequential(nn.Linear(state_dim, 128), nn.Tanh())
        self.critic_shared = nn.Sequential(nn.Linear(state_dim, 128), nn.Tanh())
        for part in (self.actor_shared, self.critic_shared):
            part.apply(lambda module: self.init_weights(module, gain=math.sqrt(2)))
        stack = lambda out, gain: nn.ModuleList([_Heads(MAX_LEAVES, 128, 128, math.sqrt(2)), _Heads(MAX_LEAVES, 128, 128, math.sqrt(2)), _Heads(MAX_LEAVES, 128, out, gain)])
        self.actor_heads, self.critic_heads = stack(action_dim, .01), stack(1, 1.0)
        self.log_std = nn.Parameter(torch.full((MAX_LEAVES, action_dim), self.log_std_init))
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    @torch.no_grad()
    def remap_heads(self, source_indices):
        """Copies or reorders the heads and their Adam moments. The places after the last leaf get copies of the first source."""
        indices = torch.tensor([*source_indices, *[source_indices[0]] * (MAX_LEAVES - len(source_indices))], device=self.log_std.device)
        for parameter in (self.log_std, *self.actor_heads.parameters(), *self.critic_heads.parameters()):
            parameter.copy_(parameter.index_select(0, indices))
            state = self.optimizer.state.get(parameter, {})
            for name in ("exp_avg", "exp_avg_sq"):
                if name in state:
                    state[name].copy_(state[name].index_select(0, indices))

    @torch.no_grad()
    def act(self, features, phase, generator=None, deterministic=False):
        """Actions for tensors, for rounds outside of the learner."""
        mean = self._head_forward(self.actor_shared(features), self.actor_heads, phase)
        if not deterministic:
            mean = mean + self.log_std[phase].exp() * torch.randn(mean.shape, generator=generator, device=mean.device)
        return mean.clamp(-1, 1)
