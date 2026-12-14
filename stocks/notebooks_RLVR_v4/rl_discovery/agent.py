"""
rl_discovery/agent.py

Continuous Action Actor Network for Quant GRPO (Group Relative Policy Optimization).
Decoupled from parametric value networks (V(s)) in favor of non-parametric group tournaments.
Equipped with LayerNorm trunks, bounded logstd exploration noise, authoritative Tanh mean projection,
exact Tobit censored Gaussian likelihood with boundary tail clipping, and full static typing.
"""

import math
from typing import List, Optional, Sequence, Tuple, Union, cast
import torch
import torch.nn as nn
from torch.distributions.normal import Normal


def layer_init(
    layer: nn.Linear,
    std: float = math.sqrt(2),
    bias_const: float = 0.0,
) -> nn.Linear:
    """Orthogonal Initialization for variance stabilization."""
    torch.nn.init.orthogonal_(layer.weight, std)  # type: ignore[arg-type]
    if layer.bias is not None:
        torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class AbsoluteZeroAgent(nn.Module):
    """
    Continuous Action Actor Network for Quant GRPO.
    Uses Boundary-Accessible Rescaled Projection allowing exact corner solutions
    at -1.0 and +1.0 while maintaining smooth sub-boundary gradients.
    Decoupled: Zero critic parameters, zero value heads.
    """

    def __init__(
        self,
        obs_dim: int = 46,
        action_dim: int = 16,
        hidden_size: int = 256,
        initial_logstd: float = -0.50,  # std ~ 0.6065
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size

        def make_hidden_block(in_features: int, out_features: int) -> nn.Sequential:
            return nn.Sequential(
                layer_init(nn.Linear(in_features, out_features)),
                nn.LayerNorm(out_features),
                nn.Tanh(),
            )

        # ACTOR Network (Linear representation trunk)
        self.actor_mean = nn.Sequential(
            make_hidden_block(obs_dim, hidden_size),
            make_hidden_block(hidden_size, hidden_size),
            layer_init(nn.Linear(hidden_size, action_dim), std=0.01),
        )

        # EXPLORATION NOISE: Bounded continuous parameter initialized to std ~ 0.6065
        self.actor_logstd = nn.Parameter(
            torch.full((1, action_dim), float(initial_logstd), dtype=torch.float32)
        )

    def forward(self, x: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        """
        Boundary-Accessible Projection:
        Scales tanh by 1.05 and clamps to [-1.0, 1.0].
        Guarantees that any logit |x| >= 1.74 reaches the exact corner solution
        (-1.0 or +1.0) while retaining smooth gradients inside the boundary.
        """
        raw_mean = self.actor_mean(x)
        return torch.clamp(1.05 * torch.tanh(raw_mean), -1.0, 1.0)

    def get_deterministic_action(self, x: torch.Tensor) -> torch.Tensor:
        """Authoritative deterministic action for validation, OOS evaluation, and production."""
        return self.forward(x, deterministic=True)

    def get_distribution(self, x: torch.Tensor) -> Normal:
        """Constructs the action Normal distribution using authoritative projection."""
        action_mean = self.forward(x, deterministic=True)
        clamped_logstd = torch.clamp(self.actor_logstd, min=-2.0, max=-0.2)
        action_std = torch.exp(clamped_logstd.expand_as(action_mean))
        return Normal(action_mean, action_std)

    def _compute_censored_log_prob(
        self, probs: Normal, action: torch.Tensor
    ) -> torch.Tensor:
        """
        Exact Tobit Censored Gaussian Log-Likelihood on [-1.0, 1.0] with Tail Clipping.
        - Interior (-1.0, 1.0): Continuous Gaussian log-density.
        - Left boundary (<= -1.0): log-CDF tail mass ln(Phi((-1 - mu) / sigma)).
        - Right boundary (>= 1.0): log-CDF tail mass ln(Phi((mu - 1) / sigma)).

        Tail clipping with eps = 1e-4 (min log prob = ln(1e-4) ~ -9.2103) stabilizes
        GRPO probability ratios and resolves chronic clipping caused by extreme tail noise.
        Broadcasts seamlessly across any leading dimensions (B, G, action_dim).
        """
        mu = probs.loc
        sigma = probs.scale

        # 1. Continuous interior density
        cont_log_prob = probs.log_prob(action)

        # 2. Discrete boundary masses via log_ndtr with eps = 1e-4 tail clipping
        log_eps = math.log(1e-4)
        left_tail = torch.clamp(
            torch.special.log_ndtr((-1.0 - mu) / sigma), min=log_eps, max=0.0
        )
        right_tail = torch.clamp(
            torch.special.log_ndtr((mu - 1.0) / sigma), min=log_eps, max=0.0
        )

        # 3. Assemble piecewise censored likelihood
        censored_log_prob = torch.where(
            action <= -1.0 + 1e-6,
            left_tail,
            torch.where(
                action >= 1.0 - 1e-6,
                right_tail,
                cont_log_prob,
            ),
        )
        return censored_log_prob.sum(dim=-1)

    def get_action_and_log_prob(
        self, x: torch.Tensor, action: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes action, exact censored log-probability, and entropy.
        Clamps logstd dynamically to [-2.0, -0.2] (std in [0.135, 0.819]).
        """
        probs = self.get_distribution(x)

        if action is None:
            raw_sample = probs.sample()
            action = torch.clamp(raw_sample, -1.0, 1.0)

        log_prob = self._compute_censored_log_prob(probs, action)

        return (
            action,
            log_prob,
            probs.entropy().sum(dim=-1),
        )

    def sample_group_actions(
        self, x: torch.Tensor, group_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Vectorized sampling of G candidate actions for decision state x.

        Parameters:
            x: State tensor of shape (obs_dim,) or (B, obs_dim).
            group_size: Tournament candidate count G.

        Returns:
            actions: Candidate action vectors of shape (group_size, action_dim)
                     or (B, group_size, action_dim).
            log_probs: Exact censored log probabilities of shape (group_size,)
                       or (B, group_size).
        """
        is_1d = x.ndim == 1
        if is_1d:
            x = x.unsqueeze(0)

        probs = self.get_distribution(x)
        # Sample shape: (G, B, action_dim) -> permute to (B, G, action_dim)
        raw_samples = probs.sample((group_size,))
        actions = torch.clamp(raw_samples.permute(1, 0, 2), -1.0, 1.0)

        b_size = x.shape[0]
        # Clean PyTorch implicit broadcasting:
        group_probs = Normal(probs.loc.unsqueeze(1), probs.scale.unsqueeze(1))

        log_probs = self._compute_censored_log_prob(group_probs, actions)

        if is_1d:
            return actions.squeeze(0), log_probs.squeeze(0)
        return actions, log_probs

    def evaluate_actions(
        self, x: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluates censored log-probabilities and policy entropy for given actions.

        Parameters:
            x: State tensor of shape (B, obs_dim).
            actions: Action tensor of shape (B, G, action_dim) or (B, action_dim).

        Returns:
            log_probs: Log probabilities of shape (B, G) or (B,).
            entropy: Policy entropy of shape (B,).
        """
        probs = self.get_distribution(x)
        if actions.ndim == 3:
            b, g, d = actions.shape
            expanded_loc = probs.loc.unsqueeze(1).expand(b, g, d)
            expanded_scale = probs.scale.unsqueeze(1).expand(b, g, d)
            group_probs = Normal(expanded_loc, expanded_scale)
            log_probs = self._compute_censored_log_prob(group_probs, actions)
        else:
            log_probs = self._compute_censored_log_prob(probs, actions)

        entropy = probs.entropy().sum(dim=-1)
        return log_probs, entropy

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        """Critic Elimination Diagnostic Guard."""
        raise AttributeError(
            "Quant GRPO Decoupling Contract: AbsoluteZeroAgent has no neural critic head V(s). "
            "Group advantages are computed non-parametrically via VectorizedGroupSleeveOracle."
        )


# Direct Alias for Explicit Architecture Lineage
AbsoluteZeroGRPOAgent = AbsoluteZeroAgent


class CommitteeAgent(nn.Module):
    """
    Ex-Ante Multi-Seed Committee Ensemble.
    Averages deterministic continuous actions across pre-registered seed models:
        A_bar_t = (1 / M) * sum_{m=1}^M A_{m, t}
    Provides full interface compatibility with AgentEvaluator without critic dependencies.
    """

    def __init__(self, agents: List[AbsoluteZeroAgent]):
        super().__init__()
        if not agents:
            raise ValueError("CommitteeAgent requires at least one constituent agent.")
        self.agents = nn.ModuleList(agents)

    @property
    def constituent_agents(self) -> Sequence[AbsoluteZeroAgent]:
        """Type-safe accessor casting ModuleList elements to AbsoluteZeroAgent."""
        return cast(Sequence[AbsoluteZeroAgent], self.agents)

    def forward(self, x: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        actions = [
            agent.forward(x, deterministic=deterministic)
            for agent in self.constituent_agents
        ]
        return torch.stack(actions, dim=0).mean(dim=0)

    def get_deterministic_action(self, x: torch.Tensor) -> torch.Tensor:
        actions = [
            agent.get_deterministic_action(x) for agent in self.constituent_agents
        ]
        return torch.stack(actions, dim=0).mean(dim=0)

    def eval(self) -> "CommitteeAgent":
        for agent in self.constituent_agents:
            agent.eval()
        return super().eval()

    def train(self, mode: bool = True) -> "CommitteeAgent":
        for agent in self.constituent_agents:
            agent.train(mode)
        return super().train(mode)
