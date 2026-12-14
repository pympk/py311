"""
rl_discovery/trainer.py

Group Relative Policy Optimization (Quant GRPO) Trainer & Rollout Buffer.
Implements the critic-free group-relative policy gradient objective:
  L_GRPO(theta) = - 1/(B*G) sum_i sum_g min(rho * A, clip(rho, 1-eps, 1+eps) * A)
                  + beta * D_KL(pi_theta || pi_ref) - c2 * H(pi_theta)
Equipped with:
- Grouped experience buffer (GRPORolloutBuffer)
- Vectorized Censored Tobit Gaussian likelihood ratio evaluation
- Non-parametric group tournament advantage processing
- Analytical Gaussian Reference/Anchor KL penalty
- Target KL Early Stopping
- Annealing schedules for learning rates and entropy exploration
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.distributions.kl as dist_kl
import torch.nn as nn
import torch.optim as optim

from .agent import AbsoluteZeroAgent, AbsoluteZeroGRPOAgent


class GRPORolloutBuffer:
    """
    Stores grouped tournament experiences across decision sessions for Quant GRPO.
    Holds observations s_T, G candidate actions A_{T, 1..G}, baseline log-probabilities,
    and group advantages A_{T, 1..G} (where sum(A_{T, :}) == 0).
    """

    def __init__(
        self,
        num_steps: int,
        group_size: int = 8,
        obs_dim: int = 46,
        action_dim: int = 16,
        num_envs: int = 1,
        device: torch.device = torch.device("cpu"),
    ):
        self.num_steps = num_steps
        self.group_size = group_size
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_envs = num_envs
        self.device = device

        self.obs = torch.zeros(
            (num_steps, num_envs, obs_dim), dtype=torch.float32, device=device
        )
        self.actions = torch.zeros(
            (num_steps, num_envs, group_size, action_dim),
            dtype=torch.float32,
            device=device,
        )
        self.logprobs = torch.zeros(
            (num_steps, num_envs, group_size), dtype=torch.float32, device=device
        )
        self.advantages = torch.zeros(
            (num_steps, num_envs, group_size), dtype=torch.float32, device=device
        )
        self.rewards = torch.zeros(
            (num_steps, num_envs, group_size), dtype=torch.float32, device=device
        )

        self.step = 0

    def reset(self) -> None:
        """Resets the buffer insertion pointer to 0 without reallocating memory."""
        self.step = 0

    def __len__(self) -> int:
        return self.step

    @property
    def is_full(self) -> bool:
        return self.step >= self.num_steps

    def add(
        self,
        obs: Union[np.ndarray, torch.Tensor],
        actions: Union[np.ndarray, torch.Tensor],
        logprobs: Union[np.ndarray, torch.Tensor],
        advantages: Union[np.ndarray, torch.Tensor],
        rewards: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> None:
        """
        Appends a grouped decision step to the rollout buffer.

        Shapes when num_envs == 1:
            obs: (obs_dim,) or (1, obs_dim)
            actions: (group_size, action_dim) or (1, group_size, action_dim)
            logprobs: (group_size,) or (1, group_size)
            advantages: (group_size,) or (1, group_size)
            rewards: (group_size,) or (1, group_size) [optional]
        """
        if self.step >= self.num_steps:
            raise IndexError(
                f"GRPORolloutBuffer overflow: capacity of {self.num_steps} steps reached. "
                "Execute update() and reset() before adding more experiences."
            )

        def to_tensor(val: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
            if isinstance(val, torch.Tensor):
                return val.to(device=self.device, dtype=torch.float32)
            return torch.tensor(val, dtype=torch.float32, device=self.device)

        t_obs = to_tensor(obs)
        t_actions = to_tensor(actions)
        t_logprobs = to_tensor(logprobs)
        t_advantages = to_tensor(advantages)
        t_rewards = (
            to_tensor(rewards)
            if rewards is not None
            else torch.zeros_like(t_advantages)
        )

        # Standardize single-env dimensions
        if self.num_envs == 1:
            if t_obs.ndim == 1:
                t_obs = t_obs.unsqueeze(0)
            if t_actions.ndim == 2:
                t_actions = t_actions.unsqueeze(0)
            if t_logprobs.ndim == 1:
                t_logprobs = t_logprobs.unsqueeze(0)
            if t_advantages.ndim == 1:
                t_advantages = t_advantages.unsqueeze(0)
            if t_rewards.ndim == 1:
                t_rewards = t_rewards.unsqueeze(0)

        if t_obs.shape != (self.num_envs, self.obs_dim):
            raise ValueError(
                f"Expected obs shape ({self.num_envs}, {self.obs_dim}), got {tuple(t_obs.shape)}"
            )
        if t_actions.shape != (self.num_envs, self.group_size, self.action_dim):
            raise ValueError(
                f"Expected actions shape ({self.num_envs}, {self.group_size}, {self.action_dim}), got {tuple(t_actions.shape)}"
            )
        if t_logprobs.shape != (self.num_envs, self.group_size):
            raise ValueError(
                f"Expected logprobs shape ({self.num_envs}, {self.group_size}), got {tuple(t_logprobs.shape)}"
            )
        if t_advantages.shape != (self.num_envs, self.group_size):
            raise ValueError(
                f"Expected advantages shape ({self.num_envs}, {self.group_size}), got {tuple(t_advantages.shape)}"
            )

        self.obs[self.step] = t_obs
        self.actions[self.step] = t_actions
        self.logprobs[self.step] = t_logprobs
        self.advantages[self.step] = t_advantages
        self.rewards[self.step] = t_rewards

        self.step += 1

    def get_batch(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns flattened tensors for valid filled steps.
        Shapes:
            b_obs: (B, obs_dim)
            b_actions: (B, group_size, action_dim)
            b_logprobs: (B, group_size)
            b_advantages: (B, group_size)
            b_rewards: (B, group_size)
        where B = self.step * self.num_envs.
        """
        valid = self.step
        b_obs = self.obs[:valid].reshape((-1, self.obs_dim))
        b_actions = self.actions[:valid].reshape((-1, self.group_size, self.action_dim))
        b_logprobs = self.logprobs[:valid].reshape((-1, self.group_size))
        b_advantages = self.advantages[:valid].reshape((-1, self.group_size))
        b_rewards = self.rewards[:valid].reshape((-1, self.group_size))
        return b_obs, b_actions, b_logprobs, b_advantages, b_rewards


class GRPOTrainer:
    """
    Group Relative Policy Optimization (Quant GRPO) Trainer.
    Optimizes actor policy without a neural critic head using group advantages.
    Supports reference/anchor policy KL penalty and Target KL early stopping.
    """

    def __init__(
        self,
        agent: AbsoluteZeroAgent,
        lr: float = 1.5e-4,
        clip_coef: float = 0.2,
        ent_coef: float = 0.003,
        max_grad_norm: float = 0.5,
        target_kl: Optional[float] = 0.025,
        ref_agent: Optional[AbsoluteZeroAgent] = None,
        kl_ref_coef: float = 0.0,
        standardize_advantages: bool = False,
        seed: Optional[int] = None,
    ):
        self.agent = agent
        self.lr = float(lr)
        self.clip_coef = float(clip_coef)
        self.ent_coef = float(ent_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.target_kl = target_kl
        self.ref_agent = ref_agent
        self.kl_ref_coef = float(kl_ref_coef)
        self.standardize_advantages = bool(standardize_advantages)
        self.rng = np.random.default_rng(seed)

        if self.ref_agent is not None:
            self.ref_agent.eval()
            for param in self.ref_agent.parameters():
                param.requires_grad = False
            try:
                agent_device = next(self.agent.parameters()).device
                self.ref_agent.to(agent_device)
            except (StopIteration, RuntimeError):
                pass

        # Pure Actor Optimizer (No critic parameter groups)
        self.optimizer = optim.Adam(
            [
                {
                    "params": self.agent.actor_mean.parameters(),
                    "lr": self.lr,
                    "initial_lr": self.lr,
                },
                {
                    "params": [self.agent.actor_logstd],
                    "lr": self.lr,
                    "initial_lr": self.lr,
                },
            ],
            eps=1e-5,
        )

    def update(
        self,
        buffer: GRPORolloutBuffer,
        update_epochs: int = 4,
        mini_batch_size: int = 32,
        stratified_sampling: bool = False,
    ) -> Dict[str, float]:
        """
        Executes GRPO clipped surrogate objective updates across mini-batches.
        When stratified_sampling=True, partitions mini-batches equally (50% historical,
        50% fine-tuning expansion) to eliminate batch-level regime variance.
        """
        b_obs, b_actions, b_logprobs, b_advantages, b_rewards = buffer.get_batch()
        batch_size = b_obs.shape[0]

        if batch_size == 0:
            return {
                "policy_loss": 0.0,
                "entropy": 0.0,
                "total_loss": 0.0,
                "approx_kl": 0.0,
                "clip_fraction": 0.0,
                "ref_kl": 0.0,
                "early_stopped": 0.0,
                "group_advantage_mean": 0.0,
                "group_advantage_std": 0.0,
                "tournament_return_std": 0.0,
            }

        if self.standardize_advantages:
            adv_std = b_advantages.std()
            if adv_std > 1e-8:
                b_advantages = (b_advantages - b_advantages.mean()) / adv_std

        num_envs = buffer.num_envs
        indices = np.arange(batch_size)

        if stratified_sampling:
            if num_envs < 2 or num_envs % 2 != 0:
                raise ValueError(
                    f"Stratified sampling requires an even num_envs >= 2, got {num_envs}."
                )
            if mini_batch_size < 2 or mini_batch_size % 2 != 0:
                raise ValueError(
                    f"Stratified sampling requires an even mini_batch_size >= 2, got {mini_batch_size}."
                )

            half_envs = num_envs // 2
            env_ids = indices % num_envs
            hist_indices = indices[env_ids < half_envs]
            new_indices = indices[env_ids >= half_envs]

            if len(hist_indices) != len(new_indices):
                raise ValueError(
                    f"Stratified buffer imbalance: {len(hist_indices)} historical vs "
                    f"{len(new_indices)} new regime samples."
                )
            half_mb = mini_batch_size // 2

        mb_size = min(mini_batch_size, batch_size)

        pg_losses: List[float] = []
        entropy_losses: List[float] = []
        total_losses: List[float] = []
        clip_fractions: List[float] = []
        approx_kls: List[float] = []
        ref_kls: List[float] = []

        early_stopped = False

        for epoch in range(update_epochs):
            if stratified_sampling:
                p_hist = self.rng.permutation(hist_indices)
                p_new = self.rng.permutation(new_indices)
                batches: List[np.ndarray] = []
                for start in range(0, len(p_hist), half_mb):
                    end = min(start + half_mb, len(p_hist))
                    batches.append(
                        np.concatenate([p_hist[start:end], p_new[start:end]])
                    )
            else:
                shuffled_inds = self.rng.permutation(indices)
                batches = [
                    shuffled_inds[start : min(start + mb_size, batch_size)]
                    for start in range(0, batch_size, mb_size)
                ]

            epoch_kls: List[float] = []

            for mb_idx in batches:
                mb_obs = b_obs[mb_idx]
                mb_actions = b_actions[mb_idx]
                mb_old_logprobs = b_logprobs[mb_idx]
                mb_adv = b_advantages[mb_idx]

                action_dim = max(1, mb_actions.shape[-1])
                new_logprob, entropy = self.agent.evaluate_actions(mb_obs, mb_actions)

                log_ratio = new_logprob - mb_old_logprobs
                ratio = torch.clamp(log_ratio, -20.0, 20.0).exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item() / action_dim
                    approx_kls.append(approx_kl)
                    epoch_kls.append(approx_kl)

                    clip_frac = (
                        ((ratio - 1.0).abs() > self.clip_coef).float().mean().item()
                    )
                    clip_fractions.append(clip_frac)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(
                    ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                entropy_loss = entropy.mean()

                if self.ref_agent is not None and self.kl_ref_coef > 0.0:
                    with torch.no_grad():
                        ref_dist = self.ref_agent.get_distribution(mb_obs)
                    curr_dist = self.agent.get_distribution(mb_obs)
                    kl_div = dist_kl.kl_divergence(curr_dist, ref_dist).mean()
                    ref_kl_val = kl_div.item()
                    ref_kl_loss = self.kl_ref_coef * kl_div
                else:
                    ref_kl_val = 0.0
                    ref_kl_loss = 0.0

                loss = pg_loss - (self.ent_coef * entropy_loss) + ref_kl_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.agent.parameters(), self.max_grad_norm)
                self.optimizer.step()

                pg_losses.append(pg_loss.item())
                entropy_losses.append(entropy_loss.item())
                total_losses.append(loss.item())
                ref_kls.append(ref_kl_val)

            if (
                self.target_kl is not None
                and len(epoch_kls) > 0
                and np.mean(epoch_kls) > self.target_kl
            ):
                early_stopped = True
                break

        raw_tournament_spread = (
            float(b_rewards.std(dim=-1).mean().item())
            if b_rewards.numel() > 0 and b_rewards.shape[-1] > 1
            else 0.0
        )

        return {
            "policy_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "entropy": float(np.mean(entropy_losses)) if entropy_losses else 0.0,
            "total_loss": float(np.mean(total_losses)) if total_losses else 0.0,
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
            "clip_fraction": float(np.mean(clip_fractions)) if clip_fractions else 0.0,
            "ref_kl": float(np.mean(ref_kls)) if ref_kls else 0.0,
            "early_stopped": float(early_stopped),
            "group_advantage_mean": float(b_advantages.mean().item()),
            "group_advantage_std": float(b_advantages.std().item()),
            "tournament_return_std": raw_tournament_spread,
        }

    def update_schedules(
        self,
        current_epoch: int,
        total_epochs: int,
        ent_start: float = 0.003,
        ent_end: float = 0.0005,
    ) -> None:
        """Anneals learning rate and entropy coefficient proportionally."""
        if total_epochs <= 1:
            fraction = 0.0
        else:
            fraction = 1.0 - (float(current_epoch) - 1.0) / float(total_epochs)
        fraction = max(0.0, min(1.0, fraction))

        for param_group in self.optimizer.param_groups:
            initial_lr = param_group.get("initial_lr", self.lr)
            param_group["lr"] = initial_lr * fraction

        self.ent_coef = float(ent_end + (ent_start - ent_end) * fraction)
