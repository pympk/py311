import numpy as np
import pytest
import torch

from rl_discovery.agent import AbsoluteZeroAgent
from rl_discovery.trainer import GRPORolloutBuffer, GRPOTrainer


def test_grpo_buffer_storage_and_batching():
    """
    [GUARD] Verifies GRPORolloutBuffer grouped tensor allocation, step tracking,
    and batch flattening without temporal GAE discounting.
    """
    num_steps = 4
    num_envs = 2
    group_size = 8
    obs_dim = 35
    action_dim = 14

    buffer = GRPORolloutBuffer(
        num_steps=num_steps,
        group_size=group_size,
        obs_dim=obs_dim,
        action_dim=action_dim,
        num_envs=num_envs,
    )

    for _ in range(num_steps):
        buffer.add(
            obs=np.zeros((num_envs, obs_dim)),
            actions=torch.zeros((num_envs, group_size, action_dim)),
            logprobs=torch.zeros((num_envs, group_size)),
            advantages=torch.ones((num_envs, group_size)),
            rewards=torch.ones((num_envs, group_size)),
        )

    assert buffer.step == num_steps
    assert buffer.is_full

    b_obs, b_actions, b_logprobs, b_advantages, b_rewards = buffer.get_batch()
    expected_batch = num_steps * num_envs

    assert b_obs.shape == (expected_batch, obs_dim)
    assert b_actions.shape == (expected_batch, group_size, action_dim)
    assert b_logprobs.shape == (expected_batch, group_size)
    assert b_advantages.shape == (expected_batch, group_size)
    assert b_rewards.shape == (expected_batch, group_size)

    # Overflow tripwire
    with pytest.raises(IndexError, match="GRPORolloutBuffer overflow"):
        buffer.add(
            obs=np.zeros((num_envs, obs_dim)),
            actions=torch.zeros((num_envs, group_size, action_dim)),
            logprobs=torch.zeros((num_envs, group_size)),
            advantages=torch.ones((num_envs, group_size)),
        )


def test_grpo_trainer_actor_update():
    """
    [GUARD] Verifies GRPOTrainer optimizes actor trunk parameters and produces
    critic-free diagnostic telemetry under the Quant-GRPO contract.
    """
    obs_dim = 35
    action_dim = 14
    group_size = 8
    num_envs = 1
    num_steps = 16

    agent = AbsoluteZeroAgent(obs_dim=obs_dim, action_dim=action_dim, hidden_size=64)
    trainer = GRPOTrainer(agent=agent, lr=1e-3)

    # Critic Decoupling Tripwires
    assert not hasattr(
        agent, "critic"
    ), "AbsoluteZeroAgent must have zero critic parameters."
    with pytest.raises(AttributeError, match="Quant GRPO Decoupling Contract"):
        agent.get_value(torch.randn(1, obs_dim))

    old_actor_weight = next(agent.actor_mean.parameters()).clone().detach()

    buffer = GRPORolloutBuffer(
        num_steps=num_steps,
        group_size=group_size,
        obs_dim=obs_dim,
        action_dim=action_dim,
        num_envs=num_envs,
    )

    for _ in range(num_steps):
        obs_np = np.random.randn(num_envs, obs_dim).astype(np.float32)
        obs_t = torch.from_numpy(obs_np)
        with torch.no_grad():
            actions, logprobs = agent.sample_group_actions(obs_t, group_size=group_size)

        # Zero-sum synthetic group advantage
        raw_rewards = np.random.randn(num_envs, group_size).astype(np.float32)
        mean_r = raw_rewards.mean(axis=-1, keepdims=True)
        std_r = raw_rewards.std(axis=-1, keepdims=True) + 1e-8
        advantages = (raw_rewards - mean_r) / std_r

        buffer.add(
            obs=obs_np,
            actions=actions,
            logprobs=logprobs,
            advantages=advantages,
            rewards=raw_rewards,
        )

    diagnostics = trainer.update(buffer, update_epochs=2, mini_batch_size=8)

    # 1. Verify actor weights updated
    assert not torch.equal(
        old_actor_weight, next(agent.actor_mean.parameters())
    ), "Actor trunk weights did not update."

    # 2. Verify pure GRPO diagnostics (no critic telemetry)
    expected_keys = {
        "policy_loss",
        "entropy",
        "total_loss",
        "approx_kl",
        "clip_fraction",
        "ref_kl",
        "early_stopped",
        "group_advantage_mean",
        "group_advantage_std",
    }
    assert expected_keys.issubset(
        set(diagnostics.keys())
    ), f"Missing GRPO diagnostic telemetry keys: {expected_keys - set(diagnostics.keys())}"

    # Critical PPO Eradication Assertions
    assert (
        "value_loss" not in diagnostics
    ), "PPO artifact 'value_loss' leaked into GRPO trainer."
    assert (
        "explained_variance" not in diagnostics
    ), "PPO artifact 'explained_variance' leaked."
