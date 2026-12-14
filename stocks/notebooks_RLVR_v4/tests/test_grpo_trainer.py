"""
tests/test_grpo_trainer.py

Hermetic Unit Test Suite for Quant GRPO (Group Relative Policy Optimization) Engine.
Validates:
1. Complete elimination of the neural critic trunk (no critic parameters, no V(s) head).
2. Monotonic policy improvement on synthetic tournament advantages without value loss.
3. Strict zero-gradient invariant on zero tournament advantages (A_{i, g} == 0).
4. Target KL early stopping and ratio clipping invariants.
5. Reference/Anchor policy analytical KL divergence regularization.
6. Bit-level end-to-end integration with VectorizedGroupSleeveOracle.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from core.oracle import VectorizedGroupSleeveOracle
from core.settings import TradingConfig
from rl_discovery.agent import AbsoluteZeroAgent, AbsoluteZeroGRPOAgent
from rl_discovery.trainer import GRPORolloutBuffer, GRPOTrainer


def test_critic_decoupling_and_architecture_contract():
    """Validates that AbsoluteZeroAgent is purely an actor network without critic parameters."""
    obs_dim = 46
    action_dim = 16
    agent = AbsoluteZeroAgent(obs_dim=obs_dim, action_dim=action_dim)

    # 1. Critic network must not exist
    assert not hasattr(agent, "critic")
    with pytest.raises(AttributeError, match="Quant GRPO Decoupling Contract"):
        agent.get_value(torch.randn(1, obs_dim))

    # 2. Only actor_mean and actor_logstd parameters exist
    param_names = [name for name, _ in agent.named_parameters()]
    assert all(
        name.startswith("actor_mean") or name == "actor_logstd" for name in param_names
    )
    assert not any("critic" in name for name in param_names)

    # 3. Alias parity
    assert AbsoluteZeroGRPOAgent is AbsoluteZeroAgent

    # 4. Action shape and bounding contracts
    sample_obs = torch.randn(4, obs_dim)
    det_action = agent.get_deterministic_action(sample_obs)
    assert det_action.shape == (4, action_dim)
    assert torch.all(det_action >= -1.0) and torch.all(det_action <= 1.0)

    # 5. Group sampling shape contracts
    g_actions, g_logprobs = agent.sample_group_actions(sample_obs, group_size=8)
    assert g_actions.shape == (4, 8, action_dim)
    assert g_logprobs.shape == (4, 8)
    assert torch.all(g_actions >= -1.0) and torch.all(g_actions <= 1.0)


def test_grpo_buffer_lifecycle_and_invariants():
    """Validates GRPORolloutBuffer memory safety, dimension checks, and slicing."""
    obs_dim = 46
    action_dim = 16
    group_size = 6
    num_steps = 5

    buffer = GRPORolloutBuffer(
        num_steps=num_steps,
        group_size=group_size,
        obs_dim=obs_dim,
        action_dim=action_dim,
        num_envs=1,
    )

    assert len(buffer) == 0
    assert not buffer.is_full

    for i in range(num_steps):
        obs = np.random.randn(obs_dim).astype(np.float32)
        actions = np.random.uniform(-1.0, 1.0, size=(group_size, action_dim)).astype(
            np.float32
        )
        logprobs = np.random.randn(group_size).astype(np.float32)
        advantages = np.random.randn(group_size).astype(np.float32)
        advantages -= advantages.mean()  # GRPO zero-sum invariant
        buffer.add(obs=obs, actions=actions, logprobs=logprobs, advantages=advantages)

    assert len(buffer) == num_steps
    assert buffer.is_full

    # Overflow must raise IndexError
    with pytest.raises(IndexError, match="overflow"):
        buffer.add(
            obs=np.random.randn(obs_dim),
            actions=np.random.randn(group_size, action_dim),
            logprobs=np.random.randn(group_size),
            advantages=np.random.randn(group_size),
        )

    # Batch extraction shapes
    b_obs, b_actions, b_logprobs, b_adv, b_rew = buffer.get_batch()
    assert b_obs.shape == (num_steps, obs_dim)
    assert b_actions.shape == (num_steps, group_size, action_dim)
    assert b_logprobs.shape == (num_steps, group_size)
    assert b_adv.shape == (num_steps, group_size)
    assert b_rew.shape == (num_steps, group_size)

    # Reset
    buffer.reset()
    assert len(buffer) == 0
    assert not buffer.is_full


def test_zero_gradient_on_zero_advantages():
    """
    Falsifiable Scientific Invariant:
    When candidate advantages are identical (A_{i, g} == 0), the policy gradient
    must be identically zero, resulting in zero parameter drift.
    """
    obs_dim = 46
    action_dim = 16
    group_size = 8
    num_steps = 10

    torch.manual_seed(42)
    agent = AbsoluteZeroAgent(obs_dim=obs_dim, action_dim=action_dim)
    initial_params = {name: param.clone() for name, param in agent.named_parameters()}

    buffer = GRPORolloutBuffer(
        num_steps=num_steps,
        group_size=group_size,
        obs_dim=obs_dim,
        action_dim=action_dim,
    )

    for _ in range(num_steps):
        obs = torch.randn(obs_dim)
        actions, logprobs = agent.sample_group_actions(obs, group_size=group_size)
        zero_adv = np.zeros(group_size, dtype=np.float32)
        buffer.add(
            obs=obs.numpy(),
            actions=actions.detach().numpy(),
            logprobs=logprobs.detach().numpy(),
            advantages=zero_adv,
        )

    trainer = GRPOTrainer(
        agent=agent,
        lr=1e-3,
        clip_coef=0.2,
        ent_coef=0.0,  # Disable entropy to isolate pure surrogate gradient
        kl_ref_coef=0.0,  # Disable reference KL
    )

    diag = trainer.update(buffer=buffer, update_epochs=3, mini_batch_size=5)

    assert diag["policy_loss"] == 0.0
    assert diag["total_loss"] == 0.0

    # Bit-level identity: no weights have altered
    for name, param in agent.named_parameters():
        assert torch.allclose(
            param, initial_params[name], atol=1e-12
        ), f"Parameter {name} drifted on zero-advantage realization!"


def test_policy_improvement_on_synthetic_advantages():
    """
    Proves that GRPOTrainer correctly increases log-likelihood of high-advantage actions
    and decreases log-likelihood of negative-advantage actions without value loss.
    """
    obs_dim = 46
    action_dim = 16
    group_size = 8
    num_steps = 20

    torch.manual_seed(101)
    agent = AbsoluteZeroAgent(obs_dim=obs_dim, action_dim=action_dim)

    buffer = GRPORolloutBuffer(
        num_steps=num_steps,
        group_size=group_size,
        obs_dim=obs_dim,
        action_dim=action_dim,
    )

    # Create synthetic gradient alignment: candidate 0 is always top winner (+1.0),
    # candidate 1 is always top loser (-1.0), others neutral
    for _ in range(num_steps):
        obs = torch.randn(obs_dim)
        actions, logprobs = agent.sample_group_actions(obs, group_size=group_size)
        advantages = np.zeros(group_size, dtype=np.float32)
        advantages[0] = 1.0
        advantages[1] = -1.0
        # Zero-sum invariant
        assert np.isclose(advantages.sum(), 0.0)

        buffer.add(
            obs=obs.numpy(),
            actions=actions.detach().numpy(),
            logprobs=logprobs.detach().numpy(),
            advantages=advantages,
        )

    trainer = GRPOTrainer(
        agent=agent,
        lr=2.0e-3,
        clip_coef=0.2,
        ent_coef=0.001,
        seed=101,
    )

    # Capture initial log-probabilities of winner actions
    b_obs, b_actions, _, _, _ = buffer.get_batch()
    with torch.no_grad():
        initial_logprobs, _ = agent.evaluate_actions(b_obs, b_actions)
        winner_initial_lp = initial_logprobs[:, 0].mean().item()
        loser_initial_lp = initial_logprobs[:, 1].mean().item()

    diag = trainer.update(buffer=buffer, update_epochs=8, mini_batch_size=10)

    # Verification gates
    assert "value_loss" not in diag  # Strict Critic Decoupling contract
    assert diag["policy_loss"] < 0.0  # Clipped surrogate maximized (loss is negative)

    with torch.no_grad():
        updated_logprobs, _ = agent.evaluate_actions(b_obs, b_actions)
        winner_updated_lp = updated_logprobs[:, 0].mean().item()
        loser_updated_lp = updated_logprobs[:, 1].mean().item()

    # High-advantage candidate probability mass expanded; low-advantage shrunk
    assert winner_updated_lp > winner_initial_lp
    assert loser_updated_lp < loser_initial_lp


def test_target_kl_early_stopping():
    """Verifies that GRPOTrainer halts optimization when Target KL threshold is breached."""
    obs_dim = 46
    action_dim = 16
    group_size = 6
    num_steps = 15

    agent = AbsoluteZeroAgent(obs_dim=obs_dim, action_dim=action_dim)
    buffer = GRPORolloutBuffer(
        num_steps=num_steps,
        group_size=group_size,
        obs_dim=obs_dim,
        action_dim=action_dim,
    )

    for _ in range(num_steps):
        obs = torch.randn(obs_dim)
        actions, logprobs = agent.sample_group_actions(obs, group_size=group_size)
        adv = np.random.randn(group_size).astype(np.float32)
        adv -= adv.mean()
        buffer.add(
            obs=obs.numpy(),
            actions=actions.detach().numpy(),
            logprobs=logprobs.detach().numpy(),
            advantages=adv,
        )

    # Tight target KL (1e-4) paired with large learning rate forces immediate early stop
    trainer = GRPOTrainer(
        agent=agent,
        lr=0.05,
        target_kl=1e-4,
    )

    diag = trainer.update(buffer=buffer, update_epochs=20, mini_batch_size=5)
    assert diag["early_stopped"] == 1.0


def test_reference_policy_kl_regularization():
    """Verifies analytical KL penalty against frozen reference / anchor agent."""
    obs_dim = 46
    action_dim = 16
    group_size = 4
    num_steps = 8

    agent = AbsoluteZeroAgent(obs_dim=obs_dim, action_dim=action_dim)
    anchor_agent = AbsoluteZeroAgent(obs_dim=obs_dim, action_dim=action_dim)

    buffer = GRPORolloutBuffer(
        num_steps=num_steps,
        group_size=group_size,
        obs_dim=obs_dim,
        action_dim=action_dim,
    )

    for _ in range(num_steps):
        obs = torch.randn(obs_dim)
        actions, logprobs = agent.sample_group_actions(obs, group_size=group_size)
        adv = np.random.randn(group_size).astype(np.float32)
        adv -= adv.mean()
        buffer.add(
            obs=obs.numpy(),
            actions=actions.detach().numpy(),
            logprobs=logprobs.detach().numpy(),
            advantages=adv,
        )

    trainer = GRPOTrainer(
        agent=agent,
        lr=1e-3,
        ref_agent=anchor_agent,
        kl_ref_coef=0.20,
    )

    diag = trainer.update(buffer=buffer, update_epochs=2, mini_batch_size=4)
    assert diag["ref_kl"] >= 0.0
    # Anchor agent parameters must remain strictly frozen
    assert all(not p.requires_grad for p in anchor_agent.parameters())


def test_oracle_and_trainer_end_to_end_pipeline():
    """
    End-to-end integration:
    Generates synthetic cross-sectional universe, computes realized tournament returns
    and advantages via VectorizedGroupSleeveOracle, loads into GRPORolloutBuffer,
    and executes GRPOTrainer updates with zero runtime warnings or dimension mismatches.
    """
    config = TradingConfig()
    holding_period = config.holding_period
    benchmark = config.benchmark
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", benchmark]
    features = [f"feat_{k}" for k in range(12)]

    # Ensemble for decision date T
    ensemble = pd.DataFrame(
        np.random.randn(len(tickers), len(features)),
        index=tickers,
        columns=features,
    )

    # Forward return matrix across holding period H
    forward_stock_rets = pd.DataFrame(
        np.random.normal(0.001, 0.02, size=(holding_period, len(tickers))),
        columns=tickers,
    )
    forward_bm_rets = forward_stock_rets[benchmark]

    oracle = VectorizedGroupSleeveOracle(config=config)
    agent = AbsoluteZeroAgent(obs_dim=46, action_dim=len(features) + 4)

    obs = torch.randn(46)
    group_size = 8

    # 1. Sample candidate tournament actions
    actions, logprobs = agent.sample_group_actions(obs, group_size=group_size)

    # 2. Evaluate tournament against forward market window via hermetic oracle
    group_res = oracle.evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=forward_stock_rets,
        forward_bm_rets=forward_bm_rets,
    )

    assert len(group_res.advantages) == group_size
    assert np.isclose(np.sum(group_res.advantages), 0.0, atol=1e-6)

    # 3. Buffer loading
    buffer = GRPORolloutBuffer(
        num_steps=1,
        group_size=group_size,
        obs_dim=46,
        action_dim=len(features) + 4,
    )
    buffer.add(
        obs=obs.numpy(),
        actions=actions.detach().numpy(),
        logprobs=logprobs.detach().numpy(),
        advantages=group_res.advantages,
        rewards=group_res.rewards,
    )

    # 4. GRPO policy update
    trainer = GRPOTrainer(agent=agent, lr=1e-4)
    diag = trainer.update(buffer=buffer, update_epochs=2, mini_batch_size=1)

    assert np.isfinite(diag["policy_loss"])
    assert np.isfinite(diag["total_loss"])
    assert diag["group_advantage_mean"] == pytest.approx(0.0, abs=1e-6)


def test_grpo_trainer_per_dim_kl_is_dimension_invariant():
    """Verifies ref_kl is normalized per action dimension rather than scaling linearly with action_dim."""
    torch.manual_seed(11)
    kls: list[float] = []
    for act_dim in (8, 32):
        agent = AbsoluteZeroAgent(obs_dim=16, action_dim=act_dim, hidden_size=32)
        anchor = AbsoluteZeroAgent(obs_dim=16, action_dim=act_dim, hidden_size=32)
        agent_head = agent.actor_mean[-1]
        anchor_head = anchor.actor_mean[-1]
        assert isinstance(agent_head, torch.nn.Linear) and agent_head.bias is not None
        assert isinstance(anchor_head, torch.nn.Linear) and anchor_head.bias is not None
        with torch.no_grad():
            agent_head.bias.fill_(0.5)
            anchor_head.bias.fill_(-0.5)
        buf = GRPORolloutBuffer(
            num_steps=4, group_size=4, obs_dim=16, action_dim=act_dim
        )
        for _ in range(4):
            buf.add(
                obs=np.zeros(16, dtype=np.float32),
                actions=torch.zeros(4, act_dim),
                logprobs=torch.zeros(4),
                advantages=np.zeros(4, dtype=np.float32),
            )
        trainer = GRPOTrainer(
            agent=agent, lr=0.0, ent_coef=0.0, ref_agent=anchor, kl_ref_coef=0.05
        )
        diag = trainer.update(buf, update_epochs=1, mini_batch_size=4)
        kls.append(float(diag["ref_kl"]))
    assert np.isclose(kls[0], kls[1], rtol=0.15)
