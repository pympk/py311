import math
import pytest
import torch

from rl_discovery.agent import AbsoluteZeroAgent, CommitteeAgent


def test_agent_tensor_shapes():
    """
    [GUARD] Verifies Quant-GRPO Actor tensor contracts across single-step,
    group tournament sampling, and batched likelihood evaluation.
    """
    batch_size = 4
    obs_dim = 33
    action_dim = 13
    group_size = 8

    mock_obs = torch.randn(batch_size, obs_dim)
    agent = AbsoluteZeroAgent(obs_dim=obs_dim, action_dim=action_dim)

    # 1. Deterministic Forward Pass & Action Bounds
    det_action = agent.get_deterministic_action(mock_obs)
    assert det_action.shape == (
        batch_size,
        action_dim,
    ), f"Action shape mismatch: {det_action.shape} != {(batch_size, action_dim)}"
    assert torch.all(det_action >= -1.0) and torch.all(
        det_action <= 1.0
    ), "Actions violated [-1.0, 1.0] projection bounds."

    # 2. Single-Step Action and Censored Log Probability
    action, log_prob, entropy = agent.get_action_and_log_prob(mock_obs)
    assert action.shape == (batch_size, action_dim)
    assert log_prob.shape == (batch_size,)
    assert entropy.shape == (batch_size,)
    assert not torch.isnan(log_prob).any(), "NaN found in log-prob computation."

    # 3. Vectorized Group Tournament Sampling (2D State)
    group_actions, group_log_probs = agent.sample_group_actions(
        mock_obs, group_size=group_size
    )
    assert group_actions.shape == (
        batch_size,
        group_size,
        action_dim,
    ), f"Group actions shape mismatch: {group_actions.shape}"
    assert group_log_probs.shape == (
        batch_size,
        group_size,
    ), f"Group log-probs shape mismatch: {group_log_probs.shape}"
    assert torch.all(group_actions >= -1.0) and torch.all(group_actions <= 1.0)

    # 4. Vectorized Group Tournament Sampling (1D State perspective)
    single_obs = mock_obs[0]
    single_g_actions, single_g_log_probs = agent.sample_group_actions(
        single_obs, group_size=group_size
    )
    assert single_g_actions.shape == (group_size, action_dim)
    assert single_g_log_probs.shape == (group_size,)

    # 5. Batched Action Evaluation (3D Tournament Matrix)
    eval_log_probs, eval_entropy = agent.evaluate_actions(mock_obs, group_actions)
    assert eval_log_probs.shape == (batch_size, group_size)
    assert eval_entropy.shape == (batch_size,)

    # 6. Batched Action Evaluation (2D Single-Action Matrix)
    eval_log_probs_2d, eval_entropy_2d = agent.evaluate_actions(mock_obs, action)
    assert eval_log_probs_2d.shape == (batch_size,)
    assert eval_entropy_2d.shape == (batch_size,)


def test_agent_gradient_flow():
    """
    [GUARD] Ensures policy gradients backpropagate strictly through actor
    representation trunk and exploration logstd without critic leakage.
    """
    obs_dim = 46
    action_dim = 16
    group_size = 8
    agent = AbsoluteZeroAgent(obs_dim=obs_dim, action_dim=action_dim)
    mock_obs = torch.randn(2, obs_dim)

    # Simulate Quant-GRPO tournament policy update
    _, log_probs = agent.sample_group_actions(mock_obs, group_size=group_size)
    _, entropy = agent.evaluate_actions(mock_obs, agent.forward(mock_obs))

    loss = -log_probs.mean() - 0.01 * entropy.mean()
    loss.backward()

    # Actor network parameters must receive non-zero, valid gradients
    for name, param in agent.actor_mean.named_parameters():
        assert (
            param.grad is not None
        ), f"Gradient failed to flow through actor_mean.{name}"
        assert not torch.isnan(param.grad).any(), f"NaN gradient in actor_mean.{name}"

    assert (
        agent.actor_logstd.grad is not None
    ), "Gradient failed to flow through actor_logstd"
    assert not torch.isnan(agent.actor_logstd.grad).any()

    # Zero critic parameters invariant
    assert not hasattr(
        agent, "critic"
    ), "Critic attribute illegally present on AbsoluteZeroAgent."


def test_critic_eradication_fail_hard_tripwire():
    """
    [TRIPWIRE] Verifies hard failure when legacy PPO critic or value methods
    are invoked, preventing accumulation of deprecated code.
    """
    agent = AbsoluteZeroAgent()
    mock_obs = torch.randn(2, 46)

    # 1. get_value must explicitly raise AttributeError under Quant-GRPO contract
    with pytest.raises(AttributeError, match="Quant GRPO Decoupling Contract"):
        agent.get_value(mock_obs)

    # 2. Excised legacy PPO joint forward pass must fail loudly
    with pytest.raises(AttributeError):
        agent.get_action_and_value(mock_obs)  # type: ignore[attr-defined]

    # 3. Excised legacy critic parameter block must not exist
    with pytest.raises(AttributeError):
        _ = agent.critic  # type: ignore[attr-defined]


def test_boundary_accessible_projection():
    """
    [INVARIANT] Asserts Boundary-Accessible Projection (1.05 * tanh clamped to [-1.0, 1.0])
    allows reachable corner allocations at finite logit magnitudes without exceeding [-1.0, 1.0].
    """
    obs_dim = 10
    action_dim = 4
    agent = AbsoluteZeroAgent(obs_dim=obs_dim, action_dim=action_dim)
    mock_obs = torch.randn(2, obs_dim)

    # 1. Unmodified forward pass is strictly bounded in [-1.0, 1.0]
    default_action = agent.forward(mock_obs)
    assert torch.all(default_action >= -1.0) and torch.all(default_action <= 1.0)

    # 2. When logits learn strong conviction, exact +1.0 and -1.0 corners are reachable at finite magnitudes
    final_layer = agent.actor_mean[-1]
    assert isinstance(final_layer, torch.nn.Linear)

    with torch.no_grad():
        final_layer.bias.fill_(5.0)
    pos_action = agent.forward(mock_obs)
    assert torch.all(
        pos_action == 1.0
    ), "Boundary projection failed to reach +1.0 corner."

    with torch.no_grad():
        final_layer.bias.fill_(-5.0)
    neg_action = agent.forward(mock_obs)
    assert torch.all(
        neg_action == -1.0
    ), "Boundary projection failed to reach -1.0 corner."


def test_censored_tobit_log_likelihood_tail_clipping():
    """
    [NUMERICAL STABILITY] Verifies Tobit censored log-likelihood clips extreme boundary tails
    at eps = 1e-4, preventing probability ratio explosions during GRPO updates.
    """
    agent = AbsoluteZeroAgent(obs_dim=8, action_dim=4)
    mock_obs = torch.zeros(1, 8)
    probs = agent.get_distribution(mock_obs)

    # Explicit boundary action vectors at extreme limits
    boundary_actions = torch.tensor([[-1.0, 1.0, -1.0, 1.0]])

    log_prob = agent._compute_censored_log_prob(probs, boundary_actions)

    assert not torch.isnan(log_prob).any()
    assert not torch.isinf(log_prob).any()

    # Minimum possible log likelihood per dimension is bounded by log(1e-4)
    min_log_prob = math.log(1e-4) * 4.0
    assert (
        log_prob.item() >= min_log_prob - 1e-5
    ), f"Log-prob {log_prob.item()} breached tail clipping floor {min_log_prob}"


def test_committee_agent_ensemble():
    """
    [ENSEMBLE] Verifies CommitteeAgent averages constituent deterministic actions
    with bit-level parity and zero critic dependencies.
    """
    agent1 = AbsoluteZeroAgent(obs_dim=16, action_dim=4)
    agent2 = AbsoluteZeroAgent(obs_dim=16, action_dim=4)
    agent3 = AbsoluteZeroAgent(obs_dim=16, action_dim=4)

    mock_obs = torch.randn(2, 16)
    committee = CommitteeAgent([agent1, agent2, agent3])

    act1 = agent1.get_deterministic_action(mock_obs)
    act2 = agent2.get_deterministic_action(mock_obs)
    act3 = agent3.get_deterministic_action(mock_obs)
    expected_mean = (act1 + act2 + act3) / 3.0

    committee_act = committee.get_deterministic_action(mock_obs)
    torch.testing.assert_close(committee_act, expected_mean)

    # Empty ensemble guard
    with pytest.raises(ValueError, match="at least one constituent agent"):
        CommitteeAgent([])
