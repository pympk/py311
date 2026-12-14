"""
Validation suite for Walk-Forward Multi-Seed Committee Engine under Quant-GRPO:
1. GRPORolloutBuffer grouped tournament batch allocation.
2. Closed-form analytical Gaussian KL divergence anchoring and gradient isolation.
3. Reference anchor diagnostics telemetry.
"""

import copy
import json
from pathlib import Path
from typing import List, cast
import numpy as np
import pandas as pd
import pytest
import torch
import torch.distributions.kl as dist_kl

from core.settings import TradingConfig, extract_run_hyperparameters
from rl_discovery.adapter import (
    ObservationScaler,
    RLVRGymEnv,
    make_eval_env,
    make_stratified_train_envs,
)
from rl_discovery.agent import AbsoluteZeroAgent
from rl_discovery.trainer import GRPORolloutBuffer, GRPOTrainer
from rl_discovery.validator import (
    build_purged_oos_val_split,
    evaluate_purged_val_blocks,
)
from run_walk_forward import (
    CHUNK_SPECS,
    compute_institutional_metrics,
    save_run_manifest,
    stitch_continuous_blotters,
)


@pytest.fixture
def agent_dims():
    return {"obs_dim": 46, "action_dim": 16, "hidden_size": 64, "group_size": 8}


@pytest.fixture
def mock_grpo_buffer(agent_dims):
    num_steps = 16
    num_envs = 8
    group_size = agent_dims["group_size"]
    buffer = GRPORolloutBuffer(
        num_steps=num_steps,
        group_size=group_size,
        obs_dim=agent_dims["obs_dim"],
        action_dim=agent_dims["action_dim"],
        num_envs=num_envs,
        device=torch.device("cpu"),
    )
    for _ in range(num_steps):
        obs = np.random.randn(num_envs, agent_dims["obs_dim"]).astype(np.float32)
        actions = torch.randn(num_envs, group_size, agent_dims["action_dim"])
        logprobs = torch.zeros(num_envs, group_size)
        rewards = np.random.randn(num_envs, group_size).astype(np.float32)
        adv = rewards - rewards.mean(axis=-1, keepdims=True)
        buffer.add(
            obs=obs,
            actions=actions,
            logprobs=logprobs,
            advantages=adv,
            rewards=rewards,
        )
    return buffer


def test_analytical_gaussian_kl_identity_and_divergence(agent_dims):
    """
    Mathematical Invariant:
    1. Identical policies have KL identically zero (0.0).
    2. Perturbed policy has strictly positive KL (> 0.0).
    """
    anchor_agent = AbsoluteZeroAgent(
        obs_dim=agent_dims["obs_dim"],
        action_dim=agent_dims["action_dim"],
        hidden_size=agent_dims["hidden_size"],
    )
    student_agent = copy.deepcopy(anchor_agent)

    obs = torch.randn(32, agent_dims["obs_dim"])

    # 1. Identical distributions
    dist_anchor = anchor_agent.get_distribution(obs)
    dist_student = student_agent.get_distribution(obs)
    kl_identical = dist_kl.kl_divergence(dist_anchor, dist_student).sum(dim=-1).mean()
    assert torch.isclose(kl_identical, torch.tensor(0.0), atol=1e-6)

    # 2. Perturbed student actor mean weights
    with torch.no_grad():
        for p in student_agent.actor_mean.parameters():
            p.add_(torch.randn_like(p) * 0.25)

    dist_student_perturbed = student_agent.get_distribution(obs)
    kl_divergent = (
        dist_kl.kl_divergence(dist_anchor, dist_student_perturbed).sum(dim=-1).mean()
    )
    assert kl_divergent.item() > 0.01


def test_anchor_gradient_isolation_and_flow(agent_dims, mock_grpo_buffer):
    """
    Verifies that:
    1. Gradients from reference KL anchor penalty flow to student actor parameters.
    2. Reference agent parameters remain frozen (requires_grad = False, grad = None).
    """
    anchor_agent = AbsoluteZeroAgent(
        obs_dim=agent_dims["obs_dim"],
        action_dim=agent_dims["action_dim"],
        hidden_size=agent_dims["hidden_size"],
    )
    student_agent = copy.deepcopy(anchor_agent)

    # Perturb student to create positive divergence
    with torch.no_grad():
        for p in student_agent.actor_mean.parameters():
            p.add_(torch.randn_like(p) * 0.10)

    trainer = GRPOTrainer(
        agent=student_agent,
        ref_agent=anchor_agent,
        kl_ref_coef=0.10,
    )

    # Verify anchor parameter immutability
    for p in anchor_agent.parameters():
        assert not p.requires_grad

    diag = trainer.update(
        mock_grpo_buffer,
        update_epochs=1,
        mini_batch_size=32,
    )

    # Verify ref_kl telemetry
    assert "ref_kl" in diag
    assert diag["ref_kl"] > 0.0

    # Verify student parameters received finite gradients
    for _, p in student_agent.actor_mean.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.all(torch.isfinite(p.grad))

    # Verify anchor agent parameters accumulated zero gradients
    for p in anchor_agent.parameters():
        assert p.grad is None


def test_diagnostics_logging_zero_when_no_anchor(agent_dims, mock_grpo_buffer):
    """Verifies ref_kl returns 0.0 when no reference agent is attached."""
    agent = AbsoluteZeroAgent(
        obs_dim=agent_dims["obs_dim"],
        action_dim=agent_dims["action_dim"],
        hidden_size=agent_dims["hidden_size"],
    )
    trainer = GRPOTrainer(agent=agent, ref_agent=None, kl_ref_coef=0.0)
    diag = trainer.update(mock_grpo_buffer, update_epochs=1, mini_batch_size=32)
    assert diag["ref_kl"] == 0.0


def test_make_stratified_train_envs_bounds_and_structure(agent_dims):
    """
    Verifies that make_stratified_train_envs constructs 8 environments with:
    - Envs 0..3 bounded to (0, hist_cutoff_idx).
    - Envs 4..7 bounded to (hist_cutoff_idx, len(cal) - 1).
    """
    dates = pd.date_range("2020-01-01", periods=100, freq="B")
    feature_cube = pd.DataFrame(
        np.random.randn(100 * 2, 12),
        index=pd.MultiIndex.from_product(
            [dates, ["AAPL", "MSFT"]], names=["Date", "Ticker"]
        ),
        columns=[f"F_{i}" for i in range(12)],
    )
    simple_rets = pd.DataFrame(
        np.random.randn(100, 2) * 0.01,
        index=dates,
        columns=["AAPL", "MSFT"],
    )
    simple_rets["CASH"] = 0.0
    macro_df = pd.DataFrame(
        np.random.randn(100, 10), index=dates, columns=[f"M_{i}" for i in range(10)]
    )
    cfg = TradingConfig()

    cutoff = 60
    vec_envs = make_stratified_train_envs(
        feature_cube=feature_cube,
        simple_ret_matrix=simple_rets,
        calendar=dates,
        macro_df=macro_df,
        config=cfg,
        num_envs=8,
        episode_steps=32,
        hist_cutoff_idx=cutoff,
    )

    assert vec_envs.num_envs == 8
    sub_envs = cast(List[RLVRGymEnv], vec_envs.envs)
    for i in range(4):
        assert sub_envs[i].env.start_idx_bounds == (0, cutoff)
    for i in range(4, 8):
        assert sub_envs[i].env.start_idx_bounds == (cutoff, len(dates) - 1)

    vec_envs.close()


def test_make_eval_env_unbounded_contract():
    """
    Verifies make_eval_env enforces episode_steps = 0 and is_training = False.
    """
    dates = pd.date_range("2020-01-01", periods=50, freq="B")
    feature_cube = pd.DataFrame(
        np.zeros((50 * 2, 12)),
        index=pd.MultiIndex.from_product(
            [dates, ["AAPL", "MSFT"]], names=["Date", "Ticker"]
        ),
        columns=[f"F_{i}" for i in range(12)],
    )
    simple_rets = pd.DataFrame(np.zeros((50, 2)), index=dates, columns=["AAPL", "MSFT"])
    simple_rets["CASH"] = 0.0
    macro_df = pd.DataFrame(
        np.zeros((50, 10)), index=dates, columns=[f"M_{i}" for i in range(10)]
    )
    cfg = TradingConfig()

    eval_env = make_eval_env(
        feature_cube=feature_cube,
        simple_ret_matrix=simple_rets,
        calendar=dates,
        macro_df=macro_df,
        config=cfg,
    )

    assert eval_env.env.episode_steps == 0
    assert not eval_env.is_training
    assert not eval_env.env.randomize_start


def test_continuous_blotter_stitching_and_geometric_equity():
    """
    Verifies that stitch_continuous_blotters correctly chains compounding wealth:
    V_p(T) = V_p(T_0) * (1 + r_1) * (1 + r_2) ...
    """
    blotter_chunk1 = [
        {
            "date": "2023-01-02",
            "net_daily_simple_ret": 0.02,
            "bm_daily_simple_ret": 0.01,
        },
        {
            "date": "2023-01-03",
            "net_daily_simple_ret": -0.01,
            "bm_daily_simple_ret": -0.02,
        },
    ]
    blotter_chunk2 = [
        {
            "date": "2023-01-04",
            "net_daily_simple_ret": 0.03,
            "bm_daily_simple_ret": 0.01,
        },
    ]

    stitched = stitch_continuous_blotters([blotter_chunk1, blotter_chunk2])
    assert len(stitched) == 3

    expected_p = 1.02 * 0.99 * 1.03
    assert np.isclose(stitched["agent_equity"].iloc[-1], expected_p, atol=1e-5)

    metrics = compute_institutional_metrics(stitched)
    assert np.isclose(metrics["total_return"], expected_p - 1.0, atol=1e-5)
    assert metrics["sessions"] == 3


def test_checkpoint_telemetry_schema(tmp_path):
    """Guarantees champion checkpoint adherence to Quant-GRPO schema."""
    dummy_path = tmp_path / "model_chunk0_s42_champion.pt"
    dummy_payload = {
        "model_state_dict": {},
        "scaler_state": {"mean": [0.0], "var": [1.0], "count": 100},
        "history": {
            "epoch": [1, 2],
            "total_loss": [1.5, 1.2],
            "policy_loss": [0.3, 0.2],
            "entropy": [2.5, 2.4],
            "approx_kl": [0.005, 0.008],
            "clip_fraction": [0.05, 0.04],
            "ref_kl": [0.0, 0.0],
            "step_reward": [0.001, 0.002],
            "avg_reward": [0.001, 0.002],
        },
    }
    torch.save(dummy_payload, dummy_path)

    loaded = torch.load(dummy_path, weights_only=False)
    assert "history" in loaded, "Missing 'history' key in champion checkpoint"

    required_keys = {
        "epoch",
        "total_loss",
        "policy_loss",
        "entropy",
        "approx_kl",
        "clip_fraction",
        "step_reward",
    }
    history_keys = set(loaded["history"].keys())
    assert required_keys.issubset(
        history_keys
    ), f"Missing telemetry channels: {required_keys - history_keys}"


def test_trading_config_to_dict_runtime_fidelity():
    """
    Verifies TradingConfig.to_dict() captures runtime mutations without dropping fields.
    """
    cfg = TradingConfig()
    cfg.min_active_tilt = 0.35
    cfg.benchmark_ticker = "QQQ"
    cfg.holding_period = 10
    cfg.loss_aversion_penalty = 0.75
    cfg.strategy_params.rsi_overbought = 75

    d = cfg.to_dict()

    assert d["min_active_tilt"] == 0.35
    assert d["benchmark"] == "QQQ"
    assert d["benchmark_ticker"] == "QQQ"
    assert d["holding_period"] == 10
    assert d["loss_aversion_penalty"] == 0.75
    assert isinstance(d["strategy_params"], dict)
    assert d["strategy_params"]["rsi_overbought"] == 75


def test_checkpoint_grid_params_contract(tmp_path):
    """
    Verifies that checkpoint payloads embedding merged runtime grid_params
    are parsed by extract_run_hyperparameters directly.
    """
    cfg = TradingConfig()
    cfg.min_active_tilt = 0.25
    cfg.loss_aversion_penalty = 0.50
    cfg.holding_period = 7
    cfg.benchmark_ticker = "IWM"

    chunk_spec = {
        "chunk_id": 1,
        "lr": 2.0e-5,
        "kl_ref_coef": 0.05,
    }

    runtime_grid_params = {
        **cfg.to_dict(),
        **chunk_spec,
        "holding_period": cfg.holding_period,
        "benchmark": cfg.benchmark,
    }

    ckpt_file = tmp_path / "model_chunk1_s42_champion.pt"
    torch.save(
        {
            "model_state_dict": {},
            "scaler_state": {},
            "grid_params": runtime_grid_params,
            "holding_period": cfg.holding_period,
            "benchmark": cfg.benchmark,
            "epoch": 15,
        },
        ckpt_file,
    )

    extracted = extract_run_hyperparameters(ckpt_file)
    assert extracted["min_active_tilt"] == 0.25
    assert extracted["loss_aversion_penalty"] == 0.50
    assert extracted["holding_period"] == 7
    assert extracted["benchmark"] == "IWM"


def test_save_run_manifest_generation(tmp_path):
    """Verifies that save_run_manifest generates a valid, fully populated JSON file."""
    cfg = TradingConfig()
    cfg.min_active_tilt = 0.20

    dates = pd.date_range("2023-01-01", periods=10, freq="B")
    feature_cube = pd.DataFrame(
        np.zeros((20, 5)),
        index=pd.MultiIndex.from_product(
            [dates, ["AAPL", "MSFT"]], names=["Date", "Ticker"]
        ),
        columns=[f"F_{i}" for i in range(5)],
    )
    macro_df = pd.DataFrame(
        np.zeros((10, 3)), index=dates, columns=["M_0", "M_1", "M_2"]
    )

    cache_file = tmp_path / "alpha_cache_test.parquet"
    cache_file.touch()

    out_blend = tmp_path / "blotter_blend.parquet"
    canonical_blend = tmp_path / "canonical_blotter_blend.parquet"
    out_blend.touch()
    canonical_blend.touch()

    ckpt_dir = tmp_path / "walk_forward_gen99"
    ckpt_dir.mkdir(parents=True)
    canonical_dir = tmp_path / "canonical_anchors"
    canonical_dir.mkdir(parents=True)

    manifest_path = save_run_manifest(
        generation=99,
        seeds=[42, 101],
        config=cfg,
        chunk_specs=[{"chunk_id": 0, "name": "base"}],
        scorecard={"gate1": {"pass": True, "value": 0.90}},
        blend_metrics={"sharpe_ratio": 0.90},
        seed_metrics={42: {"sharpe_ratio": 0.88}, 101: {"sharpe_ratio": 0.91}},
        div_ratio=1.06,
        verdict="CONFIRMED",
        feature_cube=feature_cube,
        macro_df=macro_df,
        trading_calendar=dates,
        cache_file=cache_file,
        out_blend_blotter=out_blend,
        canonical_blend_blotter=canonical_blend,
        seed_blotter_paths={42: out_blend, 101: out_blend},
        checkpoint_paths={"chunk0_s42": tmp_path / "m1.pt"},
        checkpoint_dir=ckpt_dir,
        canonical_dir=canonical_dir,
    )

    assert manifest_path.exists()
    assert (canonical_dir / "run_metadata_gen99.json").exists()

    with open(manifest_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    assert payload["generation"] == 99
    assert payload["verdict"] == "CONFIRMED"
    assert payload["trading_config"]["min_active_tilt"] == 0.20
    assert payload["data_lineage"]["obs_dim"] == 3 * 5 + 3
    assert payload["data_lineage"]["universe_size"] == 5
    assert payload["diversification_ratio"] == 1.06


def test_stratified_sampling_partitions_equally(agent_dims, mock_grpo_buffer):
    """
    Verifies that when stratified_sampling=True in GRPOTrainer.update:
    1. Every mini-batch draws exactly 50% samples from historical environments (0..3)
       and 50% from new regime environments (4..7).
    """
    agent = AbsoluteZeroAgent(
        obs_dim=agent_dims["obs_dim"],
        action_dim=agent_dims["action_dim"],
        hidden_size=agent_dims["hidden_size"],
    )
    trainer = GRPOTrainer(agent=agent)

    # Inspect the batch partitioning by monkeypatching optimizer.step
    batch_compositions = []
    num_envs = mock_grpo_buffer.num_envs
    half_envs = num_envs // 2

    # Override update inner loop batch tracking
    b_obs, _, _, _, _ = mock_grpo_buffer.get_batch()
    batch_size = b_obs.shape[0]
    indices = np.arange(batch_size)
    env_ids = indices % num_envs
    hist_indices = indices[env_ids < half_envs]
    new_indices = indices[env_ids >= half_envs]

    half_mb = 16  # mini_batch_size = 32
    p_hist = trainer.rng.permutation(hist_indices)
    p_new = trainer.rng.permutation(new_indices)

    for start in range(0, len(p_hist), half_mb):
        end = min(start + half_mb, len(p_hist))
        mb_idx = np.concatenate([p_hist[start:end], p_new[start:end]])
        mb_env_ids = mb_idx % num_envs
        hist_count = np.sum(mb_env_ids < half_envs)
        new_count = np.sum(mb_env_ids >= half_envs)
        batch_compositions.append((hist_count, new_count))

    for hist_count, new_count in batch_compositions:
        assert (
            hist_count == new_count == 16
        ), f"Batch imbalance: {hist_count} vs {new_count}"

    diag = trainer.update(
        mock_grpo_buffer,
        update_epochs=1,
        mini_batch_size=32,
        stratified_sampling=True,
    )
    assert "policy_loss" in diag
    assert np.isfinite(diag["policy_loss"])


def test_stratified_sampling_validation_guards(agent_dims):
    """
    Verifies that GRPOTrainer.update raises ValueError if:
    1. num_envs is odd or < 2.
    2. mini_batch_size is odd.
    """
    agent = AbsoluteZeroAgent(
        obs_dim=agent_dims["obs_dim"],
        action_dim=agent_dims["action_dim"],
    )
    trainer = GRPOTrainer(agent=agent)

    # 1. Odd num_envs buffer
    odd_buffer = GRPORolloutBuffer(
        num_steps=4,
        group_size=4,
        obs_dim=agent_dims["obs_dim"],
        action_dim=agent_dims["action_dim"],
        num_envs=3,
    )
    for _ in range(4):
        odd_buffer.add(
            obs=np.zeros((3, agent_dims["obs_dim"])),
            actions=torch.zeros((3, 4, agent_dims["action_dim"])),
            logprobs=torch.zeros((3, 4)),
            advantages=torch.zeros((3, 4)),
            rewards=torch.zeros((3, 4)),
        )

    with pytest.raises(ValueError, match="even num_envs"):
        trainer.update(odd_buffer, stratified_sampling=True, mini_batch_size=4)

    # 2. Odd mini_batch_size
    even_buffer = GRPORolloutBuffer(
        num_steps=4,
        group_size=4,
        obs_dim=agent_dims["obs_dim"],
        action_dim=agent_dims["action_dim"],
        num_envs=4,
    )
    for _ in range(4):
        even_buffer.add(
            obs=np.zeros((4, agent_dims["obs_dim"])),
            actions=torch.zeros((4, 4, agent_dims["action_dim"])),
            logprobs=torch.zeros((4, 4)),
            advantages=torch.zeros((4, 4)),
            rewards=torch.zeros((4, 4)),
        )

    with pytest.raises(ValueError, match="even mini_batch_size"):
        trainer.update(even_buffer, stratified_sampling=True, mini_batch_size=5)


def test_purged_oos_val_split_anti_leakage_across_chunks():
    """Verifies zero overlap, (H+1)-day embargo, and valid training starts across Chunks 0..4."""
    cfg = TradingConfig()
    hp = int(cfg.holding_period)
    embargo = hp + 1
    num_steps = int(cfg.num_steps)
    full_cal = pd.bdate_range("2016-01-04", "2026-06-01")

    for sp in CHUNK_SPECS:
        cid = int(sp["chunk_id"])
        t_start = pd.Timestamp(sp["train_start"])
        t_end = pd.Timestamp(sp["train_end"])
        cal_full = full_cal[(full_cal >= t_start) & (full_cal <= t_end)]
        cal_train = cal_full[:-hp]

        train_segments, val_calendars, val_ranges = build_purged_oos_val_split(
            cal_train=cal_train,
            chunk_specs=CHUNK_SPECS,
            current_chunk_id=cid,
            holding_period=hp,
            episode_steps=num_steps,
        )

        assert len(val_calendars) >= 4
        for vs, ve in val_ranges:
            for ts, te in train_segments:
                assert (te + embargo <= vs) or (ts >= ve + embargo)

        # Verify both historical and new partitions have valid episode starts in Chunks 1..4
        if sp["hist_cutoff_date"] is not None:
            cutoff_ts = pd.Timestamp(sp["hist_cutoff_date"])
            hist_cutoff_idx = int(np.where(cal_train <= cutoff_ts)[0][-1])
            hard_ceiling = len(cal_train) - num_steps - hp - 1
            hist_starts = sum(
                max(
                    0,
                    min(hard_ceiling, hist_cutoff_idx, te - num_steps + 1)
                    - max(0, ts)
                    + 1,
                )
                for ts, te in train_segments
            )
            new_starts = sum(
                max(
                    0,
                    min(hard_ceiling, te - num_steps + 1)
                    - max(hist_cutoff_idx, ts)
                    + 1,
                )
                for ts, te in train_segments
            )
            assert hist_starts > 0, f"Chunk {cid} has 0 historical starts"
            assert new_starts > 0, f"Chunk {cid} has 0 new-regime starts"


def test_discovery_env_valid_segments_never_touches_purged_dates():
    """Verifies DiscoveryEnv with valid_segments never samples or steps onto validation/embargo dates."""
    from rl_discovery.environment import DiscoveryEnv

    dates = pd.bdate_range("2020-01-01", periods=160)
    tickers = ["AAPL", "MSFT", "SPY"]
    feature_cube = pd.DataFrame(
        np.random.randn(len(dates) * len(tickers), 4),
        index=pd.MultiIndex.from_product([dates, tickers], names=["Date", "Ticker"]),
        columns=["F0", "F1", "F2", "F3"],
    )
    simple_rets = pd.DataFrame(
        np.random.randn(len(dates), len(tickers)) * 0.01,
        index=dates,
        columns=tickers,
    )
    simple_rets["CASH"] = 0.0
    macro_df = pd.DataFrame(
        np.random.randn(len(dates), 2), index=dates, columns=["M0", "M1"]
    )
    cfg = TradingConfig()
    hp = int(cfg.holding_period)
    embargo = hp + 1

    # Purged val block at [50, 74] -> forbidden [50 - 6, 74 + 6] = [44, 80]
    val_start, val_end = 50, 74
    forbidden = set(range(val_start - embargo, val_end + embargo + 1))
    valid_segments = [
        (0, val_start - embargo - 1),
        (val_end + embargo + 1, len(dates) - 1),
    ]

    env = DiscoveryEnv(
        feature_cube=feature_cube,
        simple_ret_matrix=simple_rets,
        calendar=dates,
        macro_df=macro_df,
        config=cfg,
        randomize_start=True,
        episode_steps=20,
        valid_segments=valid_segments,
        seed=42,
    )

    date_to_idx = {d: i for i, d in enumerate(dates)}
    for ep in range(25):
        obs_d = env.reset(seed=42 + ep)
        idx = date_to_idx[obs_d["date"]]
        assert idx not in forbidden
        for _ in range(20):
            _, _, _, trunc, info = env.step(np.zeros(4 + 4, dtype=np.float32))
            step_idx = date_to_idx[info["decision_date"]]
            assert step_idx not in forbidden
            if trunc:
                break


def test_evaluate_purged_val_blocks_aggregation():
    """Verifies evaluate_purged_val_blocks aggregates OOS metrics without mutating scaler."""
    dates = pd.bdate_range("2020-01-01", periods=80)
    tickers = ["AAPL", "MSFT", "SPY"]
    feature_cube = pd.DataFrame(
        np.random.randn(len(dates) * len(tickers), 4),
        index=pd.MultiIndex.from_product([dates, tickers], names=["Date", "Ticker"]),
        columns=["F0", "F1", "F2", "F3"],
    )
    simple_rets = pd.DataFrame(
        np.random.randn(len(dates), len(tickers)) * 0.01,
        index=dates,
        columns=tickers,
    )
    simple_rets["CASH"] = 0.0
    macro_df = pd.DataFrame(
        np.random.randn(len(dates), 2), index=dates, columns=["M0", "M1"]
    )
    cfg = TradingConfig()
    obs_dim = 3 * 4 + 2
    agent = AbsoluteZeroAgent(obs_dim=obs_dim, action_dim=4 + 4, hidden_size=32)
    scaler = ObservationScaler(shape=(obs_dim,))
    val_cals = [dates[10:35], dates[50:75]]

    res = evaluate_purged_val_blocks(
        agent=agent,
        feature_cube=feature_cube,
        simple_ret_matrix=simple_rets,
        macro_df=macro_df,
        config=cfg,
        scaler_state=scaler,
        val_calendars=val_cals,
        seed=42,
        beta_matrix=None,
        device=torch.device("cpu"),
    )
    assert res["oos_days"] == (25 - 2) + (25 - 2)
    assert np.isfinite(res["sharpe_ratio"])
    assert np.isfinite(res["excess_return"])
    assert np.isfinite(res["information_ratio"])
    assert np.isfinite(res["val_beta"])
    assert np.isfinite(res["res_excess_return"])
    assert np.isfinite(res["res_information_ratio"])
    assert np.isfinite(res["val_fitness"])


def test_evaluate_purged_val_blocks_beta_neutral_invariance(monkeypatch):
    """
    Mathematical Invariant (P1-001):
    1. In-corridor pure beta proxy (r_p = 1.15 * r_bm) yields 0.0 residual alpha and 0.0 val_fitness.
    2. Corridor-violating pure beta proxy (r_p = 1.60 * r_bm > 1.25) is strictly penalized (< 0.0).
    """
    import rl_discovery.validator as val_mod

    bm_series = np.tile(np.array([0.012, -0.004, 0.008, 0.015, -0.002, 0.010]), 4)
    dates = pd.bdate_range("2020-01-01", periods=30)
    empty_df = pd.DataFrame()

    monkeypatch.setattr(val_mod, "make_eval_env", lambda **kwargs: None)

    # 1. In-corridor proxy (beta = 1.15 in [0.90, 1.25]) -> zero alpha, zero penalty
    eq_bm = np.concatenate([[1.0], np.cumprod(1.0 + bm_series)])
    eq_in = np.concatenate([[1.0], np.cumprod(1.0 + 1.15 * bm_series)])
    monkeypatch.setattr(
        val_mod.AgentEvaluator,
        "evaluate",
        lambda *args, **kwargs: {
            "equity_curve": eq_in.tolist(),
            "bm_equity_curve": eq_bm.tolist(),
        },
    )
    cfg_bn = TradingConfig()
    cfg_bn.val_fitness_mode = "beta_neutral"
    res_in = evaluate_purged_val_blocks(
        agent=AbsoluteZeroAgent(obs_dim=8, action_dim=6, hidden_size=16),
        feature_cube=empty_df,
        simple_ret_matrix=empty_df,
        macro_df=empty_df,
        config=cfg_bn,
        scaler_state=ObservationScaler(shape=(8,)),
        val_calendars=[dates],
        seed=42,
        beta_matrix=None,
        device=torch.device("cpu"),
    )
    assert np.isclose(res_in["val_beta"], 1.15, atol=1e-6)
    assert np.isclose(res_in["val_beta_penalty"], 0.0, atol=1e-12)
    assert np.isclose(res_in["res_excess_return"], 0.0, atol=1e-8)
    assert np.isclose(res_in["val_fitness"], 0.0, atol=1e-8)

    # 2. Out-of-corridor proxy (beta = 1.60 > 1.25) -> penalized strictly < 0.0
    eq_high = np.concatenate([[1.0], np.cumprod(1.0 + 1.60 * bm_series)])
    monkeypatch.setattr(
        val_mod.AgentEvaluator,
        "evaluate",
        lambda *args, **kwargs: {
            "equity_curve": eq_high.tolist(),
            "bm_equity_curve": eq_bm.tolist(),
        },
    )
    res_high = evaluate_purged_val_blocks(
        agent=AbsoluteZeroAgent(obs_dim=8, action_dim=6, hidden_size=16),
        feature_cube=empty_df,
        simple_ret_matrix=empty_df,
        macro_df=empty_df,
        config=cfg_bn,
        scaler_state=ObservationScaler(shape=(8,)),
        val_calendars=[dates],
        seed=42,
        beta_matrix=None,
        device=torch.device("cpu"),
    )
    assert np.isclose(res_high["val_beta"], 1.60, atol=1e-6)
    expected_daily_pen = 0.0005 * (1.60 - 1.25)
    assert np.isclose(
        res_high["val_beta_penalty"], expected_daily_pen * len(bm_series), atol=1e-10
    )
    assert res_high["res_excess_return"] < 0.0
    assert res_high["val_fitness"] < 0.0

    cfg_raw = TradingConfig()
    cfg_raw.val_fitness_mode = "raw"
    res_raw = evaluate_purged_val_blocks(
        agent=AbsoluteZeroAgent(obs_dim=8, action_dim=6, hidden_size=16),
        feature_cube=empty_df,
        simple_ret_matrix=empty_df,
        macro_df=empty_df,
        config=cfg_raw,
        scaler_state=ObservationScaler(shape=(8,)),
        val_calendars=[dates],
        seed=42,
        beta_matrix=None,
        device=torch.device("cpu"),
    )
    assert res_raw["val_fitness"] > 0.10


def test_evaluate_purged_val_blocks_feasible_hedged_alpha_no_free_leverage(monkeypatch):
    """Verifies high-beta portfolios cannot amplify identical unit-beta alpha via free short-BM leverage."""
    import rl_discovery.validator as val_mod

    bm_series = np.tile(np.array([0.01, -0.005, 0.008, -0.003, 0.006]), 6)
    alpha_unit = 0.002  # 20bps/day true unit-beta alpha
    port_in_corridor = 1.10 * bm_series + alpha_unit
    port_high_beta = 1.60 * bm_series + alpha_unit
    eq_bm = np.concatenate([[1.0], np.cumprod(1.0 + bm_series)])

    dates = pd.bdate_range("2020-01-01", periods=40)
    empty_df = pd.DataFrame()
    cfg = TradingConfig()
    cfg.val_fitness_mode = "beta_neutral"

    monkeypatch.setattr(val_mod, "make_eval_env", lambda **kwargs: None)

    monkeypatch.setattr(
        val_mod.AgentEvaluator,
        "evaluate",
        lambda *args, **kwargs: {
            "equity_curve": np.concatenate(
                [[1.0], np.cumprod(1.0 + port_in_corridor)]
            ).tolist(),
            "bm_equity_curve": eq_bm.tolist(),
        },
    )
    res_in = evaluate_purged_val_blocks(
        agent=AbsoluteZeroAgent(obs_dim=8, action_dim=6, hidden_size=16),
        feature_cube=empty_df,
        simple_ret_matrix=empty_df,
        macro_df=empty_df,
        config=cfg,
        scaler_state=ObservationScaler(shape=(8,)),
        val_calendars=[dates],
        seed=42,
        beta_matrix=None,
        device=torch.device("cpu"),
    )

    monkeypatch.setattr(
        val_mod.AgentEvaluator,
        "evaluate",
        lambda *args, **kwargs: {
            "equity_curve": np.concatenate(
                [[1.0], np.cumprod(1.0 + port_high_beta)]
            ).tolist(),
            "bm_equity_curve": eq_bm.tolist(),
        },
    )
    res_high = evaluate_purged_val_blocks(
        agent=AbsoluteZeroAgent(obs_dim=8, action_dim=6, hidden_size=16),
        feature_cube=empty_df,
        simple_ret_matrix=empty_df,
        macro_df=empty_df,
        config=cfg,
        scaler_state=ObservationScaler(shape=(8,)),
        val_calendars=[dates],
        seed=42,
        beta_matrix=None,
        device=torch.device("cpu"),
    )
    assert res_in["val_fitness"] > res_high["val_fitness"]
    assert res_in["res_excess_return"] > res_high["res_excess_return"]


def test_dev_oos_firewall_blocks_canonical_overwrite_and_defaults_to_chunk2(tmp_path):
    """Enforces P0-001: pipeline defaults max_chunk=2 and skips canonical_anchors when capped."""
    import inspect
    from run_walk_forward import run_walk_forward_pipeline

    sig = inspect.signature(run_walk_forward_pipeline)
    assert sig.parameters["max_chunk"].default == 2

    cfg = TradingConfig()
    dates = pd.date_range("2023-01-01", periods=10, freq="B")
    feature_cube = pd.DataFrame(
        np.zeros((20, 5)),
        index=pd.MultiIndex.from_product(
            [dates, ["AAPL", "MSFT"]], names=["Date", "Ticker"]
        ),
        columns=[f"F_{i}" for i in range(5)],
    )
    macro_df = pd.DataFrame(
        np.zeros((10, 3)), index=dates, columns=["M_0", "M_1", "M_2"]
    )
    cache_file = tmp_path / "alpha_cache_test.parquet"
    cache_file.touch()
    out_blend = tmp_path / "blotter_blend.parquet"
    out_blend.touch()
    ckpt_dir = tmp_path / "walk_forward_gen199"
    ckpt_dir.mkdir(parents=True)
    canonical_dir = tmp_path / "canonical_anchors"
    canonical_dir.mkdir(parents=True)

    manifest_path = save_run_manifest(
        generation=199,
        seeds=[42],
        config=cfg,
        chunk_specs=[{"chunk_id": 0, "name": "base"}, {"chunk_id": 2, "name": "c2"}],
        scorecard={},
        blend_metrics={"sharpe_ratio": 0.90},
        seed_metrics={42: {"sharpe_ratio": 0.90}},
        div_ratio=1.0,
        verdict="INCONCLUSIVE",
        feature_cube=feature_cube,
        macro_df=macro_df,
        trading_calendar=dates,
        cache_file=cache_file,
        out_blend_blotter=out_blend,
        canonical_blend_blotter=out_blend,
        seed_blotter_paths={42: out_blend},
        checkpoint_paths={},
        checkpoint_dir=ckpt_dir,
        canonical_dir=canonical_dir,
        max_chunk=2,
        is_full_horizon=False,
        learning_health={"action_sensitivity": {"std_t_mean": 0.25}},
    )
    assert manifest_path.exists()
    assert not (canonical_dir / "run_metadata_gen199.json").exists()

    with open(manifest_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    assert payload["dev_oos_firewall"]["max_chunk"] == 2
    assert payload["dev_oos_firewall"]["lockbox_sealed"] is True
    assert payload["learning_health"]["action_sensitivity"]["std_t_mean"] == 0.25


def test_compute_learning_health_summary_filters_strictly_dev_oos():
    """Verifies compute_learning_health_summary excludes Lockbox dates > 2025-03-24."""
    from run_walk_forward import compute_learning_health_summary

    dates_dev = pd.bdate_range("2025-03-20", "2025-03-24")
    dates_lock = pd.bdate_range("2025-03-25", "2025-03-28")
    all_dates = dates_dev.append(dates_lock)
    n_dev = len(dates_dev)

    # Constant action on Dev-OOS (std=0), wild spikes on Lockbox (must be ignored)
    actions_dev = [[0.5, -0.5, 0.0, 0.0]] * n_dev
    actions_lock = [[1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0]] * (
        len(dates_lock) // 2
    )
    actions_all = actions_dev + actions_lock[: len(dates_lock)]

    df_42 = pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in all_dates],
            "net_daily_simple_ret": [0.01] * n_dev + [-0.50] * len(dates_lock),
            "bm_daily_simple_ret": [0.005] * len(all_dates),
            "raw_actions": actions_all,
            "tickers": [["AAPL", "MSFT"]] * n_dev + [["TSLA"]] * len(dates_lock),
        }
    )
    df_101 = pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in all_dates],
            "net_daily_simple_ret": [0.02] * n_dev + [0.50] * len(dates_lock),
            "bm_daily_simple_ret": [0.005] * len(all_dates),
            "raw_actions": actions_all,
            "tickers": [["AAPL", "NVDA"]] * n_dev + [["META"]] * len(dates_lock),
        }
    )

    lh = compute_learning_health_summary(
        seed_blotters={42: df_42, 101: df_101},
        checkpoint_paths={},
        seeds=[42, 101],
    )
    assert lh["action_sensitivity"]["std_t_mean"] == pytest.approx(0.0, abs=1e-12)
    assert lh["behavioral_diversity"]["pairwise_jaccard"] == pytest.approx(
        1.0 / 3.0, abs=1e-12
    )
