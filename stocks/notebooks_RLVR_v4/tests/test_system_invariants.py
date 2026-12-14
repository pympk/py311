"""
System-Wide Quantitative & Architectural Invariants Suite:
1. Cross-split disjointness & (H+1)-day purge gaps across CHUNK_SPECS 0..4.
2. ObservationScaler immutability during validation / evaluation (is_training=False).
3. Dead critic / PPO eradication (no get_value, get_action_and_value, RLOracle, or val_window).
4. Zero-lookahead beta_matrix & T+1 forward-return alignment.
"""

import importlib
import numpy as np
import pandas as pd
import pytest
import torch

from core.oracle import VectorizedGroupSleeveOracle
from core.quant import QuantUtils
from core.settings import TradingConfig
from rl_discovery.adapter import make_eval_env
from rl_discovery.agent import AbsoluteZeroAgent
from rl_discovery.environment import DiscoveryEnv
from rl_discovery.trainer import GRPORolloutBuffer, GRPOTrainer
from rl_discovery.validator import (
    AgentEvaluator,
    assert_chunk_split_invariants,
    build_purged_oos_val_split,
    evaluate_purged_val_blocks,
)
from run_walk_forward import CHUNK_SPECS


def _make_synthetic_market(n_days: int = 100, n_features: int = 4, seed: int = 7):
    rng = np.random.default_rng(seed)
    cfg = TradingConfig()
    bm = cfg.benchmark_ticker
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "META", bm]

    # Random walk positive close prices for zero-lookahead tests
    rets = rng.normal(0.0005, 0.015, size=(n_days, len(tickers)))
    closes = 100.0 * np.cumprod(1.0 + rets, axis=0)
    df_close = pd.DataFrame(closes, index=dates, columns=tickers)

    simple_rets = df_close.pct_change(1, fill_method=None).shift(-1)
    simple_rets["CASH"] = 0.0

    feature_cube = pd.DataFrame(
        rng.normal(0.0, 1.0, size=(n_days * len(tickers), n_features)),
        index=pd.MultiIndex.from_product([dates, tickers], names=["Date", "Ticker"]),
        columns=[f"F{i}" for i in range(n_features)],
    )
    macro_df = pd.DataFrame(
        rng.normal(0.0, 1.0, size=(n_days, 3)),
        index=dates,
        columns=["M0", "M1", "M2"],
    )
    return cfg, dates, df_close, simple_rets, feature_cube, macro_df


def test_cross_split_disjointness_and_embargo_all_chunks():
    """
    Invariant (a): Across CHUNK_SPECS 0..4, train segments, purged OOS val blocks,
    and deployment calendars are pairwise disjoint with >= (H+1) embargo.
    """
    cfg = TradingConfig()
    hp = int(cfg.holding_period)
    num_steps = int(cfg.num_steps)
    master_cal = pd.bdate_range("2016-01-04", "2026-06-30")

    for sp in CHUNK_SPECS:
        cid = int(sp["chunk_id"])
        t_start = pd.Timestamp(sp["train_start"])
        t_end = pd.Timestamp(sp["train_end"])
        d_start = pd.Timestamp(sp["deploy_start"])
        d_end = (
            pd.Timestamp(sp["deploy_end"])
            if sp["deploy_end"] is not None
            else master_cal.max()
        )

        cal_train_full = master_cal[(master_cal >= t_start) & (master_cal <= t_end)]
        assert len(cal_train_full) > hp
        cal_train = cal_train_full[:-hp]
        cal_deploy = master_cal[(master_cal >= d_start) & (master_cal <= d_end)]

        train_segments, val_calendars, val_ranges = build_purged_oos_val_split(
            cal_train=cal_train,
            chunk_specs=CHUNK_SPECS,
            current_chunk_id=cid,
            holding_period=hp,
            episode_steps=num_steps,
        )
        assert_chunk_split_invariants(
            cal_train=cal_train,
            train_segments=train_segments,
            val_calendars=val_calendars,
            val_ranges=val_ranges,
            holding_period=hp,
            cal_deploy=cal_deploy,
            master_calendar=master_cal,
        )


def test_assert_chunk_split_invariants_fails_hard_on_leakage():
    """Tripwire: Injecting an H-day (insufficient) gap or val/deploy overlap must fail hard."""
    cal = pd.bdate_range("2020-01-01", periods=100)
    cal_train = cal[:80]
    cal_deploy = cal[85:]
    hp = 5  # embargo = 6

    # 1. Insufficient train-val embargo (te=19, vs=25 -> diff=6 OK; vs=24 -> diff=5 FAIL)
    with pytest.raises(AssertionError, match="Purge invariant violated"):
        assert_chunk_split_invariants(
            cal_train=cal_train,
            train_segments=[(0, 19), (40, 79)],
            val_calendars=[cal_train[24:34]],
            val_ranges=[(24, 33)],
            holding_period=hp,
        )

    # 2. Insufficient val-deploy embargo (val ends at idx 79, deploy starts at idx 82 -> gap=3 < 6)
    with pytest.raises(AssertionError, match="Val-to-deploy embargo violated"):
        assert_chunk_split_invariants(
            cal_train=cal[:75],
            train_segments=[(0, 50)],
            val_calendars=[cal[60:80]],
            val_ranges=[(60, 79)],
            holding_period=hp,
            cal_deploy=cal[82:],
            master_calendar=cal,
        )


def test_observation_scaler_immutable_during_eval_and_purged_val():
    """
    Invariant (b): ObservationScaler (mean, var, count) MUST remain bit-for-bit
    immutable under is_training=False in make_eval_env, AgentEvaluator, and evaluate_purged_val_blocks.
    """
    cfg, dates, _, simple_rets, feature_cube, macro_df = _make_synthetic_market(
        n_days=90, n_features=4
    )
    obs_dim = 3 * 4 + 3
    agent = AbsoluteZeroAgent(obs_dim=obs_dim, action_dim=4 + 4, hidden_size=32)

    init_mean = np.full(obs_dim, 0.25, dtype=np.float32)
    init_var = np.full(obs_dim, 2.50, dtype=np.float32)
    init_count = 123.0
    scaler_state = {
        "mean": init_mean.copy(),
        "var": init_var.copy(),
        "count": init_count,
    }

    eval_env = make_eval_env(
        feature_cube=feature_cube,
        simple_ret_matrix=simple_rets,
        calendar=dates[:40],
        macro_df=macro_df,
        config=cfg,
        scaler_state=scaler_state,
        seed=42,
    )
    assert eval_env.is_training is False
    AgentEvaluator.evaluate(agent, eval_env, device=torch.device("cpu"))

    assert np.array_equal(eval_env.scaler.mean, init_mean)
    assert np.array_equal(eval_env.scaler.var, init_var)
    assert eval_env.scaler.count == init_count

    val_res = evaluate_purged_val_blocks(
        agent=agent,
        feature_cube=feature_cube,
        simple_ret_matrix=simple_rets,
        macro_df=macro_df,
        config=cfg,
        scaler_state=eval_env.scaler,
        val_calendars=[dates[10:35], dates[50:80]],
        seed=42,
        beta_matrix=None,
        device=torch.device("cpu"),
    )
    assert val_res["oos_days"] > 0
    assert np.isfinite(val_res["val_beta"])
    assert np.isfinite(val_res["val_fitness"])
    assert np.array_equal(eval_env.scaler.mean, init_mean)
    assert np.array_equal(eval_env.scaler.var, init_var)
    assert eval_env.scaler.count == init_count


def test_zero_dead_critic_ppo_and_legacy_artifacts():
    """
    Invariant (c): Critic heads, PPO value methods, RLOracle, and dead val_window are excised.
    """
    agent = AbsoluteZeroAgent(obs_dim=15, action_dim=8, hidden_size=32)
    obs = torch.randn(2, 15)

    with pytest.raises(AttributeError):
        agent.get_value(obs)
    with pytest.raises(AttributeError):
        agent.get_action_and_value(obs)  # type: ignore[attr-defined]

    param_names = [name for name, _ in agent.named_parameters()]
    assert not any("critic" in n.lower() or "value" in n.lower() for n in param_names)

    trainer = GRPOTrainer(agent=agent)
    assert not hasattr(trainer, "critic_optimizer")
    buf = GRPORolloutBuffer(
        num_steps=2, group_size=4, obs_dim=15, action_dim=8, num_envs=1
    )
    for _ in range(2):
        buf.add(
            obs=np.zeros(15, dtype=np.float32),
            actions=torch.zeros(4, 8),
            logprobs=torch.zeros(4),
            advantages=torch.zeros(4),
            rewards=torch.zeros(4),
        )
    diag = trainer.update(buf, update_epochs=1, mini_batch_size=2)
    assert "value_loss" not in diag
    assert "explained_variance" not in diag

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("rl_discovery.oracle")

    cfg = TradingConfig()
    assert not hasattr(cfg, "val_window")


def test_zero_lookahead_beta_matrix_and_forward_return_alignment():
    """
    Invariant (d):
    1. beta_matrix at row T is strictly invariant to shocks at T+1..end.
    2. Forward return matrix at row T equals (P_{T+1} / P_T) - 1.
    3. VectorizedGroupSleeveOracle slices [T+1 .. T+H] (T+1 Close execution).
    4. DiscoveryEnv rejects backward returns injected as simple_ret_matrix.
    """
    cfg, dates, df_close, simple_rets, feature_cube, macro_df = _make_synthetic_market(
        n_days=80, n_features=4
    )
    bm = cfg.benchmark_ticker
    t_idx = 55
    t_date = dates[t_idx]

    beta_clean = QuantUtils.build_rolling_beta_matrix(
        df_close=df_close,
        benchmark=bm,
        window=cfg.beta_window,
        min_beta=cfg.beta_clip_min,
        max_beta=cfg.beta_clip_max,
    )

    df_shocked = df_close.copy()
    df_shocked.loc[dates[t_idx + 1] :, "AAPL"] *= 2.5
    beta_shocked = QuantUtils.build_rolling_beta_matrix(
        df_close=df_shocked,
        benchmark=bm,
        window=cfg.beta_window,
        min_beta=cfg.beta_clip_min,
        max_beta=cfg.beta_clip_max,
    )

    # Row T and all prior rows must be bitwise identical despite T+1 shock
    assert np.allclose(
        beta_clean.loc[:t_date].to_numpy(dtype=np.float64),
        beta_shocked.loc[:t_date].to_numpy(dtype=np.float64),
        atol=0.0,
        rtol=0.0,
    )

    # Forward 1d return alignment: row T == P_{T+1}/P_T - 1
    fwd_1d = QuantUtils.build_forward_return_matrix(df_close, horizon=1)
    expected_t = ((df_close.iloc[t_idx + 1] / df_close.iloc[t_idx]) - 1.0).to_numpy(
        dtype=np.float64
    )
    actual_t = fwd_1d[df_close.columns].iloc[t_idx].to_numpy(dtype=np.float64)
    assert np.allclose(actual_t, expected_t, atol=1e-12, rtol=0.0)

    # Oracle forward window must start at T+1 and span exactly H=holding_period rows
    oracle = VectorizedGroupSleeveOracle(
        config=cfg,
        simple_ret_matrix=simple_rets,
        calendar=dates,
        beta_matrix=beta_clean,
    )
    f_stocks, f_bm, _ = oracle._extract_forward_window_from_calendar(t_date)
    expected_dates = dates[t_idx + 1 : t_idx + 1 + cfg.holding_period]
    assert f_stocks.index.equals(expected_dates)
    assert f_bm.index.equals(expected_dates)

    # Temporal leakage tripwire: backward returns correlated with Gain feature must fail
    backward_rets = df_close.pct_change(1, fill_method=None)
    backward_rets["CASH"] = 0.0
    leak_cube = feature_cube.copy()
    leak_cube["Price Gain 21d"] = (
        backward_rets[df_close.columns].to_numpy(dtype=np.float64).ravel()
    )

    with pytest.raises(ValueError, match="CRITICAL DATA LEAKAGE DETECTED"):
        DiscoveryEnv(
            feature_cube=leak_cube,
            simple_ret_matrix=backward_rets,
            calendar=dates,
            macro_df=macro_df,
            config=cfg,
        )
