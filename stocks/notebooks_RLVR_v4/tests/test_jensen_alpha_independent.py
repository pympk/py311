"""tests/test_jensen_alpha_independent.py.

Independent Verification Test Suite for Gen 42 Jensen's Residual Alpha Engine.
Audits mathematical kernels across QuantUtils and VectorizedGroupSleeveOracle against
first-principles CAPM formulations, strict temporal invariants, non-parametric
GRPO tournament parity, and evaluate_group_by_date pipeline wiring.
"""

from typing import cast
import numpy as np
import pandas as pd
import pytest
import torch

from core.oracle import VectorizedGroupSleeveOracle
from core.quant import QuantUtils
from core.settings import TradingConfig


@pytest.fixture
def independent_env():
    """Generates synthetic price, feature, and return universe adhering to dynamic config."""
    config = TradingConfig()
    config.benchmark = "BMK"
    config.calendar_ticker = "BMK"
    config.holding_period = 5
    config.slippage_rate = 0.0010
    config.beta_window = 41
    config.beta_clip_min = 0.20
    config.beta_clip_max = 2.50
    config.min_active_tilt = 0.20

    tickers = ["ALPHA_ASSET", "BETA_ASSET", "DEFENSIVE_ASSET", config.benchmark]
    dates = pd.date_range("2024-01-01", periods=120, freq="B")
    rng = np.random.default_rng(2026)

    # Synthetic Geometric Brownian Motion
    daily_rets = rng.normal(0.0004, 0.015, size=(len(dates), len(tickers)))
    # Tie BETA_ASSET to 1.8x benchmark return + noise
    daily_rets[:, 1] = 1.8 * daily_rets[:, 3] + rng.normal(0.0, 0.002, size=len(dates))
    # Tie DEFENSIVE_ASSET to 0.4x benchmark return + noise
    daily_rets[:, 2] = 0.4 * daily_rets[:, 3] + rng.normal(0.0, 0.002, size=len(dates))

    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(daily_rets, axis=0)),
        index=dates,
        columns=tickers,
    )

    feature_names = ["f_mom", "f_vol", "f_quality"]
    ensemble = pd.DataFrame(
        rng.standard_normal((len(tickers) - 1, len(feature_names))),
        index=tickers[:-1],  # Exclude benchmark from active stock basket
        columns=feature_names,
    )

    # Precompute forward returns and historical beta matrix matching pipeline conventions
    simple_ret_matrix = prices.pct_change(1, fill_method=None).shift(-1)
    simple_ret_matrix["CASH"] = 0.0

    beta_matrix = QuantUtils.build_rolling_beta_matrix(
        df_close=prices,
        benchmark=config.benchmark,
        window=config.beta_window,
        min_beta=config.beta_clip_min,
        max_beta=config.beta_clip_max,
    )

    return {
        "config": config,
        "prices": prices,
        "dates": dates,
        "tickers": tickers,
        "ensemble": ensemble,
        "simple_ret_matrix": simple_ret_matrix,
        "beta_matrix": beta_matrix,
    }


def test_quant_utils_beta_matrix_independent_ols_parity(independent_env):
    """Proves QuantUtils.build_rolling_beta_matrix bit-level parity against first-principles sample OLS."""
    cfg = independent_env["config"]
    prices = independent_env["prices"]
    benchmark = cfg.benchmark
    window = cfg.beta_window

    beta_matrix = QuantUtils.build_rolling_beta_matrix(
        df_close=prices,
        benchmark=benchmark,
        window=window,
        min_beta=cfg.beta_clip_min,
        max_beta=cfg.beta_clip_max,
    )

    eval_idx = 75
    eval_date = prices.index[eval_idx]
    hist_prices = prices.iloc[eval_idx - window : eval_idx + 1]
    hist_rets = hist_prices.pct_change(1).dropna()

    bm_ret_slice = hist_rets[benchmark].to_numpy()
    bm_var = np.var(bm_ret_slice, ddof=1)

    for ticker in [t for t in prices.columns if t != benchmark]:
        stock_ret_slice = hist_rets[ticker].to_numpy()
        cov_matrix = np.cov(stock_ret_slice, bm_ret_slice, ddof=1)
        manual_beta = cov_matrix[0, 1] / bm_var
        expected_clamped_beta = float(
            np.clip(manual_beta, cfg.beta_clip_min, cfg.beta_clip_max)
        )

        matrix_beta = float(cast(float, beta_matrix.loc[eval_date, ticker]))
        np.testing.assert_allclose(
            matrix_beta,
            expected_clamped_beta,
            atol=1e-12,
            err_msg=f"Discrepancy in OLS beta for ticker {ticker} at date {eval_date}",
        )

    np.testing.assert_allclose(beta_matrix[benchmark], 1.0, atol=1e-12)


def test_rolling_beta_clamping_corridor(independent_env):
    """Proves extreme high-beta and negative-beta assets are bounded strictly to [0.20, 2.50]."""
    cfg = independent_env["config"]
    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    rng = np.random.default_rng(2026)

    # Benchmark returns with non-zero variance to establish valid OLS covariance
    bm_rets = rng.normal(0.001, 0.015, size=len(dates))

    high_beta_rets = 10.0 * bm_rets
    inverse_beta_rets = -3.0 * bm_rets

    df_prices = pd.DataFrame(
        {
            cfg.benchmark: 100.0 * np.cumprod(1.0 + bm_rets),
            "SUPER_LEVERAGED": 100.0 * np.cumprod(1.0 + high_beta_rets),
            "INVERSE_ASSET": 100.0 * np.cumprod(1.0 + inverse_beta_rets),
        },
        index=dates,
    )

    beta_matrix = QuantUtils.build_rolling_beta_matrix(
        df_close=df_prices,
        benchmark=cfg.benchmark,
        window=41,
        min_beta=cfg.beta_clip_min,
        max_beta=cfg.beta_clip_max,
    )

    eval_date = dates[-1]
    assert beta_matrix.loc[eval_date, "SUPER_LEVERAGED"] == pytest.approx(
        cfg.beta_clip_max, abs=1e-8
    )
    assert beta_matrix.loc[eval_date, "INVERSE_ASSET"] == pytest.approx(
        cfg.beta_clip_min, abs=1e-8
    )
    assert beta_matrix.loc[eval_date, cfg.benchmark] == pytest.approx(1.0, abs=1e-12)


def test_temporal_zero_lookahead_tripwire(independent_env):
    """Proves future price modifications (t >= T+1) have zero effect on date T beta (atol = 0.0)."""
    cfg = independent_env["config"]
    prices = independent_env["prices"]

    baseline_beta = QuantUtils.build_rolling_beta_matrix(
        df_close=prices,
        benchmark=cfg.benchmark,
        window=cfg.beta_window,
        min_beta=cfg.beta_clip_min,
        max_beta=cfg.beta_clip_max,
    )

    t_idx = 70
    t_date = prices.index[t_idx]
    baseline_betas_at_t = baseline_beta.loc[t_date].copy()

    # Extreme post-decision shock: Future prices explode by 500%
    prices_shocked = prices.copy()
    prices_shocked.iloc[t_idx + 1 :] = prices_shocked.iloc[t_idx + 1 :] * 5.0

    shocked_beta = QuantUtils.build_rolling_beta_matrix(
        df_close=prices_shocked,
        benchmark=cfg.benchmark,
        window=cfg.beta_window,
        min_beta=cfg.beta_clip_min,
        max_beta=cfg.beta_clip_max,
    )
    shocked_betas_at_t = shocked_beta.loc[t_date]

    np.testing.assert_allclose(
        baseline_betas_at_t.to_numpy(),
        shocked_betas_at_t.to_numpy(),
        atol=0.0,
        err_msg="🚨 Lookahead Violation: Future price changes leaked into historical beta at date T!",
    )


def test_sleeve_beta_composition_linearity(independent_env):
    """Proves candidate sleeve beta satisfies beta_{T, g} = w_active * mean(beta_basket) + w_bm * 1.0."""
    cfg = independent_env["config"]
    ensemble = independent_env["ensemble"]
    tickers = ensemble.index.tolist()

    stock_betas = pd.Series([1.80, 0.70, 1.10], index=tickers, name="historical_betas")

    action = np.zeros((1, ensemble.shape[1] + 4))
    action[0, -4] = -1.0  # offset = 0
    action[0, -3] = 1.0  # full width (picks all 3 tickers)
    action[0, -2] = 1.0  # equity exposure = 1.0
    action[0, -1] = 0.0  # active tilt = 0.60

    h = cfg.holding_period
    dates = pd.date_range("2024-03-01", periods=h, freq="B")
    forward_stock_rets = pd.DataFrame(0.01, index=dates, columns=tickers)
    forward_bm_rets = pd.Series(0.01, index=dates, name=cfg.benchmark)

    oracle = VectorizedGroupSleeveOracle(config=cfg)
    result = oracle.evaluate_group(
        ensemble=ensemble,
        actions=action,
        forward_stock_rets=forward_stock_rets,
        forward_bm_rets=forward_bm_rets,
        stock_betas=stock_betas,
    )

    cand = result.candidates[0]
    expected_basket_beta = float(stock_betas.mean())  # (1.8 + 0.7 + 1.1) / 3 = 1.20
    expected_active_tilt = 0.60
    expected_sleeve_beta = (expected_active_tilt * expected_basket_beta) + (
        (1.0 - expected_active_tilt) * 1.0
    )

    assert cand.active_tilt == pytest.approx(expected_active_tilt, abs=1e-6)
    assert cand.candidate_beta == pytest.approx(expected_sleeve_beta, abs=1e-8)


def test_jensen_alpha_cancels_market_rally_and_crash():
    """Proves that a pure high-beta asset receives ZERO residual reward in rallies and crashes,

    while a true alpha asset wins the tournament in both market regimes.
    """
    config = TradingConfig()
    config.benchmark = "BMK"
    config.holding_period = 2
    config.slippage_rate = 0.0  # Isolate alpha math from turnover drag
    config.beta_penalty_lambda = 0.0
    config.min_basket_width = 1
    config.rank_max_width = 1
    config.enable_structural_beta_budget = False
    config.enable_structural_beta_budget = False

    tickers = ["HIGH_BETA_ZERO_ALPHA", "LOW_BETA_POSITIVE_ALPHA"]
    stock_betas = pd.Series(
        {"HIGH_BETA_ZERO_ALPHA": 1.80, "LOW_BETA_POSITIVE_ALPHA": 0.80}
    )

    ensemble = pd.DataFrame({"f_alpha": [1.0, -1.0]}, index=tickers)

    # Candidate 0 picks HIGH_BETA; Candidate 1 picks LOW_BETA (tilt = 1.0 for both)
    actions = np.array(
        [
            [1.0, -1.0, -1.0, 1.0, 1.0],  # Picks HIGH_BETA
            [-1.0, -1.0, -1.0, 1.0, 1.0],  # Picks LOW_BETA
        ]
    )

    oracle = VectorizedGroupSleeveOracle(config=config)
    dates = pd.date_range("2024-04-01", periods=2, freq="B")

    # REGIME 1: Bull Rally (+4.0% daily market gain)
    bm_rally = pd.Series([0.04, 0.04], index=dates, name="BMK")
    stock_rally = pd.DataFrame(
        {
            "HIGH_BETA_ZERO_ALPHA": [0.072, 0.072],  # 1.8 * 4.0% = +7.2%
            "LOW_BETA_POSITIVE_ALPHA": [0.042, 0.042],  # 0.8 * 4.0% + 1.0% = +4.2%
        },
        index=dates,
    )

    res_rally = oracle.evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=stock_rally,
        forward_bm_rets=bm_rally,
        stock_betas=stock_betas,
    )

    assert (
        res_rally.candidates[0].cumulative_excess_ret
        > res_rally.candidates[1].cumulative_excess_ret
    )

    np.testing.assert_allclose(
        res_rally.candidates[0].mean_daily_alpha, 0.000, atol=1e-8
    )
    np.testing.assert_allclose(
        res_rally.candidates[1].mean_daily_alpha, 0.010, atol=1e-8
    )

    assert res_rally.candidates[1].advantage > 0.0
    assert res_rally.candidates[0].advantage < 0.0

    # REGIME 2: Bear Crash (-4.0% daily market drop)
    bm_crash = pd.Series([-0.04, -0.04], index=dates, name="BMK")
    stock_crash = pd.DataFrame(
        {
            "HIGH_BETA_ZERO_ALPHA": [-0.072, -0.072],
            "LOW_BETA_POSITIVE_ALPHA": [-0.022, -0.022],
        },
        index=dates,
    )

    res_crash = oracle.evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=stock_crash,
        forward_bm_rets=bm_crash,
        stock_betas=stock_betas,
    )

    np.testing.assert_allclose(
        res_crash.candidates[0].mean_daily_alpha, 0.000, atol=1e-8
    )
    np.testing.assert_allclose(
        res_crash.candidates[1].mean_daily_alpha, 0.010, atol=1e-8
    )

    assert res_crash.candidates[1].advantage > 0.0
    assert res_crash.candidates[0].advantage < 0.0


def test_grpo_tournament_advantage_zero_sum_parity(independent_env):
    """Proves non-parametric Quant-GRPO group advantages strictly satisfy sum(A) == 0 and std(A) == 1."""
    cfg = independent_env["config"]
    ensemble = independent_env["ensemble"]
    tickers = ensemble.index.tolist()
    rng = np.random.default_rng(42)

    group_size = 12
    action_dim = ensemble.shape[1] + 4
    actions = rng.uniform(-1.0, 1.0, size=(group_size, action_dim))

    h = cfg.holding_period
    dates = pd.date_range("2024-05-01", periods=h, freq="B")
    forward_stock_rets = pd.DataFrame(
        rng.normal(0.0005, 0.015, size=(h, len(tickers))),
        index=dates,
        columns=tickers,
    )
    forward_bm_rets = pd.Series(
        rng.normal(0.0002, 0.010, size=h), index=dates, name=cfg.benchmark
    )
    stock_betas = pd.Series([1.25, 0.85, 1.40], index=tickers)

    oracle = VectorizedGroupSleeveOracle(config=cfg)
    result = oracle.evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=forward_stock_rets,
        forward_bm_rets=forward_bm_rets,
        stock_betas=stock_betas,
    )

    advantages = result.advantages
    assert len(advantages) == group_size

    np.testing.assert_allclose(
        np.sum(advantages),
        0.0,
        atol=1e-7,
        err_msg="🚨 Zero-sum tournament advantage invariant violated!",
    )
    np.testing.assert_allclose(
        np.std(advantages),
        1.0,
        atol=1e-7,
        err_msg="🚨 Standardized advantage variance invariant violated!",
    )


def test_empty_basket_fallback_preserves_benchmark_beta(independent_env):
    """Proves selecting an empty basket falls back safely to 100% benchmark (beta = 1.0, residual = 0.0)."""
    cfg = independent_env["config"]
    ensemble = independent_env["ensemble"]
    tickers = ensemble.index.tolist()

    h = cfg.holding_period
    dates = pd.date_range("2024-06-01", periods=h, freq="B")
    forward_stock_rets = pd.DataFrame(0.01, index=dates, columns=tickers)
    forward_bm_rets = pd.Series(0.02, index=dates, name=cfg.benchmark)
    stock_betas = pd.Series([1.5, 1.2, 0.9], index=tickers)

    oracle = VectorizedGroupSleeveOracle(config=cfg)

    empty_ensemble = ensemble.iloc[0:0]
    action_empty = np.zeros((1, empty_ensemble.shape[1] + 4))

    result = oracle.evaluate_group(
        ensemble=empty_ensemble,
        actions=action_empty,
        forward_stock_rets=forward_stock_rets,
        forward_bm_rets=forward_bm_rets,
        stock_betas=stock_betas,
    )

    cand = result.candidates[0]
    assert cand.selected_tickers == []
    assert cand.weight_active == 0.0
    assert cand.weight_benchmark == 1.0
    assert cand.candidate_beta == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(cand.daily_alpha_rets, 0.0, atol=1e-12)
    np.testing.assert_allclose(cand.reward, 0.0, atol=1e-12)


# =============================================================================
# PIPELINE INTEGRATION & WIRING VERIFICATION SUITE
# =============================================================================


def test_oracle_evaluate_group_by_date_wiring_parity(independent_env):
    """Proves evaluate_group_by_date automatically looks up date T historical betas

    from beta_matrix, yielding bit-level parity with explicit evaluate_group(stock_betas=...).
    """
    cfg = independent_env["config"]
    ensemble = independent_env["ensemble"]
    simple_ret_matrix = independent_env["simple_ret_matrix"]
    calendar = independent_env["dates"]
    beta_matrix = independent_env["beta_matrix"]

    t_idx = 75
    eval_date = calendar[t_idx]

    rng = np.random.default_rng(777)
    action_dim = ensemble.shape[1] + 4
    actions = rng.uniform(-1.0, 1.0, size=(6, action_dim))

    # 1. Pipeline path: oracle wired with beta_matrix, calling evaluate_group_by_date
    oracle_wired = VectorizedGroupSleeveOracle(
        config=cfg,
        simple_ret_matrix=simple_ret_matrix,
        calendar=calendar,
        beta_matrix=beta_matrix,
    )
    result_by_date = oracle_wired.evaluate_group_by_date(
        ensemble=ensemble,
        actions=actions,
        date=eval_date,
    )

    # 2. Kernel path: explicit evaluate_group with manually sliced forward returns and stock_betas
    f_stocks, f_bm, f_cash = oracle_wired._extract_forward_window_from_calendar(
        eval_date
    )
    expected_betas = beta_matrix.loc[eval_date]
    result_explicit = oracle_wired.evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=f_stocks,
        forward_bm_rets=f_bm,
        forward_cash_rets=f_cash,
        date=eval_date,
        stock_betas=expected_betas,
    )

    # Assert bit-level equivalence between automatic wiring and explicit injection
    np.testing.assert_allclose(
        result_by_date.rewards,
        result_explicit.rewards,
        atol=1e-12,
        err_msg="🚨 Discrepancy in rewards between evaluate_group_by_date wiring and explicit evaluate_group",
    )
    np.testing.assert_allclose(
        result_by_date.advantages,
        result_explicit.advantages,
        atol=1e-12,
        err_msg="🚨 Discrepancy in advantages between evaluate_group_by_date wiring and explicit evaluate_group",
    )

    for g in range(len(actions)):
        cand_date = result_by_date.candidates[g]
        cand_exp = result_explicit.candidates[g]
        assert cand_date.candidate_beta == pytest.approx(
            cand_exp.candidate_beta, abs=1e-12
        )
        np.testing.assert_allclose(
            cand_date.daily_alpha_rets, cand_exp.daily_alpha_rets, atol=1e-12
        )


def test_oracle_evaluate_group_by_date_unwired_fallback_detection(independent_env):
    """Proves omitting beta_matrix defaults to beta = 1.0 (legacy behavior),

    proving that passing beta_matrix is strictly required to activate Gen 42 Jensen Alpha.
    """
    cfg = independent_env["config"]
    ensemble = independent_env["ensemble"]
    simple_ret_matrix = independent_env["simple_ret_matrix"]
    calendar = independent_env["dates"]
    beta_matrix = independent_env["beta_matrix"]

    t_idx = 75
    eval_date = calendar[t_idx]

    # Action that selects top assets with active tilt = 1.0, equity = 1.0
    action = np.zeros((1, ensemble.shape[1] + 4))
    action[0, -4] = -1.0  # offset = 0
    action[0, -3] = 1.0  # width
    action[0, -2] = 1.0  # equity = 1.0
    action[0, -1] = 1.0  # active_tilt = 1.0

    # 1. Unwired Oracle (Gen 41 legacy behavior: beta_matrix = None)
    oracle_unwired = VectorizedGroupSleeveOracle(
        config=cfg,
        simple_ret_matrix=simple_ret_matrix,
        calendar=calendar,
        beta_matrix=None,
    )
    res_unwired = oracle_unwired.evaluate_group_by_date(
        ensemble=ensemble,
        actions=action,
        date=eval_date,
    )
    # Unwired oracle assumes candidate beta = 1.0 identically
    assert res_unwired.candidates[0].candidate_beta == pytest.approx(1.0, abs=1e-12)

    # 2. Wired Oracle (Gen 42 behavior: beta_matrix passed)
    oracle_wired = VectorizedGroupSleeveOracle(
        config=cfg,
        simple_ret_matrix=simple_ret_matrix,
        calendar=calendar,
        beta_matrix=beta_matrix,
    )
    res_wired = oracle_wired.evaluate_group_by_date(
        ensemble=ensemble,
        actions=action,
        date=eval_date,
    )
    # Wired oracle extracts actual portfolio beta != 1.0
    actual_cand_beta = res_wired.candidates[0].candidate_beta
    assert actual_cand_beta != pytest.approx(1.0, abs=1e-4)

    # Alpha returns must diverge: wired alpha neutralizes actual beta
    assert not np.allclose(
        res_wired.candidates[0].daily_alpha_rets,
        res_unwired.candidates[0].daily_alpha_rets,
        atol=1e-6,
    )


def test_evaluate_group_by_date_lookahead_contamination_tripwire(independent_env):
    """Proves future price revisions (t >= T+1) cannot alter date T historical betas

    retrieved during evaluate_group_by_date.
    """
    cfg = independent_env["config"]
    prices = independent_env["prices"]
    ensemble = independent_env["ensemble"]
    calendar = independent_env["dates"]

    t_idx = 70
    eval_date = calendar[t_idx]

    baseline_beta = QuantUtils.build_rolling_beta_matrix(
        df_close=prices,
        benchmark=cfg.benchmark,
        window=cfg.beta_window,
        min_beta=cfg.beta_clip_min,
        max_beta=cfg.beta_clip_max,
    )

    prices_shocked = prices.copy()
    prices_shocked.iloc[t_idx + 1 :] = prices_shocked.iloc[t_idx + 1 :] * 5.0
    shocked_beta = QuantUtils.build_rolling_beta_matrix(
        df_close=prices_shocked,
        benchmark=cfg.benchmark,
        window=cfg.beta_window,
        min_beta=cfg.beta_clip_min,
        max_beta=cfg.beta_clip_max,
    )

    simple_ret_matrix = prices.pct_change(1, fill_method=None).shift(-1)
    simple_ret_matrix["CASH"] = 0.0

    oracle_baseline = VectorizedGroupSleeveOracle(
        config=cfg,
        simple_ret_matrix=simple_ret_matrix,
        calendar=calendar,
        beta_matrix=baseline_beta,
    )
    oracle_shocked = VectorizedGroupSleeveOracle(
        config=cfg,
        simple_ret_matrix=simple_ret_matrix,
        calendar=calendar,
        beta_matrix=shocked_beta,
    )

    action = np.zeros((1, ensemble.shape[1] + 4))
    res_base = oracle_baseline.evaluate_group_by_date(
        ensemble=ensemble, actions=action, date=eval_date
    )
    res_shock = oracle_shocked.evaluate_group_by_date(
        ensemble=ensemble, actions=action, date=eval_date
    )

    assert res_base.candidates[0].candidate_beta == pytest.approx(
        res_shock.candidates[0].candidate_beta, abs=0.0
    )


def test_quant_utils_linear_hinge_penalty_independent_math():
    """Audits linear-hinge factor barrier properties from first principles."""
    corridor_low = 0.90
    corridor_high = 1.25
    lambda_beta = 0.020

    pen_up = QuantUtils.calculate_linear_hinge_penalty(
        beta=1.35,
        corridor_low=corridor_low,
        corridor_high=corridor_high,
        penalty_lambda=lambda_beta,
    )
    pen_down = QuantUtils.calculate_linear_hinge_penalty(
        beta=0.80,
        corridor_low=corridor_low,
        corridor_high=corridor_high,
        penalty_lambda=lambda_beta,
    )
    assert pen_up == pytest.approx(lambda_beta * 0.10, abs=1e-12)
    assert pen_down == pytest.approx(lambda_beta * 0.10, abs=1e-12)

    pen_up_double = QuantUtils.calculate_linear_hinge_penalty(
        beta=1.45,
        corridor_low=corridor_low,
        corridor_high=corridor_high,
        penalty_lambda=lambda_beta,
    )
    assert pen_up_double == pytest.approx(2.0 * pen_up, abs=1e-12)
    assert QuantUtils.calculate_linear_hinge_penalty(beta=float("nan")) == 0.0


def test_linear_hinge_barrier_in_evaluate_group_by_date(independent_env):
    """Proves evaluate_group_by_date integrates historical betas with linear-hinge barrier penalty."""
    cfg = independent_env["config"]
    cfg.beta_penalty_lambda = 0.020
    cfg.beta_penalty_power = 1.0
    cfg.beta_corridor_low = 0.90
    cfg.beta_corridor_high = 1.25

    ensemble = independent_env["ensemble"]
    simple_ret_matrix = independent_env["simple_ret_matrix"]
    calendar = independent_env["dates"]
    beta_matrix = independent_env["beta_matrix"]
    eval_date = calendar[75]

    oracle = VectorizedGroupSleeveOracle(
        config=cfg,
        simple_ret_matrix=simple_ret_matrix,
        calendar=calendar,
        beta_matrix=beta_matrix,
    )

    action = np.zeros((1, ensemble.shape[1] + 4))
    action[0, -4] = -1.0
    action[0, -3] = 1.0
    action[0, -2] = 1.0
    action[0, -1] = 1.0

    res = oracle.evaluate_group_by_date(
        ensemble=ensemble, actions=action, date=eval_date
    )
    cand = res.candidates[0]

    expected_penalty = QuantUtils.calculate_linear_hinge_penalty(
        beta=cand.basket_beta,
        corridor_low=cfg.beta_corridor_low,
        corridor_high=cfg.beta_corridor_high,
        penalty_lambda=cfg.beta_penalty_lambda,
    )

    assert cand.beta_penalty == pytest.approx(expected_penalty, abs=1e-12)
    assert cand.reward == pytest.approx(
        cand.mean_daily_penalized_alpha - expected_penalty, abs=1e-12
    )


def test_quadratic_hinge_barrier_in_evaluate_group_by_date(independent_env):
    """Proves evaluate_group_by_date integrates historical betas with Gen 51 L2 quadratic barrier."""
    cfg = independent_env["config"]
    cfg.beta_penalty_lambda = 0.0030
    cfg.beta_penalty_power = 2.0
    cfg.beta_corridor_low = 0.90
    cfg.beta_corridor_high = 1.25

    ensemble = independent_env["ensemble"]
    simple_ret_matrix = independent_env["simple_ret_matrix"]
    calendar = independent_env["dates"]
    beta_matrix = independent_env["beta_matrix"]
    eval_date = calendar[75]

    oracle = VectorizedGroupSleeveOracle(
        config=cfg,
        simple_ret_matrix=simple_ret_matrix,
        calendar=calendar,
        beta_matrix=beta_matrix,
    )

    action = np.zeros((1, ensemble.shape[1] + 4))
    action[0, -4] = -1.0
    action[0, -3] = 1.0
    action[0, -2] = 1.0
    action[0, -1] = 1.0

    res = oracle.evaluate_group_by_date(
        ensemble=ensemble, actions=action, date=eval_date
    )
    cand = res.candidates[0]

    expected_penalty = QuantUtils.calculate_quadratic_hinge_penalty(
        beta=cand.basket_beta,
        corridor_low=cfg.beta_corridor_low,
        corridor_high=cfg.beta_corridor_high,
        penalty_lambda=cfg.beta_penalty_lambda,
    )

    assert cand.beta_penalty == pytest.approx(expected_penalty, abs=1e-12)
    assert cand.reward == pytest.approx(
        cand.mean_daily_penalized_alpha - expected_penalty, abs=1e-12
    )


def test_evaluate_group_by_date_missing_beta_date_fails_hard(independent_env):
    """Proves missing decision date in attached beta_matrix raises KeyError instead of falling back to 1.0."""
    cfg = independent_env["config"]
    ensemble = independent_env["ensemble"]
    simple_ret_matrix = independent_env["simple_ret_matrix"]
    calendar = independent_env["dates"]
    beta_matrix = independent_env["beta_matrix"]
    eval_date = calendar[75]

    truncated_beta = beta_matrix.drop(index=[eval_date])
    oracle = VectorizedGroupSleeveOracle(
        config=cfg,
        simple_ret_matrix=simple_ret_matrix,
        calendar=calendar,
        beta_matrix=truncated_beta,
    )

    action = np.zeros((1, ensemble.shape[1] + 4))
    with pytest.raises(KeyError, match="missing from attached beta_matrix"):
        oracle.evaluate_group_by_date(ensemble=ensemble, actions=action, date=eval_date)


def test_beta_barrier_extinguishes_high_beta_variance_seeking():
    """Proves Gen 43 barrier flips tournament advantage against high-beta variance winners."""
    cfg = TradingConfig()
    cfg.benchmark = "BMK"
    cfg.holding_period = 2
    cfg.slippage_rate = 0.0
    cfg.min_basket_width = 1
    cfg.rank_max_width = 1
    cfg.enable_structural_beta_budget = False
    cfg.enable_structural_beta_budget = False

    ensemble = pd.DataFrame(
        {"f_alpha": [1.0, -1.0]},
        index=["CORRIDOR_ALPHA", "HIGH_BETA_LOTTERY"],
    )
    stock_betas = pd.Series({"CORRIDOR_ALPHA": 1.05, "HIGH_BETA_LOTTERY": 1.80})
    dates = pd.date_range("2024-04-01", periods=2, freq="B")
    forward_bm = pd.Series([0.01, 0.01], index=dates, name="BMK")
    forward_stocks = pd.DataFrame(
        {
            "CORRIDOR_ALPHA": [0.0115, 0.0115],  # 1.05 * 1% + 10 bps residual
            "HIGH_BETA_LOTTERY": [0.0200, 0.0200],  # 1.80 * 1% + 20 bps residual
        },
        index=dates,
    )
    actions = np.array(
        [
            [1.0, -1.0, -1.0, 1.0, 1.0],
            [-1.0, -1.0, -1.0, 1.0, 1.0],
        ]
    )

    # Gen 42 (unconstrained): HIGH_BETA_LOTTERY wins tournament
    cfg.beta_penalty_lambda = 0.0
    res_g42 = VectorizedGroupSleeveOracle(config=cfg).evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=forward_stocks,
        forward_bm_rets=forward_bm,
        stock_betas=stock_betas,
    )
    assert res_g42.candidates[1].advantage > res_g42.candidates[0].advantage

    # Gen 43 (linear-hinge barrier): CORRIDOR_ALPHA wins tournament
    cfg.beta_penalty_lambda = 0.020
    cfg.beta_penalty_power = 1.0
    res_g43 = VectorizedGroupSleeveOracle(config=cfg).evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=forward_stocks,
        forward_bm_rets=forward_bm,
        stock_betas=stock_betas,
    )
    assert res_g43.candidates[0].advantage > res_g43.candidates[1].advantage
    assert res_g43.candidates[1].advantage < 0.0


def test_discovery_env_beta_budget_zero_lookahead_and_fail_hard(independent_env):
    """Proves DiscoveryEnv/RLVRGymEnv/AgentEvaluator enforce structural beta budgeting,
    preserve zero-lookahead invariance under future price shocks, and fail hard on missing
    beta_matrix dates.
    """
    from rl_discovery.adapter import make_eval_env
    from rl_discovery.validator import AgentEvaluator

    cfg = independent_env["config"]
    cfg.holding_period = 1
    cfg.min_basket_width = 1
    cfg.rank_max_width = 1
    cfg.factor_beta_ortho_mode = "none"
    cfg.enable_structural_beta_budget = True

    prices = independent_env["prices"]
    dates = independent_env["dates"]
    simple_ret_matrix = independent_env["simple_ret_matrix"]
    tickers_active = ["ALPHA_ASSET", "BETA_ASSET", "DEFENSIVE_ASSET"]

    # Force BETA_ASSET top-ranked on every date so structural budget triggers
    cube_rows = []
    for d in dates:
        for t in tickers_active:
            score = 3.0 if t == "BETA_ASSET" else (-1.0 if t == "ALPHA_ASSET" else -2.0)
            cube_rows.append(
                {"Date": d, "Ticker": t, "f_mom": score, "f_vol": 0.0, "f_quality": 0.0}
            )
    active_cube = pd.DataFrame(cube_rows).set_index(["Date", "Ticker"])
    macro_df = pd.DataFrame({"m1": np.zeros(len(dates))}, index=dates)

    t_split = 75
    eval_date = dates[t_split]

    baseline_beta = QuantUtils.build_rolling_beta_matrix(
        df_close=prices,
        benchmark=cfg.benchmark,
        window=cfg.beta_window,
        min_beta=cfg.beta_clip_min,
        max_beta=5.0,
    )
    prices_shocked = prices.copy()
    prices_shocked.iloc[t_split + 1 :] = prices_shocked.iloc[t_split + 1 :] * 5.0
    shocked_beta = QuantUtils.build_rolling_beta_matrix(
        df_close=prices_shocked,
        benchmark=cfg.benchmark,
        window=cfg.beta_window,
        min_beta=cfg.beta_clip_min,
        max_beta=5.0,
    )

    fixed_action = np.array([1.0, 0.0, 0.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float32)

    class _FixedAgent:
        def eval(self):
            return self

        def train(self):
            return self

        def get_deterministic_action(self, obs_tensor):
            return torch.tensor(fixed_action, dtype=torch.float32).unsqueeze(0)

    env_base = make_eval_env(
        feature_cube=active_cube,
        simple_ret_matrix=simple_ret_matrix,
        calendar=dates,
        macro_df=macro_df,
        config=cfg,
        beta_matrix=baseline_beta,
    )
    env_shock = make_eval_env(
        feature_cube=active_cube,
        simple_ret_matrix=simple_ret_matrix,
        calendar=dates,
        macro_df=macro_df,
        config=cfg,
        beta_matrix=shocked_beta,
    )

    blotter_base = AgentEvaluator.evaluate(_FixedAgent(), env_base, detailed_log=True)[
        "blotter"
    ]
    blotter_shock = AgentEvaluator.evaluate(
        _FixedAgent(), env_shock, detailed_log=True
    )["blotter"]

    row_base = blotter_base[t_split]
    row_shock = blotter_shock[t_split]
    assert row_base["basket_beta"] > cfg.beta_corridor_high
    assert row_base["weight_active"] < 1.0
    assert row_base["candidate_beta"] <= cfg.beta_corridor_high + 1e-6
    assert row_base["weight_active"] == pytest.approx(
        row_shock["weight_active"], abs=0.0
    )
    assert row_base["candidate_beta"] == pytest.approx(
        row_shock["candidate_beta"], abs=0.0
    )

    # Fail-hard check on missing decision date in attached beta_matrix
    truncated_beta = baseline_beta.drop(index=[dates[0]])
    env_missing = make_eval_env(
        feature_cube=active_cube,
        simple_ret_matrix=simple_ret_matrix,
        calendar=dates,
        macro_df=macro_df,
        config=cfg,
        beta_matrix=truncated_beta,
    )
    env_missing.reset()
    with pytest.raises(KeyError, match="missing from attached beta_matrix"):
        env_missing.step(fixed_action)


def test_factor_beta_orthogonalization_zero_correlation_and_e2e_parity():
    """Proves QuantUtils.standardize_and_orthogonalize_factors removes linear/log beta
    collinearity and yields bit-exact ticker parity across SelectionLogic, Oracle,
    DiscoveryEnv, and AgentEvaluator with zero future lookahead.
    """
    from core.logic import SelectionLogic
    from rl_discovery.adapter import make_eval_env
    from rl_discovery.validator import AgentEvaluator

    rng = np.random.default_rng(52)
    n_assets = 24
    tickers = [f"STK_{i:02d}" for i in range(n_assets)]
    betas = np.linspace(0.4, 3.6, n_assets)
    log_betas = np.log(betas)

    # Collinear risk factor (like -ATRP/-SemiDev) + orthogonal idiosyncratic factor
    f_collinear = -1.5 * betas + rng.normal(0.0, 0.3, size=n_assets)
    f_idio = rng.normal(0.0, 1.0, size=n_assets)
    raw_mat = np.column_stack([f_collinear, f_idio])

    z_lin = QuantUtils.standardize_and_orthogonalize_factors(
        values=raw_mat, stock_betas=betas, ortho_mode="linear", z_clip=10.0
    )
    z_log = QuantUtils.standardize_and_orthogonalize_factors(
        values=raw_mat, stock_betas=betas, ortho_mode="log", z_clip=10.0
    )

    for col in range(raw_mat.shape[1]):
        assert abs(np.corrcoef(z_lin[:, col], betas)[0, 1]) < 1e-12
        assert abs(np.corrcoef(z_log[:, col], log_betas)[0, 1]) < 1e-12

    # End-to-end parity: SelectionLogic == Oracle == DiscoveryEnv/AgentEvaluator
    cfg = TradingConfig()
    cfg.benchmark = "BMK"
    cfg.holding_period = 1
    cfg.min_basket_width = 4
    cfg.rank_max_width = 4
    cfg.factor_beta_ortho_mode = "log"
    cfg.enable_structural_beta_budget = False

    dates = pd.date_range("2024-07-01", periods=5, freq="B")
    cube_rows = []
    for d in dates:
        for i, t in enumerate(tickers):
            cube_rows.append(
                {
                    "Date": d,
                    "Ticker": t,
                    "f_collinear": float(f_collinear[i]),
                    "f_idio": float(f_idio[i]),
                }
            )
    active_cube = pd.DataFrame(cube_rows).set_index(["Date", "Ticker"])
    simple_ret_matrix = pd.DataFrame(
        0.001, index=dates, columns=tickers + [cfg.benchmark, "CASH"]
    )
    beta_matrix = pd.DataFrame(
        np.tile(betas, (len(dates), 1)), index=dates, columns=tickers
    )
    beta_matrix[cfg.benchmark] = 1.0
    macro_df = pd.DataFrame({"m1": np.zeros(len(dates))}, index=dates)

    # Action weights only f_collinear (+1, 0), offset=0, width=4, eq=1, tilt=1
    fixed_action = np.array([1.0, 0.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float32)

    ens_d0 = active_cube.xs(dates[0], level="Date")
    assert isinstance(ens_d0, pd.DataFrame)
    betas_d0 = beta_matrix.loc[dates[0]]
    assert isinstance(betas_d0, pd.Series)
    sel_logic, *_ = SelectionLogic.apply_action(
        ensemble=ens_d0,
        action=fixed_action,
        rank_max_offset_percentile=cfg.rank_max_offset_percentile,
        rank_max_width=cfg.rank_max_width,
        min_basket_width=cfg.min_basket_width,
        max_cash_pct=cfg.max_cash_pct,
        min_active_tilt=cfg.min_active_tilt,
        stock_betas=betas_d0,
        factor_beta_ortho_mode="log",
    )

    oracle = VectorizedGroupSleeveOracle(
        config=cfg,
        simple_ret_matrix=simple_ret_matrix,
        calendar=dates,
        beta_matrix=beta_matrix,
    )
    oracle_res = oracle.evaluate_group_by_date(
        ensemble=ens_d0, actions=fixed_action[None, :], date=dates[0]
    )
    assert oracle_res.candidates[0].selected_tickers == sel_logic

    class _FixedAgent:
        def eval(self):
            return self

        def train(self):
            return self

        def get_deterministic_action(self, obs_tensor):
            return torch.tensor(fixed_action, dtype=torch.float32).unsqueeze(0)

    eval_env = make_eval_env(
        feature_cube=active_cube,
        simple_ret_matrix=simple_ret_matrix,
        calendar=dates,
        macro_df=macro_df,
        config=cfg,
        beta_matrix=beta_matrix,
    )
    blotter = AgentEvaluator.evaluate(_FixedAgent(), eval_env, detailed_log=True)[
        "blotter"
    ]
    assert list(blotter[0]["tickers"]) == sel_logic
