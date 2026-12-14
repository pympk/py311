"""
tests/test_grpo_oracle.py

Hermetic Unit Test Suite for VectorizedGroupSleeveOracle.
Proves exact bit-level mathematical parity between VectorizedGroupSleeveOracle,
MTMPortfolioEngine.calculate_sleeve_simple_ret, and QuantUtils math kernels.
Validates GRPO statistical invariants: mean-zero advantages, unit variance,
monotonicity, dynamic benchmark binding, and PyTorch tensor interoperability.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from core.accounting import MTMPortfolioEngine
from core.logic import SelectionLogic
from core.oracle import VectorizedGroupSleeveOracle, GroupEvaluationResult
from core.quant import QuantUtils
from core.settings import TradingConfig


@pytest.fixture
def dynamic_test_setup():
    """Generates synthetic multi-asset environment adhering to dynamic TradingConfig."""
    config = TradingConfig()
    config.benchmark = "SPY"
    config.holding_period = 5
    config.slippage_rate = 0.0005
    config.rank_max_offset_percentile = 1.0
    config.rank_max_width = 5
    config.min_basket_width = 1
    config.max_cash_pct = 0.0
    config.min_active_tilt = 0.20
    config.upside_alpha_mult = 1.28
    config.loss_aversion_penalty = 2.0

    tickers = [
        "AAPL",
        "MSFT",
        "GOOGL",
        "AMZN",
        "NVDA",
        "META",
        "TSLA",
        "JPM",
        "UNH",
        "V",
    ]
    feature_names = [f"f_{i}" for i in range(12)]

    rng = np.random.default_rng(42)
    # 1. Cross-sectional ensemble at date T
    ensemble = pd.DataFrame(
        rng.standard_normal((len(tickers), len(feature_names))),
        index=tickers,
        columns=feature_names,
    )

    # 2. Forward stock and benchmark returns over H consecutive sessions
    h = config.holding_period
    dates = pd.date_range("2024-01-10", periods=h, freq="B")
    stock_ret_data = rng.normal(loc=0.0005, scale=0.015, size=(h, len(tickers)))
    forward_stock_rets = pd.DataFrame(stock_ret_data, index=dates, columns=tickers)

    bm_ret_data = rng.normal(loc=0.0003, scale=0.010, size=h)
    forward_bm_rets = pd.Series(bm_ret_data, index=dates, name=config.benchmark)

    # 3. Actions batch (G=4, K+4 = 16 dims)
    g = 4
    action_dim = len(feature_names) + 4
    actions = rng.uniform(-1.0, 1.0, size=(g, action_dim))

    stock_betas = pd.Series(
        [1.15, 1.05, 1.10, 1.25, 1.85, 1.55, 2.10, 0.95, 0.70, 0.90],
        index=tickers,
    )

    return {
        "config": config,
        "ensemble": ensemble,
        "forward_stock_rets": forward_stock_rets,
        "forward_bm_rets": forward_bm_rets,
        "stock_betas": stock_betas,
        "actions": actions,
        "tickers": tickers,
        "dates": dates,
    }


def test_exact_sleeve_return_parity(dynamic_test_setup):
    """Proves bit-level parity with MTMPortfolioEngine.calculate_sleeve_simple_ret."""
    cfg = dynamic_test_setup["config"]
    ensemble = dynamic_test_setup["ensemble"]
    f_stocks = dynamic_test_setup["forward_stock_rets"]
    f_bm = dynamic_test_setup["forward_bm_rets"]
    actions = dynamic_test_setup["actions"]

    oracle = VectorizedGroupSleeveOracle(config=cfg)
    result = oracle.evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=f_stocks,
        forward_bm_rets=f_bm,
    )

    assert result.group_size == len(actions)
    assert result.holding_period == cfg.holding_period

    for g_idx, cand in enumerate(result.candidates):
        # Decode expected basket
        expected_selected, _, _, _, _, _, _, _ = SelectionLogic.apply_action(
            ensemble=ensemble,
            action=actions[g_idx],
            rank_max_offset_percentile=cfg.rank_max_offset_percentile,
            rank_max_width=cfg.rank_max_width,
            min_basket_width=cfg.min_basket_width,
            max_cash_pct=cfg.max_cash_pct,
            min_active_tilt=cfg.min_active_tilt,
        )
        assert cand.selected_tickers == expected_selected

        # Verify daily returns against MTMPortfolioEngine.calculate_sleeve_simple_ret
        for k in range(cfg.holding_period):
            stock_slice = f_stocks.iloc[k]
            expected_ret = MTMPortfolioEngine.calculate_sleeve_simple_ret(
                expected_selected, stock_slice
            )
            np.testing.assert_allclose(
                cand.daily_stock_rets[k],
                expected_ret,
                atol=1e-12,
                err_msg=f"Discrepancy at candidate {g_idx}, holding day {k}",
            )


def test_portfolio_weighting_and_downside_penalty_parity(dynamic_test_setup):
    """Validates end-to-end parity: tri-asset weighting, Jensen beta neutralization,
    turnover slippage, shaped alpha, basket-beta hinge penalty, and scalar reward.
    """
    cfg = dynamic_test_setup["config"]
    ensemble = dynamic_test_setup["ensemble"]
    f_stocks = dynamic_test_setup["forward_stock_rets"]
    f_bm = dynamic_test_setup["forward_bm_rets"]
    stock_betas = dynamic_test_setup["stock_betas"]
    actions = dynamic_test_setup["actions"]

    oracle = VectorizedGroupSleeveOracle(config=cfg)
    result = oracle.evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=f_stocks,
        forward_bm_rets=f_bm,
        stock_betas=stock_betas,
    )

    for cand in result.candidates:
        w_active = cand.weight_active
        w_bm = cand.weight_benchmark
        w_cash = cand.weight_cash
        if len(cand.selected_tickers) > 0:
            exp_basket_b = float(stock_betas.loc[cand.selected_tickers].mean())
            exp_wa, exp_wb, exp_wc, _ = QuantUtils.calculate_beta_budgeted_weights(
                basket_beta=exp_basket_b,
                equity_exposure=cand.equity_exposure,
                active_tilt=cand.active_tilt,
                corridor_low=cfg.beta_corridor_low,
                corridor_high=cfg.beta_corridor_high,
                min_active_tilt=cfg.min_active_tilt,
                enable_budget=cfg.enable_structural_beta_budget,
            )
            assert w_active == pytest.approx(exp_wa, abs=1e-12)
            assert w_bm == pytest.approx(exp_wb, abs=1e-12)
            assert w_cash == pytest.approx(exp_wc, abs=1e-12)

        # Gross exposure must equal 1.0 (Zero cash hoarding)
        np.testing.assert_allclose(w_active + w_bm + w_cash, 1.0, atol=1e-8)
        assert w_active >= (cfg.min_active_tilt - 1e-6)

        expected_basket_beta = (
            float(stock_betas.loc[cand.selected_tickers].mean())
            if len(cand.selected_tickers) > 0
            else 1.0
        )
        expected_cand_beta = (
            (w_active * expected_basket_beta) + (w_bm * 1.0)
            if len(cand.selected_tickers) > 0
            else 1.0
        )
        assert cand.basket_beta == pytest.approx(expected_basket_beta, abs=1e-12)
        assert cand.candidate_beta == pytest.approx(expected_cand_beta, abs=1e-12)

        expected_slippage = (
            (cfg.slippage_rate / cfg.holding_period) * w_active
            if len(cand.selected_tickers) > 0 and w_active > 0.0
            else 0.0
        )

        expected_alpha_days = []
        expected_penalized_days = []
        for k in range(cfg.holding_period):
            expected_gross, expected_net = (
                QuantUtils.calculate_tri_asset_portfolio_return(
                    gross_stock_ret=cand.daily_stock_rets[k],
                    bm_ret=f_bm.iloc[k],
                    cash_ret=0.0,
                    w_active=w_active,
                    w_benchmark=w_bm,
                    w_cash=w_cash,
                    slippage_loss=expected_slippage,
                )
            )
            expected_alpha = expected_net - (expected_cand_beta * f_bm.iloc[k])
            expected_penalized = QuantUtils.calculate_shaped_alpha_reward(
                alpha_ret=expected_alpha,
                upside_mult=cfg.upside_alpha_mult,
                loss_penalty=cfg.loss_aversion_penalty,
            )
            expected_alpha_days.append(expected_alpha)
            expected_penalized_days.append(expected_penalized)

            np.testing.assert_allclose(
                cand.daily_gross_rets[k], expected_gross, atol=1e-12
            )
            np.testing.assert_allclose(cand.daily_net_rets[k], expected_net, atol=1e-12)
            np.testing.assert_allclose(
                cand.daily_alpha_rets[k], expected_alpha, atol=1e-12
            )
            np.testing.assert_allclose(
                cand.daily_penalized_alpha_rets[k], expected_penalized, atol=1e-12
            )

        expected_mean_alpha = float(np.mean(expected_alpha_days))
        expected_mean_penalized = float(np.mean(expected_penalized_days))
        if cfg.beta_penalty_lambda > 0.0:
            if abs(getattr(cfg, "beta_penalty_power", 1.0) - 2.0) < 1e-6:
                expected_beta_penalty = QuantUtils.calculate_quadratic_hinge_penalty(
                    beta=expected_basket_beta,
                    corridor_low=cfg.beta_corridor_low,
                    corridor_high=cfg.beta_corridor_high,
                    penalty_lambda=cfg.beta_penalty_lambda,
                )
            else:
                expected_beta_penalty = QuantUtils.calculate_linear_hinge_penalty(
                    beta=expected_basket_beta,
                    corridor_low=cfg.beta_corridor_low,
                    corridor_high=cfg.beta_corridor_high,
                    penalty_lambda=cfg.beta_penalty_lambda,
                )
        else:
            expected_beta_penalty = 0.0
        expected_reward = expected_mean_penalized - expected_beta_penalty

        assert cand.mean_daily_alpha == pytest.approx(expected_mean_alpha, abs=1e-12)
        assert cand.mean_daily_penalized_alpha == pytest.approx(
            expected_mean_penalized, abs=1e-12
        )
        assert cand.beta_penalty == pytest.approx(expected_beta_penalty, abs=1e-12)
        assert cand.reward == pytest.approx(expected_reward, abs=1e-12)


def test_grpo_advantage_statistical_invariants(dynamic_test_setup):
    """Validates self-referential group statistical properties: Zero-Mean & Unit-Variance."""
    cfg = dynamic_test_setup["config"]
    ensemble = dynamic_test_setup["ensemble"]
    f_stocks = dynamic_test_setup["forward_stock_rets"]
    f_bm = dynamic_test_setup["forward_bm_rets"]

    # 16 distinct actions for rich distribution
    rng = np.random.default_rng(123)
    actions = rng.uniform(-1.0, 1.0, size=(16, ensemble.shape[1] + 4))

    oracle = VectorizedGroupSleeveOracle(config=cfg)
    result = oracle.evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=f_stocks,
        forward_bm_rets=f_bm,
    )

    advantages = result.advantages
    assert len(advantages) == 16

    # 1. Group mean must be 0.0
    np.testing.assert_allclose(np.mean(advantages), 0.0, atol=1e-7)

    # 2. Group standard deviation must be 1.0
    np.testing.assert_allclose(np.std(advantages), 1.0, atol=1e-7)

    # 3. Monotonicity: Higher reward strictly yields higher advantage
    for i in range(len(result.rewards)):
        for j in range(len(result.rewards)):
            if result.rewards[i] > result.rewards[j]:
                assert advantages[i] > advantages[j]


def test_grpo_identical_actions_zero_advantage(dynamic_test_setup):
    """Tests zero-variance edge case: Identical actions yield zero advantages."""
    cfg = dynamic_test_setup["config"]
    ensemble = dynamic_test_setup["ensemble"]
    f_stocks = dynamic_test_setup["forward_stock_rets"]
    f_bm = dynamic_test_setup["forward_bm_rets"]

    base_action = np.ones(ensemble.shape[1] + 4) * 0.5
    actions = np.tile(base_action, (6, 1))

    oracle = VectorizedGroupSleeveOracle(config=cfg)
    result = oracle.evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=f_stocks,
        forward_bm_rets=f_bm,
    )

    np.testing.assert_allclose(result.group_std, 0.0, atol=1e-8)
    np.testing.assert_allclose(result.advantages, np.zeros(6), atol=1e-8)


def test_dynamic_config_invariants(dynamic_test_setup):
    """Proves dynamic configuration adaptation with non-default holding period and benchmark."""
    cfg = dynamic_test_setup["config"]
    cfg.benchmark = "QQQ"
    cfg.holding_period = 3

    ensemble = dynamic_test_setup["ensemble"]
    dates = pd.date_range("2024-02-01", periods=3, freq="B")
    rng = np.random.default_rng(999)

    f_stocks = pd.DataFrame(
        rng.normal(0.001, 0.01, size=(3, len(dynamic_test_setup["tickers"]))),
        index=dates,
        columns=dynamic_test_setup["tickers"],
    )
    f_bm = pd.Series(rng.normal(0.0005, 0.008, size=3), index=dates, name=cfg.benchmark)
    actions = dynamic_test_setup["actions"][:3]

    oracle = VectorizedGroupSleeveOracle(config=cfg)
    result = oracle.evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=f_stocks,
        forward_bm_rets=f_bm,
    )

    assert result.benchmark == "QQQ"
    assert result.holding_period == 3
    assert len(result.candidates[0].daily_stock_rets) == 3


def test_torch_tensor_interoperability(dynamic_test_setup):
    """Proves PyTorch tensor input/output compatibility and gradient flow safety."""
    cfg = dynamic_test_setup["config"]
    ensemble = dynamic_test_setup["ensemble"]
    f_stocks = dynamic_test_setup["forward_stock_rets"]
    f_bm = dynamic_test_setup["forward_bm_rets"]
    actions_np = dynamic_test_setup["actions"]
    actions_torch = torch.tensor(actions_np, dtype=torch.float32)

    oracle = VectorizedGroupSleeveOracle(config=cfg)
    adv_from_torch = oracle.compute_group_advantages(
        ensemble=ensemble,
        actions=actions_torch,
        forward_stock_rets=f_stocks,
        forward_bm_rets=f_bm,
    )

    adv_from_np = oracle.compute_group_advantages(
        ensemble=ensemble,
        actions=actions_np,
        forward_stock_rets=f_stocks,
        forward_bm_rets=f_bm,
    )

    assert isinstance(adv_from_torch, torch.Tensor)
    assert isinstance(adv_from_np, np.ndarray)
    np.testing.assert_allclose(adv_from_torch.cpu().numpy(), adv_from_np, atol=1e-6)


def test_linear_hinge_barrier_penalty_exact_values():
    """Proves exact barrier penalty calculation for inside, upper breach, and lower breach beta values."""
    config = TradingConfig()
    config.beta_penalty_lambda = 0.020
    config.beta_corridor_low = 0.90
    config.beta_corridor_high = 1.25

    pen_inside = QuantUtils.calculate_linear_hinge_penalty(
        beta=1.00,
        corridor_low=config.beta_corridor_low,
        corridor_high=config.beta_corridor_high,
        penalty_lambda=config.beta_penalty_lambda,
    )
    assert pen_inside == pytest.approx(0.0, abs=1e-12)

    pen_upper = QuantUtils.calculate_linear_hinge_penalty(
        beta=1.45,
        corridor_low=config.beta_corridor_low,
        corridor_high=config.beta_corridor_high,
        penalty_lambda=config.beta_penalty_lambda,
    )
    assert pen_upper == pytest.approx(0.0040, abs=1e-12)

    pen_lower = QuantUtils.calculate_linear_hinge_penalty(
        beta=0.70,
        corridor_low=config.beta_corridor_low,
        corridor_high=config.beta_corridor_high,
        penalty_lambda=config.beta_penalty_lambda,
    )
    assert pen_lower == pytest.approx(0.0040, abs=1e-12)


def test_grpo_beta_barrier_penalizes_high_beta_lottery():
    """Proves high-beta portfolios receive a competitive disadvantage in the GRPO tournament."""
    cfg = TradingConfig()
    cfg.holding_period = 3
    cfg.slippage_rate = 0.0
    cfg.upside_alpha_mult = 1.0
    cfg.loss_aversion_penalty = 0.0
    cfg.min_basket_width = 1
    cfg.rank_max_width = 1
    cfg.beta_penalty_lambda = 0.020
    cfg.beta_penalty_power = 1.0
    cfg.beta_corridor_low = 0.90
    cfg.beta_corridor_high = 1.25
    cfg.enable_structural_beta_budget = False

    ensemble = pd.DataFrame(
        {"f1": [1.0, -1.0]},
        index=["STABLE_ALPHA", "HIGH_BETA_LOTTERY"],
    )
    stock_betas = pd.Series({"STABLE_ALPHA": 1.05, "HIGH_BETA_LOTTERY": 1.75})

    dates = pd.date_range("2024-03-01", periods=3, freq="B")
    forward_bm = pd.Series([0.005, 0.005, 0.005], index=dates, name=cfg.benchmark)
    forward_stocks = pd.DataFrame(
        {
            "STABLE_ALPHA": [0.00625, 0.00625, 0.00625],  # 1.05 * 0.5% + 10 bps
            "HIGH_BETA_LOTTERY": [0.00975, 0.00975, 0.00975],  # 1.75 * 0.5% + 10 bps
        },
        index=dates,
    )

    actions = np.array(
        [
            [1.0, -1.0, -1.0, 1.0, 1.0],
            [-1.0, -1.0, -1.0, 1.0, 1.0],
        ]
    )

    oracle = VectorizedGroupSleeveOracle(config=cfg)
    res = oracle.evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=forward_stocks,
        forward_bm_rets=forward_bm,
        stock_betas=stock_betas,
    )

    cand_stable = res.candidates[0]
    cand_lottery = res.candidates[1]

    np.testing.assert_allclose(cand_stable.mean_daily_alpha, 0.0010, atol=1e-12)
    np.testing.assert_allclose(cand_lottery.mean_daily_alpha, 0.0010, atol=1e-12)

    assert cand_stable.beta_penalty == pytest.approx(0.0, abs=1e-12)
    assert cand_lottery.beta_penalty == pytest.approx(0.0100, abs=1e-12)
    assert cand_stable.reward == pytest.approx(0.0010, abs=1e-12)
    assert cand_lottery.reward == pytest.approx(-0.0090, abs=1e-12)

    np.testing.assert_allclose(np.sum(res.advantages), 0.0, atol=1e-12)
    assert cand_stable.advantage > 0.0
    assert cand_lottery.advantage < 0.0


def test_barrier_corridor_boundary_invariance():
    """Proves exact corridor boundaries (0.90 and 1.25) incur zero penalty."""
    for boundary in [0.90, 1.25]:
        pen = QuantUtils.calculate_linear_hinge_penalty(
            beta=boundary,
            corridor_low=0.90,
            corridor_high=1.25,
            penalty_lambda=0.020,
        )
        assert pen == 0.0


def test_cumulative_reward_metric_scales_barrier_penalty():
    """Proves cumulative reward metrics deduct H * beta_penalty to maintain horizon parity."""
    cfg = TradingConfig()
    cfg.holding_period = 5
    cfg.slippage_rate = 0.0
    cfg.min_basket_width = 1
    cfg.rank_max_width = 1
    cfg.beta_penalty_lambda = 0.020
    cfg.beta_penalty_power = 1.0
    cfg.beta_corridor_high = 1.25

    ensemble = pd.DataFrame({"f1": [1.0]}, index=["HIGH_BETA"])
    stock_betas = pd.Series({"HIGH_BETA": 1.45})
    dates = pd.date_range("2024-03-01", periods=5, freq="B")
    forward_bm = pd.Series(0.0, index=dates, name=cfg.benchmark)
    forward_stocks = pd.DataFrame({"HIGH_BETA": [0.0] * 5}, index=dates)
    actions = np.array([[1.0, -1.0, -1.0, 1.0, 1.0]])

    oracle = VectorizedGroupSleeveOracle(config=cfg, reward_metric="cumulative_excess")
    res = oracle.evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=forward_stocks,
        forward_bm_rets=forward_bm,
        stock_betas=stock_betas,
    )
    cand = res.candidates[0]
    expected_daily_pen = 0.020 * (1.45 - 1.25)
    assert cand.beta_penalty == pytest.approx(expected_daily_pen, abs=1e-12)
    assert cand.reward == pytest.approx(
        -(expected_daily_pen * cfg.holding_period), abs=1e-12
    )


def test_basket_beta_barrier_invariant_to_active_tilt():
    """Proves Gen 45 barrier penalizes basket_beta rather than candidate_beta,
    eliminating the active_tilt benchmark-hugging escape hatch.
    """
    cfg = TradingConfig()
    cfg.holding_period = 3
    cfg.slippage_rate = 0.0
    cfg.min_basket_width = 1
    cfg.rank_max_width = 1
    cfg.min_active_tilt = 0.20
    cfg.beta_penalty_lambda = 0.002
    cfg.beta_penalty_power = 1.0
    cfg.beta_corridor_low = 0.90
    cfg.beta_corridor_high = 1.25
    cfg.enable_structural_beta_budget = False

    ensemble = pd.DataFrame({"f1": [1.0]}, index=["HIGH_BETA"])
    stock_betas = pd.Series({"HIGH_BETA": 1.65})
    dates = pd.date_range("2024-03-01", periods=3, freq="B")
    forward_bm = pd.Series([0.01, 0.01, 0.01], index=dates, name=cfg.benchmark)
    forward_stocks = pd.DataFrame({"HIGH_BETA": [0.0165, 0.0165, 0.0165]}, index=dates)

    # Candidate 0: active_tilt = 1.0; Candidate 1: active_tilt = 0.20 (min_active_tilt)
    actions = np.array(
        [
            [1.0, -1.0, -1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0, 1.0, -1.0],
        ]
    )

    res = VectorizedGroupSleeveOracle(config=cfg).evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=forward_stocks,
        forward_bm_rets=forward_bm,
        stock_betas=stock_betas,
    )
    cand_full, cand_min = res.candidates[0], res.candidates[1]

    expected_penalty = 0.002 * (1.65 - 1.25)
    assert cand_full.basket_beta == pytest.approx(1.65, abs=1e-12)
    assert cand_min.basket_beta == pytest.approx(1.65, abs=1e-12)
    assert cand_full.candidate_beta == pytest.approx(1.65, abs=1e-12)
    assert cand_min.candidate_beta == pytest.approx(1.0 + 0.20 * 0.65, abs=1e-12)
    assert cand_full.beta_penalty == pytest.approx(expected_penalty, abs=1e-12)
    assert cand_min.beta_penalty == pytest.approx(expected_penalty, abs=1e-12)


def test_quant_utils_beta_budgeted_weights_math():
    """Verifies all four regimes of QuantUtils.calculate_beta_budgeted_weights."""
    # 1. Upper breach capped to exact corridor ceiling
    wa, wb, wc, wmax = QuantUtils.calculate_beta_budgeted_weights(
        basket_beta=2.00,
        equity_exposure=1.0,
        active_tilt=0.80,
        corridor_low=0.90,
        corridor_high=1.25,
        min_active_tilt=0.20,
        enable_budget=True,
    )
    assert wmax == pytest.approx(0.25, abs=1e-12)
    assert wa == pytest.approx(0.25, abs=1e-12)
    assert wb == pytest.approx(0.75, abs=1e-12)
    assert wc == pytest.approx(0.0, abs=1e-12)
    assert (wa * 2.00 + wb * 1.0) == pytest.approx(1.25, abs=1e-12)

    # 2. Extreme upper breach floored at min_active_tilt
    wa2, wb2, wc2, wmax2 = QuantUtils.calculate_beta_budgeted_weights(
        basket_beta=2.50,
        equity_exposure=1.0,
        active_tilt=0.90,
        corridor_low=0.90,
        corridor_high=1.25,
        min_active_tilt=0.20,
        enable_budget=True,
    )
    assert wmax2 == pytest.approx(0.20, abs=1e-12)
    assert wa2 == pytest.approx(0.20, abs=1e-12)
    assert wb2 == pytest.approx(0.80, abs=1e-12)
    assert wc2 == pytest.approx(0.0, abs=1e-12)

    # 3. Lower breach capped to exact corridor floor
    wa3, wb3, wc3, wmax3 = QuantUtils.calculate_beta_budgeted_weights(
        basket_beta=0.75,
        equity_exposure=1.0,
        active_tilt=0.85,
        corridor_low=0.90,
        corridor_high=1.25,
        min_active_tilt=0.20,
        enable_budget=True,
    )
    assert wmax3 == pytest.approx(0.40, abs=1e-12)
    assert wa3 == pytest.approx(0.40, abs=1e-12)
    assert wb3 == pytest.approx(0.60, abs=1e-12)
    assert (wa3 * 0.75 + wb3 * 1.0) == pytest.approx(0.90, abs=1e-12)

    # 4. Inside corridor & disabled toggle
    wa4, wb4, _, wmax4 = QuantUtils.calculate_beta_budgeted_weights(
        basket_beta=1.10,
        equity_exposure=1.0,
        active_tilt=0.65,
        enable_budget=True,
    )
    assert wmax4 == pytest.approx(1.0, abs=1e-12)
    assert wa4 == pytest.approx(0.65, abs=1e-12)
    assert wb4 == pytest.approx(0.35, abs=1e-12)

    wa5, wb5, _, wmax5 = QuantUtils.calculate_beta_budgeted_weights(
        basket_beta=2.50,
        equity_exposure=1.0,
        active_tilt=0.65,
        enable_budget=False,
    )
    assert wmax5 == pytest.approx(1.0, abs=1e-12)
    assert wa5 == pytest.approx(0.65, abs=1e-12)
    assert wb5 == pytest.approx(0.35, abs=1e-12)


def test_oracle_and_mtm_engine_structural_beta_budget_parity():
    """Proves bit-for-bit parity (atol=1e-12) across VectorizedGroupSleeveOracle,
    MTMPortfolioEngine, DiscoveryEnv, RLVRGymEnv, and AgentEvaluator under
    enable_structural_beta_budget=True.
    """
    from rl_discovery.adapter import make_eval_env
    from rl_discovery.environment import DiscoveryEnv
    from rl_discovery.validator import AgentEvaluator

    cfg = TradingConfig()
    cfg.benchmark = "SPY"
    cfg.holding_period = 1
    cfg.slippage_rate = 0.0010
    cfg.min_basket_width = 1
    cfg.rank_max_width = 1
    cfg.min_active_tilt = 0.20
    cfg.max_cash_pct = 0.0
    cfg.beta_corridor_low = 0.90
    cfg.beta_corridor_high = 1.25
    cfg.enable_structural_beta_budget = True

    tickers = ["HIGH_BETA", "LOW_BETA", cfg.benchmark]
    dates = pd.date_range("2024-06-03", periods=6, freq="B")
    feature_cols = ["f1", "f2"]
    cube_rows = []
    for d in dates:
        for t in tickers:
            val = 2.0 if t == "HIGH_BETA" else (-2.0 if t == "LOW_BETA" else 0.0)
            cube_rows.append({"Date": d, "Ticker": t, "f1": val, "f2": 0.0})
    feature_cube = pd.DataFrame(cube_rows).set_index(["Date", "Ticker"])

    simple_ret_matrix = pd.DataFrame(
        {
            "HIGH_BETA": [0.020, 0.030, -0.015, 0.010, 0.005, 0.0],
            "LOW_BETA": [0.005, 0.004, 0.002, 0.001, 0.002, 0.0],
            cfg.benchmark: [0.010, 0.010, -0.005, 0.004, 0.002, 0.0],
            "CASH": [0.0] * 6,
        },
        index=dates,
    )
    beta_matrix = pd.DataFrame(
        {
            "HIGH_BETA": [2.00] * 6,
            "LOW_BETA": [0.75] * 6,
            cfg.benchmark: [1.00] * 6,
        },
        index=dates,
    )
    macro_df = pd.DataFrame({"m1": np.zeros(len(dates))}, index=dates)

    # Action: select rank 0 ("HIGH_BETA") with eq_exp=1.0, active_tilt=1.0
    fixed_action = np.array([1.0, 0.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float32)

    # 1. Oracle evaluation at d0 (covers holding day d1)
    oracle = VectorizedGroupSleeveOracle(
        config=cfg,
        simple_ret_matrix=simple_ret_matrix,
        calendar=dates,
        beta_matrix=beta_matrix,
    )
    ensemble_d0 = feature_cube.xs(dates[0], level="Date").drop(index=[cfg.benchmark])
    assert isinstance(ensemble_d0, pd.DataFrame)
    oracle_res = oracle.evaluate_group_by_date(
        ensemble=ensemble_d0,
        actions=fixed_action[None, :],
        date=dates[0],
    )
    cand = oracle_res.candidates[0]
    assert cand.selected_tickers == ["HIGH_BETA"]
    assert cand.basket_beta == pytest.approx(2.00, abs=1e-12)
    assert cand.weight_active == pytest.approx(0.25, abs=1e-12)
    assert cand.weight_benchmark == pytest.approx(0.75, abs=1e-12)
    assert cand.candidate_beta == pytest.approx(1.25, abs=1e-12)

    # 2. Direct MTMPortfolioEngine parity on d1 (after d0 decision enters active_sleeves)
    bm_rets_arr = simple_ret_matrix[cfg.benchmark].to_numpy(dtype=float)
    engine = MTMPortfolioEngine(config=cfg)
    engine.step(
        selected_tickers=["HIGH_BETA"],
        equity_exposure=1.0,
        active_tilt=1.0,
        stock_simple_rets=simple_ret_matrix.loc[dates[0]],
        bm_daily_simple_ret=float(bm_rets_arr[0]),
        stock_betas=beta_matrix.loc[dates[0]],
    )
    mtm_d1 = engine.step(
        selected_tickers=["HIGH_BETA"],
        equity_exposure=1.0,
        active_tilt=1.0,
        stock_simple_rets=simple_ret_matrix.loc[dates[1]],
        bm_daily_simple_ret=float(bm_rets_arr[1]),
        stock_betas=beta_matrix.loc[dates[1]],
    )
    assert mtm_d1.weight_active == pytest.approx(cand.weight_active, abs=1e-12)
    assert mtm_d1.weight_benchmark == pytest.approx(cand.weight_benchmark, abs=1e-12)
    assert mtm_d1.weight_cash == pytest.approx(cand.weight_cash, abs=1e-12)
    assert mtm_d1.basket_beta == pytest.approx(cand.basket_beta, abs=1e-12)
    assert mtm_d1.candidate_beta == pytest.approx(cand.candidate_beta, abs=1e-12)
    assert mtm_d1.net_daily_simple_ret == pytest.approx(
        cand.daily_net_rets[0], abs=1e-12
    )

    # 3. DiscoveryEnv -> RLVRGymEnv -> AgentEvaluator parity (drop SPY from active cube)
    active_cube = feature_cube.drop(index=cfg.benchmark, level="Ticker")
    eval_env = make_eval_env(
        feature_cube=active_cube,
        simple_ret_matrix=simple_ret_matrix,
        calendar=dates,
        macro_df=macro_df,
        config=cfg,
        beta_matrix=beta_matrix,
    )

    class _FixedPolicyAgent:
        def eval(self):
            return self

        def train(self):
            return self

        def get_deterministic_action(self, obs_tensor):
            return torch.tensor(fixed_action, dtype=torch.float32).unsqueeze(0)

    eval_out = AgentEvaluator.evaluate(_FixedPolicyAgent(), eval_env, detailed_log=True)
    row_d1 = eval_out["blotter"][1]
    assert row_d1["weight_active"] == pytest.approx(cand.weight_active, abs=1e-12)
    assert row_d1["weight_benchmark"] == pytest.approx(cand.weight_benchmark, abs=1e-12)
    assert row_d1["weight_cash"] == pytest.approx(cand.weight_cash, abs=1e-12)
    assert row_d1["basket_beta"] == pytest.approx(cand.basket_beta, abs=1e-12)
    assert row_d1["candidate_beta"] == pytest.approx(cand.candidate_beta, abs=1e-12)
    assert row_d1["net_daily_simple_ret"] == pytest.approx(
        cand.daily_net_rets[0], abs=1e-12
    )


def test_quadratic_hinge_barrier_penalty_exact_values():
    """Proves exact L2 quadratic barrier values inside, at boundary, and in upper/lower tails."""
    config = TradingConfig()
    config.beta_penalty_power = 2.0
    config.beta_penalty_lambda = 0.0030

    for beta_in in (0.90, 1.05, 1.25):
        assert QuantUtils.calculate_quadratic_hinge_penalty(
            beta=beta_in,
            corridor_low=config.beta_corridor_low,
            corridor_high=config.beta_corridor_high,
            penalty_lambda=config.beta_penalty_lambda,
        ) == pytest.approx(0.0, abs=1e-12)

    pen_upper = QuantUtils.calculate_quadratic_hinge_penalty(
        beta=1.45,
        corridor_low=config.beta_corridor_low,
        corridor_high=config.beta_corridor_high,
        penalty_lambda=config.beta_penalty_lambda,
    )
    assert pen_upper == pytest.approx(0.0030 * (0.20**2), abs=1e-12)

    pen_lower = QuantUtils.calculate_quadratic_hinge_penalty(
        beta=0.70,
        corridor_low=config.beta_corridor_low,
        corridor_high=config.beta_corridor_high,
        penalty_lambda=config.beta_penalty_lambda,
    )
    assert pen_lower == pytest.approx(0.0030 * (0.20**2), abs=1e-12)

    pen_tail = QuantUtils.calculate_quadratic_hinge_penalty(
        beta=2.25,
        corridor_low=config.beta_corridor_low,
        corridor_high=config.beta_corridor_high,
        penalty_lambda=config.beta_penalty_lambda,
    )
    assert pen_tail == pytest.approx(0.0030, abs=1e-12)


def test_grpo_quadratic_beta_barrier_tournament_and_cumulative_scaling():
    """Proves L2 oracle barrier pricing and H-scaling on cumulative modes."""
    cfg = TradingConfig()
    cfg.holding_period = 5
    cfg.slippage_rate = 0.0
    cfg.upside_alpha_mult = 1.0
    cfg.loss_aversion_penalty = 0.0
    cfg.min_basket_width = 1
    cfg.rank_max_width = 1
    cfg.beta_penalty_power = 2.0
    cfg.beta_penalty_lambda = 0.0030
    cfg.factor_beta_ortho_mode = "none"
    cfg.enable_structural_beta_budget = False

    ensemble = pd.DataFrame({"f1": [1.0, -1.0]}, index=["CORE", "TAIL_BETA"])
    stock_betas = pd.Series({"CORE": 1.15, "TAIL_BETA": 1.75})
    dates = pd.date_range("2024-03-01", periods=cfg.holding_period, freq="B")
    forward_bm = pd.Series(0.0, index=dates, name=cfg.benchmark)
    forward_stocks = pd.DataFrame(
        {"CORE": [0.0] * cfg.holding_period, "TAIL_BETA": [0.0] * cfg.holding_period},
        index=dates,
    )
    actions = np.array(
        [
            [1.0, -1.0, -1.0, 1.0, 1.0],
            [-1.0, -1.0, -1.0, 1.0, 1.0],
        ]
    )

    res_mean = VectorizedGroupSleeveOracle(
        config=cfg, reward_metric="mean_penalized_alpha"
    ).evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=forward_stocks,
        forward_bm_rets=forward_bm,
        stock_betas=stock_betas,
    )
    expected_daily_pen = 0.0030 * ((1.75 - 1.25) ** 2)
    assert res_mean.candidates[0].beta_penalty == pytest.approx(0.0, abs=1e-12)
    assert res_mean.candidates[1].beta_penalty == pytest.approx(
        expected_daily_pen, abs=1e-12
    )
    assert res_mean.candidates[1].reward == pytest.approx(
        -expected_daily_pen, abs=1e-12
    )
    np.testing.assert_allclose(np.sum(res_mean.advantages), 0.0, atol=1e-12)

    res_cum = VectorizedGroupSleeveOracle(
        config=cfg, reward_metric="cumulative_excess"
    ).evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=forward_stocks,
        forward_bm_rets=forward_bm,
        stock_betas=stock_betas,
    )
    assert res_cum.candidates[1].reward == pytest.approx(
        -(expected_daily_pen * cfg.holding_period), abs=1e-12
    )


def test_oracle_factor_beta_orthogonalization_parity(dynamic_test_setup):
    """Proves VectorizedGroupSleeveOracle and SelectionLogic.apply_action match identically
    when Gen 52 cross-sectional beta orthogonalization ('log' and 'linear') is active.
    """
    cfg = dynamic_test_setup["config"]
    ensemble = dynamic_test_setup["ensemble"]
    f_stocks = dynamic_test_setup["forward_stock_rets"]
    f_bm = dynamic_test_setup["forward_bm_rets"]
    stock_betas = dynamic_test_setup["stock_betas"]
    actions = dynamic_test_setup["actions"]

    for mode in ("linear", "log"):
        cfg.factor_beta_ortho_mode = mode
        oracle = VectorizedGroupSleeveOracle(config=cfg)
        result = oracle.evaluate_group(
            ensemble=ensemble,
            actions=actions,
            forward_stock_rets=f_stocks,
            forward_bm_rets=f_bm,
            stock_betas=stock_betas,
        )
        for g_idx, cand in enumerate(result.candidates):
            expected_selected, *_ = SelectionLogic.apply_action(
                ensemble=ensemble,
                action=actions[g_idx],
                rank_max_offset_percentile=cfg.rank_max_offset_percentile,
                rank_max_width=cfg.rank_max_width,
                min_basket_width=cfg.min_basket_width,
                max_cash_pct=cfg.max_cash_pct,
                min_active_tilt=cfg.min_active_tilt,
                stock_betas=stock_betas,
                factor_beta_ortho_mode=mode,
            )
            assert cand.selected_tickers == expected_selected


def test_oracle_and_mtm_all_nan_sleeve_fallback_parity():
    """Proves P2-002 parity: all-NaN active sleeve falls back to bm_daily_simple_ret
    in both VectorizedGroupSleeveOracle and MTMPortfolioEngine.step."""
    cfg = TradingConfig()
    cfg.benchmark = "SPY"
    cfg.holding_period = 1
    cfg.slippage_rate = 0.0
    cfg.min_basket_width = 1
    cfg.rank_max_width = 1
    cfg.min_active_tilt = 0.20

    dates = pd.date_range("2024-05-01", periods=3, freq="B")
    ensemble = pd.DataFrame({"f1": [2.0, -2.0]}, index=["HALTED", "ACTIVE"])
    simple_ret_matrix = pd.DataFrame(
        {
            "HALTED": [np.nan, np.nan, np.nan],
            "ACTIVE": [0.01, 0.01, 0.01],
            cfg.benchmark: [0.008, -0.012, 0.005],
            "CASH": [0.0, 0.0, 0.0],
        },
        index=dates,
    )
    bm_rets_arr = simple_ret_matrix[cfg.benchmark].to_numpy(dtype=float)
    action = np.array([1.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float32)

    oracle = VectorizedGroupSleeveOracle(
        config=cfg, simple_ret_matrix=simple_ret_matrix, calendar=dates
    )
    oracle_res = oracle.evaluate_group_by_date(
        ensemble=ensemble, actions=action[None, :], date=dates[0]
    )
    cand = oracle_res.candidates[0]
    assert cand.selected_tickers == ["HALTED"]
    assert cand.daily_stock_rets[0] == pytest.approx(float(bm_rets_arr[1]), abs=1e-12)
    assert cand.daily_net_rets[0] == pytest.approx(float(bm_rets_arr[1]), abs=1e-12)

    engine = MTMPortfolioEngine(config=cfg)
    r0 = engine.step(
        selected_tickers=["HALTED"],
        equity_exposure=1.0,
        active_tilt=1.0,
        stock_simple_rets=simple_ret_matrix.loc[dates[0]],
        bm_daily_simple_ret=float(bm_rets_arr[0]),
    )
    # P2-001 Day 0 invariant: no active holdings yet
    assert r0.weight_active == pytest.approx(0.0, abs=1e-12)
    assert r0.weight_benchmark == pytest.approx(1.0, abs=1e-12)

    r1 = engine.step(
        selected_tickers=["HALTED"],
        equity_exposure=1.0,
        active_tilt=1.0,
        stock_simple_rets=simple_ret_matrix.loc[dates[1]],
        bm_daily_simple_ret=float(bm_rets_arr[1]),
    )
    assert r1.gross_stock_daily_simple_ret == pytest.approx(
        cand.daily_stock_rets[0], abs=1e-12
    )
    assert r1.net_daily_simple_ret == pytest.approx(cand.daily_net_rets[0], abs=1e-12)
