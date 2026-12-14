# In tests/test_mtm_invariants.py
import numpy as np
import pandas as pd
import pytest
from core.accounting import MTMPortfolioEngine
from core.settings import TradingConfig


def test_tripwire_t_plus_one_execution_lag():
    """TRIPWIRE: If stock doubles on Day 0 -> Day 1, portfolio CANNOT earn it on Day 0."""
    config = TradingConfig(holding_period=5, slippage_rate=0.0)
    engine = MTMPortfolioEngine(config)

    # Day 0 -> Day 1: AAPL spikes +100%, SPY is flat (0.0)
    day0_rets = {"AAPL": 1.00, "SPY": 0.0, "CASH": 0.0}
    # Day 1 -> Day 2: AAPL flat (0.0), SPY flat (0.0)
    day1_rets = {"AAPL": 0.00, "SPY": 0.0, "CASH": 0.0}

    # Step 0: Agent at T_0 selects AAPL
    res0 = engine.step(
        selected_tickers=["AAPL"],
        equity_exposure=1.0,
        active_tilt=1.0,
        stock_simple_rets=day0_rets,
        bm_daily_simple_ret=0.0,
    )

    # INVARIANT 1: Day 0 return MUST be 0.0 (Benchmark), NOT 1.0!
    assert res0.gross_stock_daily_simple_ret == pytest.approx(0.0), (
        f"CRITICAL LOOKAHEAD REGRESSION: Day 0 earned {res0.gross_stock_daily_simple_ret} "
        f"instead of 0.0! Order executed at T+0 instead of T+1."
    )
    assert res0.alpha_daily_simple_ret == pytest.approx(0.0)

    # Step 1: Holding Day 1 (T_1 -> T_2)
    res1 = engine.step(
        selected_tickers=["AAPL"],
        equity_exposure=1.0,
        active_tilt=1.0,
        stock_simple_rets=day1_rets,
        bm_daily_simple_ret=0.0,
    )

    # INVARIANT 2: On Day 1 -> Day 2, AAPL return was 0.0, active return must be 0.0
    assert res1.gross_stock_daily_simple_ret == pytest.approx(0.0)


def test_tripwire_constant_one_over_h_sleeve_allocation():
    """TRIPWIRE: A single active sleeve must have exactly 1/H weight, not 1.0."""
    H = 5
    config = TradingConfig(holding_period=H, slippage_rate=0.0)
    engine = MTMPortfolioEngine(config)

    # Day 0: Select stock XYZ
    engine.step(["XYZ"], 1.0, 1.0, {"XYZ": 0.0}, bm_daily_simple_ret=0.0)

    # Day 1: XYZ gains +10% over Day 1 -> Day 2. Benchmark is 0.0.
    # Portfolio gross return must be exactly (+10% / H) = +2.0%, NOT +10.0%!
    res1 = engine.step(["XYZ"], 1.0, 1.0, {"XYZ": 0.10}, bm_daily_simple_ret=0.0)

    expected_gross = 0.10 / H  # 0.02
    assert res1.gross_stock_daily_simple_ret == pytest.approx(
        expected_gross, rel=1e-4
    ), (
        f"CONCENTRATION REGRESSION: Single sleeve earned {res1.gross_stock_daily_simple_ret} "
        f"instead of {expected_gross} (1/{H} partition)."
    )


from core.oracle import VectorizedGroupSleeveOracle


def test_tripwire_group_advantage_zero_sum_parity():
    """
    TRIPWIRE (Quant-GRPO): Non-parametric tournament advantages must satisfy strict
    zero-sum parity relative to date T peer realizations:
        sum_{g=1}^G A_{T, g} == 0.0
    Permanently replaces temporal value bootstrapping with hermetic cross-sectional competition.
    """
    H = 3
    config = TradingConfig(holding_period=H, slippage_rate=0.0)
    oracle = VectorizedGroupSleeveOracle(config=config)

    tickers = ["STOCK_A", "STOCK_B", "STOCK_C"]
    num_features = 4
    ensemble = pd.DataFrame(
        np.random.randn(len(tickers), num_features),
        index=tickers,
        columns=[f"F_{i}" for i in range(num_features)],
    )

    G = 8
    action_dim = num_features + 4
    actions = np.random.uniform(-1.0, 1.0, size=(G, action_dim))

    dates = pd.date_range("2024-01-01", periods=H, freq="B")
    forward_stocks = pd.DataFrame(
        np.random.randn(H, len(tickers)) * 0.01,
        index=dates,
        columns=tickers,
    )
    forward_bm = pd.Series([0.005] * H, index=dates)

    result = oracle.evaluate_group(
        ensemble=ensemble,
        actions=actions,
        forward_stock_rets=forward_stocks,
        forward_bm_rets=forward_bm,
    )

    assert result.group_size == G
    assert np.isclose(np.sum(result.advantages), 0.0, atol=1e-7), (
        f"QUANT-GRPO ZERO-SUM VIOLATION: Tournament advantages sum to {np.sum(result.advantages)} "
        f"instead of 0.0."
    )
