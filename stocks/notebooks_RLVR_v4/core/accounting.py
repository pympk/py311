from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Union
import numpy as np
import pandas as pd

from core.quant import QuantUtils
from core.settings import TradingConfig


@dataclass(frozen=True)
class MTMStepResult:
    """Standardized Mark-To-Market (MTM) Portfolio Accounting Result.

    All rates and returns are explicitly tagged as simple return or log return.
    """

    # --- Tri-Asset Portfolio Allocation Weights ---
    weight_active: float
    weight_benchmark: float
    weight_cash: float
    equity_exposure: float
    active_tilt: float

    # --- Simple Returns (Daily Slices & Portfolio Impact) ---
    gross_stock_daily_simple_ret: float
    bm_daily_simple_ret: float
    cash_daily_simple_ret: float
    slippage_daily_simple_loss: float
    gross_daily_simple_ret: float
    net_daily_simple_ret: float
    alpha_daily_simple_ret: float
    penalized_alpha_daily_simple_ret: float

    # --- Log Returns & Policy Optimization Rewards ---
    raw_stock_daily_log_ret: float
    net_daily_log_ret: float
    penalized_alpha_daily_log_reward: float

    # --- Compounding Wealth & Alpha Tracking (Base 1.0) ---
    agent_equity: float
    benchmark_equity: float
    alpha_equity: float  # Strictly V_p(t) / V_bm(t)

    # --- Sleeve Management State ---
    active_sleeves_count: int
    active_tickers: List[str]

    # --- Structural Beta Budgeting Telemetry ---
    basket_beta: float = 1.0
    candidate_beta: float = 1.0
    w_active_max: float = 1.0


class MTMPortfolioEngine:
    """STATEFUL: Mark-to-Market Overlapping FIFO Sleeve Portfolio Engine with

    strict T+1 Next-Day Close Execution.

    Execution Lifecycle:
    1. Day T (Close): Decision made. Stored in `pending_sleeve`. Zero exposure over (T -> T+1).
    2. Day T+1 (Close): `pending_sleeve` executes and enters `active_sleeves`.
       The oldest sleeve (held for H days) is evicted.
    3. Over interval (T+1 -> T+2): Active sleeves earn realized returns.
    """

    def __init__(self, config: Optional[TradingConfig] = None):
        self.config = config or TradingConfig()
        self.holding_period = self.config.holding_period
        self.active_sleeves: deque = deque(maxlen=self.holding_period)
        self.pending_sleeve: Optional[List[str]] = None

        # Compounding tracking curves (Base 1.0)
        self.portfolio_equity_curve: List[float] = [1.0]
        self.benchmark_equity_curve: List[float] = [1.0]
        self.alpha_equity_curve: List[float] = [1.0]

    def reset(self) -> None:
        """Resets the FIFO queue, pending order, and compounding wealth curves to 1.0."""
        self.active_sleeves = deque(maxlen=self.holding_period)
        self.pending_sleeve = None
        self.portfolio_equity_curve = [1.0]
        self.benchmark_equity_curve = [1.0]
        self.alpha_equity_curve = [1.0]

    @staticmethod
    def extract_sleeve_return_array(
        sleeve: List[str],
        stock_simple_rets: Union[pd.Series, pd.DataFrame, Dict[str, float]],
    ) -> np.ndarray:
        """DataFrame Slicing Boundary: Extracts clean 1D float array of returns for a sleeve."""
        if not sleeve:
            return np.empty(0, dtype=float)

        if isinstance(stock_simple_rets, pd.DataFrame):
            row = stock_simple_rets.iloc[0]
            valid_s = row.reindex(sleeve).dropna()
            return valid_s.to_numpy(dtype=float)
        elif isinstance(stock_simple_rets, pd.Series):
            valid_s = stock_simple_rets.reindex(sleeve).dropna()
            return valid_s.to_numpy(dtype=float)
        elif isinstance(stock_simple_rets, dict):
            vals = [
                stock_simple_rets[t]
                for t in sleeve
                if t in stock_simple_rets and np.isfinite(stock_simple_rets[t])
            ]
            return np.asarray(vals, dtype=float)
        return np.empty(0, dtype=float)

    @staticmethod
    def calculate_sleeve_simple_ret(
        sleeve: List[str],
        stock_simple_rets: Union[pd.Series, pd.DataFrame, Dict[str, float]],
        fallback_ret: float = 0.0,
    ) -> float:
        """Slices the DataFrame and delegates mean return reduction to QuantUtils."""
        ret_arr = MTMPortfolioEngine.extract_sleeve_return_array(
            sleeve, stock_simple_rets
        )
        if ret_arr.size == 0 or not np.any(np.isfinite(ret_arr)):
            return float(fallback_ret)
        return QuantUtils.calculate_equal_weight_return(ret_arr)

    @staticmethod
    def calculate_sleeve_beta(
        sleeve: List[str],
        stock_betas: Optional[Union[pd.Series, pd.DataFrame, Dict[str, float]]],
    ) -> float:
        """Computes equal-weight basket beta for a sleeve, filling missing/NaN entries with 1.0."""
        if not sleeve or stock_betas is None:
            return 1.0
        if isinstance(stock_betas, pd.DataFrame):
            row = stock_betas.iloc[0]
            vals = row.reindex(sleeve).fillna(1.0).to_numpy(dtype=np.float64)
        elif isinstance(stock_betas, pd.Series):
            vals = stock_betas.reindex(sleeve).fillna(1.0).to_numpy(dtype=np.float64)
        elif isinstance(stock_betas, dict):
            vals = np.array(
                [float(stock_betas.get(t, 1.0)) for t in sleeve], dtype=np.float64
            )
        else:
            return 1.0
        vals = np.where(np.isfinite(vals), vals, 1.0)
        return float(np.mean(vals)) if vals.size > 0 else 1.0

    def step(
        self,
        selected_tickers: List[str],
        equity_exposure: float,
        active_tilt: float,
        stock_simple_rets: Union[pd.Series, pd.DataFrame, Dict[str, float]],
        bm_daily_simple_ret: float,
        cash_daily_simple_ret: float = 0.0,
        stock_betas: Optional[Union[pd.Series, pd.DataFrame, Dict[str, float]]] = None,
    ) -> MTMStepResult:
        """Executes one Mark-to-Market daily transition step."""
        # 1. State Transition: Pending sleeve from prior decision executes NOW (T Close)
        executing_sleeve = self.pending_sleeve
        if executing_sleeve is not None:
            self.active_sleeves.append(executing_sleeve)
            self.pending_sleeve = None

        # 2. Compute realized return across currently active sleeves over (T -> T+1)
        num_active = len(self.active_sleeves)
        has_active_holdings = any(len(s) > 0 for s in self.active_sleeves)
        if num_active > 0 and has_active_holdings:
            sleeve_simple_returns = [
                self.calculate_sleeve_simple_ret(
                    sleeve, stock_simple_rets, fallback_ret=bm_daily_simple_ret
                )
                for sleeve in self.active_sleeves
            ]
            active_sum = float(np.sum(sleeve_simple_returns))
            unfilled_count = self.holding_period - num_active
            gross_stock_daily_simple_ret = (
                active_sum + (unfilled_count * bm_daily_simple_ret)
            ) / self.holding_period
        else:
            gross_stock_daily_simple_ret = bm_daily_simple_ret

        # 3. Active Basket Beta & Dynamic Tri-Asset Weights (Structural Beta Budgeting)
        enable_budget = bool(
            getattr(self.config, "enable_structural_beta_budget", False)
        )
        if has_active_holdings and stock_betas is not None:
            sleeve_betas = [
                (
                    self.calculate_sleeve_beta(sleeve, stock_betas)
                    if len(sleeve) > 0
                    else 1.0
                )
                for sleeve in self.active_sleeves
            ]
            unfilled_count = self.holding_period - num_active
            basket_beta = float(
                (float(np.sum(sleeve_betas)) + (unfilled_count * 1.0))
                / self.holding_period
            )
        else:
            basket_beta = 1.0

        if has_active_holdings:
            w_active, w_benchmark, w_cash, w_active_max = (
                QuantUtils.calculate_beta_budgeted_weights(
                    basket_beta=basket_beta,
                    equity_exposure=equity_exposure,
                    active_tilt=active_tilt,
                    corridor_low=float(getattr(self.config, "beta_corridor_low", 0.90)),
                    corridor_high=float(
                        getattr(self.config, "beta_corridor_high", 1.25)
                    ),
                    min_active_tilt=float(
                        getattr(self.config, "min_active_tilt", 0.20)
                    ),
                    enable_budget=enable_budget,
                )
            )
            candidate_beta = float((w_active * basket_beta) + (w_benchmark * 1.0))
        else:
            w_active = 0.0
            w_benchmark = equity_exposure
            w_cash = max(0.0, 1.0 - (w_active + w_benchmark))
            w_active_max = 1.0
            basket_beta = 1.0
            candidate_beta = float(equity_exposure * 1.0)

        # 4. Turnover Slippage Loss: applied when a pending sleeve executes
        slippage_daily_simple_loss = (
            float((self.config.slippage_rate / self.holding_period) * w_active)
            if executing_sleeve is not None
            and len(executing_sleeve) > 0
            and w_active > 0.0
            else 0.0
        )

        # 5. Portfolio Returns via QuantUtils pure math kernel
        gross_daily_simple_ret, net_daily_simple_ret = (
            QuantUtils.calculate_tri_asset_portfolio_return(
                gross_stock_ret=gross_stock_daily_simple_ret,
                bm_ret=bm_daily_simple_ret,
                cash_ret=cash_daily_simple_ret,
                w_active=w_active,
                w_benchmark=w_benchmark,
                w_cash=w_cash,
                slippage_loss=slippage_daily_simple_loss,
            )
        )

        # 6. Active Alpha Simple Return & Policy Optimization Reward Shaping
        alpha_daily_simple_ret = net_daily_simple_ret - bm_daily_simple_ret
        penalized_alpha_daily_simple_ret = QuantUtils.calculate_shaped_alpha_reward(
            alpha_ret=alpha_daily_simple_ret,
            upside_mult=getattr(self.config, "upside_alpha_mult", 1.0),
            loss_penalty=getattr(self.config, "loss_aversion_penalty", 0.0),
        )

        # 7. Log Returns & Policy Optimization Rewards
        raw_stock_daily_log_ret = (
            float(np.log1p(gross_stock_daily_simple_ret))
            if gross_stock_daily_simple_ret > -1.0
            else 0.0
        )
        net_daily_log_ret = (
            float(np.log1p(net_daily_simple_ret))
            if net_daily_simple_ret > -1.0
            else 0.0
        )
        penalized_alpha_daily_log_reward = (
            float(np.log1p(penalized_alpha_daily_simple_ret))
            if penalized_alpha_daily_simple_ret > -1.0
            else 0.0
        )

        # 8. Compounding Equity Curves (Mathematically Rigorous: Base 1.0)
        new_p_equity, new_bm_equity, new_alpha_equity = (
            QuantUtils.step_compounding_curves(
                prev_portfolio_equity=self.portfolio_equity_curve[-1],
                prev_benchmark_equity=self.benchmark_equity_curve[-1],
                net_daily_ret=net_daily_simple_ret,
                bm_daily_ret=bm_daily_simple_ret,
            )
        )

        self.portfolio_equity_curve.append(new_p_equity)
        self.benchmark_equity_curve.append(new_bm_equity)
        self.alpha_equity_curve.append(new_alpha_equity)

        # 9. Store today's selection as pending order for next step's close execution
        self.pending_sleeve = list(selected_tickers)

        return MTMStepResult(
            weight_active=w_active,
            weight_benchmark=w_benchmark,
            weight_cash=w_cash,
            equity_exposure=equity_exposure,
            active_tilt=active_tilt,
            gross_stock_daily_simple_ret=gross_stock_daily_simple_ret,
            bm_daily_simple_ret=bm_daily_simple_ret,
            cash_daily_simple_ret=cash_daily_simple_ret,
            slippage_daily_simple_loss=slippage_daily_simple_loss,
            gross_daily_simple_ret=gross_daily_simple_ret,
            net_daily_simple_ret=net_daily_simple_ret,
            alpha_daily_simple_ret=alpha_daily_simple_ret,
            penalized_alpha_daily_simple_ret=penalized_alpha_daily_simple_ret,
            raw_stock_daily_log_ret=raw_stock_daily_log_ret,
            net_daily_log_ret=net_daily_log_ret,
            penalized_alpha_daily_log_reward=penalized_alpha_daily_log_reward,
            agent_equity=new_p_equity,
            benchmark_equity=new_bm_equity,
            alpha_equity=new_alpha_equity,
            active_sleeves_count=len(self.active_sleeves),
            active_tickers=selected_tickers,
            basket_beta=basket_beta,
            candidate_beta=candidate_beta,
            w_active_max=w_active_max,
        )
