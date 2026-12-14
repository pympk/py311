"""
core/oracle.py

Hermetic Vectorized Group Sleeve Oracle for Quant GRPO (Group Relative Policy Optimization).
Evaluates a tournament of G candidate portfolio allocations on market date T over holding period H.
Computes realized excess returns, amortized turnover slippage, asymmetric downside penalties,
two-sided linear-hinge factor barrier penalties, and self-referential group advantages
(A_{T, g} = (r_{T, g} - mu_G) / sigma_G).
Strict Invariant: Zero hardcoded benchmark symbols or holding period constants.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union, cast
import numpy as np
import pandas as pd
import torch

from core.accounting import MTMPortfolioEngine
from core.quant import QuantUtils
from core.settings import TradingConfig


@dataclass(frozen=True)
class CandidateSleeveResult:
    """Immutable evaluation telemetry for a single candidate sleeve."""

    candidate_id: int
    action: np.ndarray
    selected_tickers: List[str]
    top_3: List[str]
    offset: int
    width: int
    equity_exposure: float
    active_tilt: float
    candidate_beta: float
    weight_active: float
    weight_benchmark: float
    weight_cash: float
    daily_stock_rets: np.ndarray
    daily_bm_rets: np.ndarray
    daily_gross_rets: np.ndarray
    daily_net_rets: np.ndarray
    daily_alpha_rets: np.ndarray
    daily_penalized_alpha_rets: np.ndarray
    mean_daily_alpha: float
    mean_daily_penalized_alpha: float
    cumulative_net_ret: float
    cumulative_bm_ret: float
    cumulative_excess_ret: float
    total_slippage_loss: float
    reward: float
    advantage: float
    beta_penalty: float = 0.0
    basket_beta: float = 1.0


@dataclass(frozen=True)
class GroupEvaluationResult:
    """Tournament evaluation telemetry across G candidate sleeves on date T."""

    date: Optional[pd.Timestamp]
    group_size: int
    holding_period: int
    benchmark: str
    candidates: List[CandidateSleeveResult]
    rewards: np.ndarray  # Shape (G,)
    advantages: np.ndarray  # Shape (G,)
    group_mean: float
    group_std: float

    def to_torch(
        self, device: Optional[torch.device] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Casts rewards and advantages to PyTorch Tensors on target device."""
        rew_t = torch.tensor(self.rewards, dtype=torch.float32, device=device)
        adv_t = torch.tensor(self.advantages, dtype=torch.float32, device=device)
        return rew_t, adv_t


class VectorizedGroupSleeveOracle:
    """
    Evaluates G candidate portfolio actions for decision date T across forward holding period H.
    Guarantees bit-level accounting parity with MTMPortfolioEngine.calculate_sleeve_simple_ret
    and QuantUtils pure math kernels.
    """

    def __init__(
        self,
        config: Optional[TradingConfig] = None,
        simple_ret_matrix: Optional[pd.DataFrame] = None,
        calendar: Optional[pd.DatetimeIndex] = None,
        beta_matrix: Optional[pd.DataFrame] = None,
        reward_metric: str = "mean_penalized_alpha",
    ):
        self.config = config or TradingConfig()
        self.holding_period = int(self.config.holding_period)
        self.benchmark = str(self.config.benchmark)
        self.simple_ret_matrix = simple_ret_matrix
        self.calendar = calendar
        self.beta_matrix = beta_matrix
        self.reward_metric = reward_metric

        self._date_to_idx: Optional[Dict[pd.Timestamp, int]] = None
        self._aligned_ret_df: Optional[pd.DataFrame] = None
        if self.calendar is not None and self.simple_ret_matrix is not None:
            self._init_fast_cache()

    def _init_fast_cache(self) -> None:
        """Constructs O(1) calendar index mapping and positional return caches."""
        if self.calendar is None or self.simple_ret_matrix is None:
            return
        self._date_to_idx = {pd.Timestamp(d): i for i, d in enumerate(self.calendar)}
        self._aligned_ret_df = self.simple_ret_matrix.reindex(self.calendar)

    def _extract_forward_window_from_calendar(
        self, date: pd.Timestamp
    ) -> Tuple[pd.DataFrame, pd.Series, Optional[pd.Series]]:
        """
        Extracts H forward sessions for decision date T using strict T+1 Close convention.
        Day T (Decision Close) -> Pending order -> T+1 Close executes sleeve.
        Holding window spans H consecutive sessions from T+1 Close to T+H+1 Close.
        """
        if self.simple_ret_matrix is None or self.calendar is None:
            raise ValueError(
                "Calendar-indexed extraction requires both simple_ret_matrix and calendar."
            )

        if self._date_to_idx is None:
            self._init_fast_cache()

        ts = pd.Timestamp(date)
        idx = self._date_to_idx.get(ts) if self._date_to_idx is not None else None
        if idx is None:
            matches = np.where(self.calendar == ts)[0]
            if len(matches) == 0:
                raise KeyError(f"Date {date} not found in master trading calendar.")
            idx = int(matches[0])

        required_end_idx = idx + 1 + self.holding_period
        if required_end_idx > len(self.calendar):
            raise IndexError(
                f"Insufficient forward horizon for date {date}: "
                f"requires {self.holding_period} sessions past T+1, but calendar ends."
            )

        if self._aligned_ret_df is not None:
            forward_stock_rets = self._aligned_ret_df.iloc[idx + 1 : required_end_idx]
        else:
            holding_dates = self.calendar[idx + 1 : required_end_idx]
            forward_stock_rets = self.simple_ret_matrix.loc[holding_dates]

        if self.benchmark not in forward_stock_rets.columns:
            raise KeyError(
                f"Dynamic benchmark '{self.benchmark}' missing from simple_ret_matrix columns."
            )

        forward_bm_rets = forward_stock_rets[self.benchmark]
        forward_cash_rets = (
            forward_stock_rets["CASH"] if "CASH" in forward_stock_rets.columns else None
        )

        return forward_stock_rets, forward_bm_rets, forward_cash_rets

    def evaluate_group(
        self,
        ensemble: pd.DataFrame,
        actions: Union[np.ndarray, torch.Tensor],
        forward_stock_rets: pd.DataFrame,
        forward_bm_rets: Union[pd.Series, np.ndarray],
        forward_cash_rets: Optional[Union[pd.Series, np.ndarray]] = None,
        date: Optional[pd.Timestamp] = None,
        stock_betas: Optional[Union[pd.Series, np.ndarray, Dict[str, float]]] = None,
    ) -> GroupEvaluationResult:
        """Evaluates a tournament of G candidate actions against realized forward returns via

        vectorized NumPy matrix multiplication, dynamic beta neutralization, linear-hinge factor
        barrier penalty, and sleeve evaluation.
        """
        if isinstance(actions, torch.Tensor):
            actions_arr = actions.detach().cpu().numpy()
        else:
            actions_arr = np.asarray(actions, dtype=np.float64)

        if actions_arr.ndim != 2:
            raise ValueError(
                f"Actions must be 2D array of shape (G, action_dim), got shape {actions_arr.shape}."
            )

        group_size = actions_arr.shape[0]
        num_features = ensemble.shape[1]
        expected_dim = num_features + 4
        if actions_arr.shape[1] != expected_dim:
            raise ValueError(
                f"Strict Action Dimension Mismatch: Expected {expected_dim} dims "
                f"({num_features} factor weights + 4 controls), got {actions_arr.shape[1]}."
            )

        if len(forward_stock_rets) != self.holding_period:
            raise ValueError(
                f"Holding period mismatch: forward_stock_rets has {len(forward_stock_rets)} sessions, "
                f"expected config.holding_period = {self.holding_period}."
            )

        if hasattr(forward_bm_rets, "to_numpy"):
            bm_rets_arr = forward_bm_rets.to_numpy(dtype=float)  # type: ignore[union-attr]
        else:
            bm_rets_arr = np.asarray(forward_bm_rets, dtype=float)

        if forward_cash_rets is None:
            cash_rets_arr = np.zeros(self.holding_period, dtype=float)
        elif hasattr(forward_cash_rets, "to_numpy"):
            cash_rets_arr = forward_cash_rets.to_numpy(dtype=float)  # type: ignore[union-attr]
        else:
            cash_rets_arr = np.asarray(forward_cash_rets, dtype=float)

        # Align return matrix columns to ensemble tickers
        tickers = ensemble.index
        tickers_arr = np.asarray(tickers)
        universe_size = len(ensemble)

        if isinstance(forward_stock_rets, pd.DataFrame):
            if forward_stock_rets.columns.equals(tickers):
                stock_rets_matrix = forward_stock_rets.to_numpy(dtype=np.float64)
            else:
                stock_rets_matrix = forward_stock_rets.reindex(
                    columns=tickers
                ).to_numpy(dtype=np.float64)
        else:
            stock_rets_matrix = np.asarray(forward_stock_rets, dtype=np.float64)

        # Vectorized alignment of historical stock betas on decision date T
        if stock_betas is None:
            stock_betas_arr = np.ones(universe_size, dtype=np.float64)
        elif isinstance(stock_betas, pd.Series):
            stock_betas_arr = (
                stock_betas.reindex(tickers).fillna(1.0).to_numpy(dtype=np.float64)
            )
        elif isinstance(stock_betas, dict):
            stock_betas_arr = np.array(
                [float(stock_betas.get(t, 1.0)) for t in tickers_arr], dtype=np.float64
            )
        elif isinstance(stock_betas, np.ndarray):
            stock_betas_arr = np.asarray(stock_betas, dtype=np.float64)
            if stock_betas_arr.shape[0] != universe_size:
                raise ValueError(
                    f"stock_betas array length {stock_betas_arr.shape[0]} does not match universe size {universe_size}."
                )
        else:
            stock_betas_arr = np.ones(universe_size, dtype=np.float64)

        stock_betas_arr = np.where(np.isfinite(stock_betas_arr), stock_betas_arr, 1.0)

        # 1. Clean actions and decode dynamic controls for all G candidates
        clipped_actions = np.clip(np.nan_to_num(actions_arr, nan=0.0), -1.0, 1.0)
        alpha_weights = clipped_actions[:, :num_features]  # Shape (G, K)
        norms = np.linalg.norm(alpha_weights, axis=1, keepdims=True)
        alpha_weights = np.where(
            norms > 1e-6, alpha_weights / np.maximum(norms, 1e-6), alpha_weights
        )

        rank_max_offset_percentile = getattr(
            self.config, "rank_max_offset_percentile", 1.0
        )
        rank_max_width = getattr(self.config, "rank_max_width", 10)
        min_basket_width = getattr(self.config, "min_basket_width", 1)
        max_cash_pct = getattr(self.config, "max_cash_pct", 0.0)
        min_active_tilt = getattr(self.config, "min_active_tilt", 0.20)
        min_equity = max(0.0, min(1.0, 1.0 - max_cash_pct))

        widths = np.interp(
            clipped_actions[:, -3], [-1.0, 1.0], [min_basket_width, rank_max_width]
        ).astype(int)

        max_allowed_offsets = np.maximum(
            0, int(universe_size * rank_max_offset_percentile) - widths
        )
        offsets = np.array(
            [
                int(
                    np.interp(
                        clipped_actions[g, -4],
                        [-1.0, 1.0],
                        [0, max_allowed_offsets[g]],
                    )
                )
                for g in range(group_size)
            ],
            dtype=int,
        )

        equity_exposures = np.interp(
            clipped_actions[:, -2], [-1.0, 1.0], [min_equity, 1.0]
        )
        active_tilts = np.interp(
            clipped_actions[:, -1], [-1.0, 1.0], [min_active_tilt, 1.0]
        )

        # 2. Factor Equalization (Z-Score) & Optional Beta Orthogonalization for date T
        ortho_mode = str(getattr(self.config, "factor_beta_ortho_mode", "none"))
        z_clip = float(getattr(self.config, "feature_zscore_clip", 4.0))
        if universe_size == 0:
            z_scores = np.empty((0, num_features), dtype=np.float64)
            ranked_indices = np.empty((0, group_size), dtype=int)
        else:
            z_scores = QuantUtils.standardize_and_orthogonalize_factors(
                values=ensemble.to_numpy(dtype=np.float64),
                stock_betas=stock_betas_arr if stock_betas is not None else None,
                ortho_mode=ortho_mode,
                z_clip=z_clip,
            )

            # 3. Vectorized Scoring: (N, K) @ (K, G) -> (N, G)
            all_scores = np.asarray(z_scores @ alpha_weights.T, dtype=np.float64)
            ranked_indices = np.argsort(-all_scores, axis=0, kind="stable")

        slippage_rate = float(getattr(self.config, "slippage_rate", 0.0010))
        upside_mult = float(getattr(self.config, "upside_alpha_mult", 1.0))
        loss_penalty = float(getattr(self.config, "loss_aversion_penalty", 0.0))

        beta_penalty_lambda = float(getattr(self.config, "beta_penalty_lambda", 0.0005))
        beta_penalty_power = float(getattr(self.config, "beta_penalty_power", 1.0))
        beta_corridor_low = float(getattr(self.config, "beta_corridor_low", 0.90))
        beta_corridor_high = float(getattr(self.config, "beta_corridor_high", 1.25))
        enable_beta_budget = bool(
            getattr(self.config, "enable_structural_beta_budget", False)
        )

        candidates_intermediate: List[Dict[str, Any]] = []

        # 4. Evaluate each candidate sleeve across forward holding window
        for g in range(group_size):
            off = offsets[g]
            w = widths[g]
            sel_idx = (
                ranked_indices[off : off + w, g] if universe_size > 0 else np.array([])
            )
            top_3_idx = (
                ranked_indices[: min(3, universe_size), g]
                if universe_size > 0
                else np.array([])
            )

            selected_tickers = tickers_arr[sel_idx].tolist() if len(sel_idx) > 0 else []
            top_3 = tickers_arr[top_3_idx].tolist() if len(top_3_idx) > 0 else []

            eq_exp = float(equity_exposures[g])
            act_tilt = float(active_tilts[g])

            if len(selected_tickers) > 0:
                basket_beta = float(np.mean(stock_betas_arr[sel_idx]))
                w_active, w_benchmark, w_cash, _w_active_max = (
                    QuantUtils.calculate_beta_budgeted_weights(
                        basket_beta=basket_beta,
                        equity_exposure=eq_exp,
                        active_tilt=act_tilt,
                        corridor_low=beta_corridor_low,
                        corridor_high=beta_corridor_high,
                        min_active_tilt=min_active_tilt,
                        enable_budget=enable_beta_budget,
                    )
                )
                cand_beta = float((w_active * basket_beta) + (w_benchmark * 1.0))
            else:
                w_active = 0.0
                w_benchmark = eq_exp
                w_cash = max(0.0, 1.0 - (w_active + w_benchmark))
                basket_beta = 1.0
                cand_beta = 1.0

            daily_slippage_loss = (
                float((slippage_rate / self.holding_period) * w_active)
                if len(selected_tickers) > 0 and w_active > 0.0
                else 0.0
            )
            total_slippage_loss = daily_slippage_loss * self.holding_period

            if len(sel_idx) > 0:
                sub_rets = stock_rets_matrix[:, sel_idx]
                finite_mask = np.isfinite(sub_rets)
                valid_counts = np.sum(finite_mask, axis=1)
                safe_sums = np.sum(np.where(finite_mask, sub_rets, 0.0), axis=1)
                daily_stock_rets = np.where(
                    valid_counts > 0,
                    safe_sums / np.maximum(valid_counts, 1),
                    bm_rets_arr,
                )
            else:
                daily_stock_rets = bm_rets_arr.copy()

            daily_gross_rets = (
                w_active * daily_stock_rets
                + w_benchmark * bm_rets_arr
                + w_cash * cash_rets_arr
            )
            daily_net_rets = daily_gross_rets - daily_slippage_loss

            # Gen 42: Jensen's Residual Alpha (CAPM Beta Neutralization)
            daily_alpha_rets = daily_net_rets - (cand_beta * bm_rets_arr)

            if upside_mult == 1.0 and loss_penalty == 0.0:
                daily_penalized_alpha_rets = daily_alpha_rets.copy()
            else:
                daily_penalized_alpha_rets = np.where(
                    daily_alpha_rets >= 0.0,
                    daily_alpha_rets * upside_mult,
                    daily_alpha_rets * (1.0 + loss_penalty),
                )

            mean_daily_alpha = float(np.mean(daily_alpha_rets))
            mean_daily_penalized_alpha = float(np.mean(daily_penalized_alpha_rets))
            cum_agent = float(np.prod(1.0 + daily_net_rets))
            cum_bm = float(np.prod(1.0 + bm_rets_arr))
            cum_excess_ret = float(cum_agent - cum_bm)
            cum_net_ret = float(cum_agent - 1.0)
            cum_bm_ret = float(cum_bm - 1.0)

            # Two-Sided Corridor Barrier on Stock Basket Beta (daily rate; L2 quadratic in Gen 51+)
            # Decouples beta discipline from active_tilt to eliminate benchmark-hugging escape hatch.
            beta_penalty = QuantUtils.calculate_beta_corridor_penalty(
                beta=basket_beta,
                corridor_low=beta_corridor_low,
                corridor_high=beta_corridor_high,
                penalty_lambda=beta_penalty_lambda,
                penalty_power=beta_penalty_power,
            )

            if self.reward_metric == "mean_penalized_alpha":
                scalar_reward = mean_daily_penalized_alpha - beta_penalty
            elif self.reward_metric == "cumulative_excess":
                scalar_reward = cum_excess_ret - (beta_penalty * self.holding_period)
            elif self.reward_metric == "mean_excess":
                scalar_reward = mean_daily_alpha - beta_penalty
            elif self.reward_metric == "cumulative_net":
                scalar_reward = cum_net_ret - (beta_penalty * self.holding_period)
            else:
                scalar_reward = mean_daily_penalized_alpha - beta_penalty

            candidates_intermediate.append(
                {
                    "candidate_id": g,
                    "action": actions_arr[g],
                    "selected_tickers": selected_tickers,
                    "top_3": top_3,
                    "offset": off,
                    "width": w,
                    "equity_exposure": eq_exp,
                    "active_tilt": act_tilt,
                    "candidate_beta": cand_beta,
                    "basket_beta": basket_beta,
                    "weight_active": w_active,
                    "weight_benchmark": w_benchmark,
                    "weight_cash": w_cash,
                    "daily_stock_rets": daily_stock_rets,
                    "daily_bm_rets": bm_rets_arr,
                    "daily_gross_rets": daily_gross_rets,
                    "daily_net_rets": daily_net_rets,
                    "daily_alpha_rets": daily_alpha_rets,
                    "daily_penalized_alpha_rets": daily_penalized_alpha_rets,
                    "mean_daily_alpha": mean_daily_alpha,
                    "mean_daily_penalized_alpha": mean_daily_penalized_alpha,
                    "cumulative_net_ret": cum_net_ret,
                    "cumulative_bm_ret": cum_bm_ret,
                    "cumulative_excess_ret": cum_excess_ret,
                    "total_slippage_loss": total_slippage_loss,
                    "beta_penalty": beta_penalty,
                    "reward": scalar_reward,
                }
            )

        # 5. Non-Parametric Zero-Sum Group Advantage Calculation
        rewards = np.array(
            [c["reward"] for c in candidates_intermediate], dtype=np.float64
        )
        group_mean = float(np.mean(rewards))
        group_std = float(np.std(rewards))

        if group_std > 1e-8:
            advantages = (rewards - group_mean) / group_std
        else:
            advantages = np.zeros_like(rewards)

        candidates_final: List[CandidateSleeveResult] = []
        for g in range(group_size):
            item = candidates_intermediate[g]
            candidates_final.append(
                CandidateSleeveResult(
                    candidate_id=item["candidate_id"],
                    action=item["action"],
                    selected_tickers=item["selected_tickers"],
                    top_3=item["top_3"],
                    offset=item["offset"],
                    width=item["width"],
                    equity_exposure=item["equity_exposure"],
                    active_tilt=item["active_tilt"],
                    candidate_beta=item["candidate_beta"],
                    weight_active=item["weight_active"],
                    weight_benchmark=item["weight_benchmark"],
                    weight_cash=item["weight_cash"],
                    daily_stock_rets=item["daily_stock_rets"],
                    daily_bm_rets=item["daily_bm_rets"],
                    daily_gross_rets=item["daily_gross_rets"],
                    daily_net_rets=item["daily_net_rets"],
                    daily_alpha_rets=item["daily_alpha_rets"],
                    daily_penalized_alpha_rets=item["daily_penalized_alpha_rets"],
                    mean_daily_alpha=item["mean_daily_alpha"],
                    mean_daily_penalized_alpha=item["mean_daily_penalized_alpha"],
                    cumulative_net_ret=item["cumulative_net_ret"],
                    cumulative_bm_ret=item["cumulative_bm_ret"],
                    cumulative_excess_ret=item["cumulative_excess_ret"],
                    total_slippage_loss=item["total_slippage_loss"],
                    reward=item["reward"],
                    advantage=float(advantages[g]),
                    beta_penalty=item["beta_penalty"],
                    basket_beta=item["basket_beta"],
                )
            )

        return GroupEvaluationResult(
            date=date,
            group_size=group_size,
            holding_period=self.holding_period,
            benchmark=self.benchmark,
            candidates=candidates_final,
            rewards=rewards,
            advantages=advantages,
            group_mean=group_mean,
            group_std=group_std,
        )

    def evaluate_group_by_date(
        self,
        ensemble: pd.DataFrame,
        actions: Union[np.ndarray, torch.Tensor],
        date: pd.Timestamp,
        stock_betas: Optional[Union[pd.Series, np.ndarray, Dict[str, float]]] = None,
    ) -> GroupEvaluationResult:
        """Evaluates a tournament on date T by slicing the forward horizon and historical betas."""
        f_stocks, f_bm, f_cash = self._extract_forward_window_from_calendar(date)

        # Zero-lookahead date T beta extraction (fail-hard on missing date)
        if stock_betas is None and self.beta_matrix is not None:
            ts = pd.Timestamp(date)
            if ts not in self.beta_matrix.index:
                raise KeyError(
                    f"Decision date {ts} missing from attached beta_matrix index."
                )
            stock_betas = cast(pd.Series, self.beta_matrix.loc[ts])

        return self.evaluate_group(
            ensemble=ensemble,
            actions=actions,
            forward_stock_rets=f_stocks,
            forward_bm_rets=f_bm,
            forward_cash_rets=f_cash,
            date=date,
            stock_betas=stock_betas,
        )

    def compute_group_advantages(
        self,
        ensemble: pd.DataFrame,
        actions: Union[np.ndarray, torch.Tensor],
        forward_stock_rets: pd.DataFrame,
        forward_bm_rets: Union[pd.Series, np.ndarray],
        forward_cash_rets: Optional[Union[pd.Series, np.ndarray]] = None,
        stock_betas: Optional[Union[pd.Series, np.ndarray, Dict[str, float]]] = None,
    ) -> Union[np.ndarray, torch.Tensor]:
        """Direct accessor returning advantage vector matching input container type."""
        res = self.evaluate_group(
            ensemble=ensemble,
            actions=actions,
            forward_stock_rets=forward_stock_rets,
            forward_bm_rets=forward_bm_rets,
            forward_cash_rets=forward_cash_rets,
            stock_betas=stock_betas,
        )
        if isinstance(actions, torch.Tensor):
            return torch.tensor(
                res.advantages, dtype=torch.float32, device=actions.device
            )
        return res.advantages
