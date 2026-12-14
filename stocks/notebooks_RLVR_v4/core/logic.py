import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union

from core.quant import QuantUtils


class AlphaLogic:
    """STATELESS: The mathematical engine for rewards and ensemble generation."""

    @staticmethod
    def calculate_veritable_reward(
        reward_matrix: pd.DataFrame, date: pd.Timestamp, tickers: List[str]
    ) -> float:
        """The Log-Return truth engine. LN(1 + Arithmetic_Mean)."""
        if not tickers or date not in reward_matrix.index:
            return 0.0

        row = reward_matrix.loc[date]
        valid_returns = row.reindex(tickers).dropna()
        if valid_returns.empty:
            return 0.0

        arith_mean = float(valid_returns.to_numpy().mean())
        return float(np.log1p(arith_mean))

    @staticmethod
    def slugify_columns(columns: List[str]) -> List[str]:
        """Ensures names are machine-safe: 21d_Sharpe_(ATRP) -> 21d_Sharpe_ATRP"""
        return [
            c.replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("-", "")
            .replace(",", "")
            .replace("__", "_")
            for c in columns
        ]


class SelectionLogic:
    """STATELESS: Decodes actions into ticker lists and allocation controls."""

    @staticmethod
    def apply_action(
        ensemble: pd.DataFrame,
        action: np.ndarray,
        rank_max_offset_percentile: float = 1.0,
        rank_max_width: int = 10,
        min_basket_width: int = 1,
        max_cash_pct: float = 0.0,
        min_active_tilt: float = 0.0,
        stock_betas: Optional[Union[pd.Series, np.ndarray, Dict[str, float]]] = None,
        factor_beta_ortho_mode: str = "none",
    ) -> tuple:
        """
        Fast-Path NumPy Matrix Multiplication + Sorting + Strict Dynamic Tri-Asset Allocation.
        Action vector strictly matches K (feature count) + 4 control dimensions:
          [w_1, ..., w_K, offset_ctrl, width_ctrl, equity_exposure_ctrl, active_tilt_ctrl]
        """
        if ensemble.empty:
            return [], [], 0, 0, 0.0, 0.0, 0.0, 0.0

        if action is None:
            raise ValueError("Action vector cannot be None.")

        num_features = ensemble.shape[1]
        expected_dim = num_features + 4
        if len(action) != expected_dim:
            raise ValueError(
                f"Strict Action Dimension Mismatch: Expected {expected_dim} dimensions "
                f"(K={num_features} alpha weights + 4 control dimensions), got {len(action)}."
            )

        # 1. Clean & Clip Action Space
        clipped_action = np.clip(np.nan_to_num(action, nan=0.0), -1.0, 1.0)

        # 2. Extract & L2-Normalize Alpha Feature Weights
        weights = clipped_action[:num_features]
        norm = float(np.linalg.norm(weights))
        if norm > 1e-6:
            weights = weights / norm

        # 3. Decode Dynamic Controls (Strict K+4 dimensions)
        universe_size = len(ensemble)
        width = int(
            np.interp(
                clipped_action[-3],
                [-1.0, 1.0],
                [min_basket_width, rank_max_width],
            )
        )
        # Clamps offset so [offset : offset + width] never overshoots the universe boundary
        max_allowed_offset = max(
            0, int(universe_size * rank_max_offset_percentile) - width
        )
        offset = int(
            np.interp(clipped_action[-4], [-1.0, 1.0], [0, max_allowed_offset])
        )

        min_equity = max(0.0, min(1.0, 1.0 - max_cash_pct))
        equity_exposure = float(
            np.interp(clipped_action[-2], [-1.0, 1.0], [min_equity, 1.0])
        )
        active_tilt = float(
            np.interp(clipped_action[-1], [-1.0, 1.0], [min_active_tilt, 1.0])
        )

        # 4. Align optional stock betas for cross-sectional factor orthogonalization
        stock_betas_arr: Optional[np.ndarray] = None
        if stock_betas is not None:
            if isinstance(stock_betas, pd.Series):
                stock_betas_arr = (
                    stock_betas.reindex(ensemble.index)
                    .fillna(1.0)
                    .to_numpy(dtype=np.float64)
                )
            elif isinstance(stock_betas, dict):
                stock_betas_arr = np.array(
                    [float(stock_betas.get(t, 1.0)) for t in ensemble.index],
                    dtype=np.float64,
                )
            elif isinstance(stock_betas, np.ndarray):
                stock_betas_arr = np.asarray(stock_betas, dtype=np.float64)
            if stock_betas_arr is not None:
                stock_betas_arr = np.where(
                    np.isfinite(stock_betas_arr), stock_betas_arr, 1.0
                )

        # 5. Cross-Sectional Factor Equalization (Z-Score) + Optional Beta Orthogonalization
        z_scores = QuantUtils.standardize_and_orthogonalize_factors(
            values=ensemble.to_numpy(dtype=np.float64),
            stock_betas=stock_betas_arr,
            ortho_mode=factor_beta_ortho_mode,
            z_clip=4.0,
        )

        raw_scores = np.asarray(z_scores @ weights, dtype=np.float64)
        sorted_indices = np.argsort(-raw_scores, kind="stable")

        tickers = ensemble.index
        top_3 = tickers[sorted_indices[:3]].tolist()
        selected = tickers[sorted_indices[offset : offset + width]].tolist()

        max_score = (
            float(raw_scores[sorted_indices[0]]) if len(sorted_indices) > 0 else 0.0
        )
        min_score = (
            float(raw_scores[sorted_indices[-1]]) if len(sorted_indices) > 0 else 0.0
        )

        return (
            selected,
            top_3,
            offset,
            width,
            equity_exposure,
            active_tilt,
            max_score,
            min_score,
        )
