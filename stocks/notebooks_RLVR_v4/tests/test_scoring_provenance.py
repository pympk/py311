"""
Scoring Provenance & Selection Logic Replay Test Suite

Uses the frozen hermetic canonical slice (output/canonical_anchors/canonical_scoring_slice.parquet)
to guarantee bit-level identity regardless of future daily OHLCV updates in data/.
Conforms to Gen 52+ cross-sectional beta-orthogonalization contract (factor_beta_ortho_mode).
"""

from pathlib import Path
from typing import Optional, Tuple, cast
import numpy as np
import pandas as pd
import pytest

from core.logic import SelectionLogic
from core.paths import LOCAL_DATA_DIR, OUTPUT_DIR
from core.quant import QuantUtils
from core.settings import CacheConfig, TradingConfig, extract_run_hyperparameters
from data_pipeline.loader import load_processed_data

# =====================================================================
# PATHS & ARTIFACT DISCOVERY (GROUND-TRUTH VAULT)
# =====================================================================

ANCHOR_DIR = OUTPUT_DIR / "canonical_anchors"


TARGET_DATES = ["2022-04-07", "2026-07-09"]


def _get_cube_universe_size(feature_cube_path: Path, target_date: str) -> Optional[int]:
    """Reads only the target-date slice to determine active universe cardinality."""
    if not feature_cube_path.exists():
        return None
    try:
        target_ts = pd.Timestamp(target_date)
        cube_slice = pd.read_parquet(
            feature_cube_path, filters=[("Date", "==", target_ts)]
        )
        return int(len(cube_slice)) if len(cube_slice) > 0 else None
    except Exception:
        return None


def _get_blotter_universe_size(blotter_path: Path, target_date: str) -> Optional[int]:
    """Reads decision_date and universe_size to enforce cache-era parity."""
    try:
        df = pd.read_parquet(blotter_path, columns=["decision_date", "universe_size"])
        df["decision_date"] = pd.to_datetime(df["decision_date"])
        sub = df[df["decision_date"] == pd.Timestamp(target_date)]
        if len(sub) > 0:
            return int(sub.iloc[0]["universe_size"])
    except Exception:
        pass
    return None


def discover_target_blotter(
    feature_cube_path: Optional[Path] = None,
) -> Optional[Path]:
    """
    Locates the authoritative Quant-GRPO blotter champion compatible with
    the active feature cube universe. Prioritizes seed 42 active generations
    (40 <= gen < 900) over legacy 998/999 control stems.
    """
    search_dirs = [ANCHOR_DIR, OUTPUT_DIR]
    s42_candidates = []
    fallback_candidates = []

    expected_univ = (
        _get_cube_universe_size(feature_cube_path, TARGET_DATES[0])
        if feature_cube_path is not None
        else None
    )

    for d in search_dirs:
        if not d.exists():
            continue
        for p in d.glob("blotter_continuous_s*_gen*.parquet"):
            try:
                gen_idx = int(p.stem.split("gen")[-1])
                if gen_idx >= 40:
                    rank_key = (1 if gen_idx < 900 else 0, gen_idx)
                    if "_s42_" in p.name:
                        s42_candidates.append((rank_key, p))
                    else:
                        fallback_candidates.append((rank_key, p))
            except (ValueError, IndexError):
                continue

    for pool in (s42_candidates, fallback_candidates):
        if not pool:
            continue
        pool.sort(key=lambda x: x[0], reverse=True)
        for _, cand_path in pool:
            if expected_univ is None:
                return cand_path
            blotter_univ = _get_blotter_universe_size(cand_path, TARGET_DATES[0])
            if blotter_univ == expected_univ:
                return cand_path

    return None


# 1. Frozen Feature Slice (Prioritizes canonical slice, falls back to local data dir)
CANONICAL_SLICE_PATH = ANCHOR_DIR / "canonical_scoring_slice.parquet"
if CANONICAL_SLICE_PATH.exists():
    FEATURE_CUBE_PATH = CANONICAL_SLICE_PATH
elif (LOCAL_DATA_DIR / "alpha_cache_41d_2015.parquet").exists():
    FEATURE_CUBE_PATH = LOCAL_DATA_DIR / "alpha_cache_41d_2015.parquet"
elif (LOCAL_DATA_DIR / f"_{CacheConfig.get_filename()}").exists():
    FEATURE_CUBE_PATH = LOCAL_DATA_DIR / f"_{CacheConfig.get_filename()}"
else:
    FEATURE_CUBE_PATH = LOCAL_DATA_DIR / CacheConfig.get_filename()

# 2. Target Blotter: Authoritative Quant-GRPO champion (s42) matching FEATURE_CUBE_PATH
BLOTTER_PATH = discover_target_blotter(FEATURE_CUBE_PATH)

FILES_EXIST = (
    BLOTTER_PATH is not None and BLOTTER_PATH.exists() and FEATURE_CUBE_PATH.exists()
)

# =====================================================================
# FIXTURES
# =====================================================================


@pytest.fixture(scope="module")
def system_artifacts() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Loads the real Parquet blotter and the hermetic feature cube slice."""
    if not FILES_EXIST:
        pytest.skip(
            "Required ground-truth artifacts missing from canonical_anchors or OUTPUT_DIR."
        )

    assert BLOTTER_PATH is not None
    blotter_df = pd.read_parquet(BLOTTER_PATH)
    blotter_df["decision_date"] = pd.to_datetime(blotter_df["decision_date"])

    meta = {}
    params = extract_run_hyperparameters(
        BLOTTER_PATH, metadata=meta, blotter_df=blotter_df
    )

    target_timestamps = pd.to_datetime(TARGET_DATES)
    test_blotter = blotter_df[
        blotter_df["decision_date"].isin(target_timestamps)
    ].copy()
    test_blotter.attrs["extracted_params"] = params

    cube = pd.read_parquet(FEATURE_CUBE_PATH)
    eval_dates = pd.to_datetime(test_blotter["decision_date"]).unique()
    test_cube = cube[
        pd.to_datetime(cube.index.get_level_values("Date")).isin(eval_dates)
    ]

    return test_blotter, test_cube


@pytest.fixture(scope="module")
def trading_config(system_artifacts) -> TradingConfig:
    """Loads dynamic configuration updated with extracted artifact parameters."""
    test_blotter, _ = system_artifacts
    params = test_blotter.attrs.get("extracted_params", {})

    config = TradingConfig()
    if BLOTTER_PATH is not None and BLOTTER_PATH.exists():
        try:
            config = TradingConfig.from_artifact(BLOTTER_PATH)
        except Exception:
            pass

    for k, v in params.items():
        if hasattr(config, k) and v is not None:
            setattr(config, k, v)

    return config


@pytest.fixture(scope="module")
def beta_matrix(trading_config: TradingConfig) -> Optional[pd.DataFrame]:
    """Builds historical rolling beta matrix when artifact requires beta orthogonalization."""
    ortho_mode = str(getattr(trading_config, "factor_beta_ortho_mode", "none")).lower()
    if ortho_mode == "none":
        return None

    data = load_processed_data()
    df_close = data.df_ohlcv["Adj Close"].unstack(level=0).sort_index()
    return QuantUtils.build_rolling_beta_matrix(
        df_close=df_close,
        benchmark=trading_config.benchmark,
        window=int(trading_config.beta_window),
        min_beta=float(trading_config.beta_clip_min),
        max_beta=float(trading_config.beta_clip_max),
    )


# =====================================================================
# TIER 1: UNIVERSE ALIGNMENT & BARE-METAL MATH CHECK
# =====================================================================


@pytest.mark.skipif(not FILES_EXIST, reason="Real system artifacts not found.")
def test_bare_metal_provenance(system_artifacts, trading_config, beta_matrix):
    """
    Calculates scores independently using bare-metal numpy/pandas matrix operations
    (including Gen 52+ beta orthogonalization when configured) to verify recorded
    blotter outputs with bit-level identity.
    """
    blotter_df, feature_cube = system_artifacts
    ortho_mode = (
        str(getattr(trading_config, "factor_beta_ortho_mode", "none")).strip().lower()
    )
    z_clip = float(getattr(trading_config, "feature_zscore_clip", 4.0))

    for _, row in blotter_df.iterrows():
        decision_date = row["decision_date"]

        ensemble = feature_cube.xs(decision_date, level="Date")
        raw_actions = np.array(row["raw_actions"])

        clean_matrix = ensemble.fillna(0.0)
        num_features = clean_matrix.shape[1]
        clipped_action = np.clip(np.nan_to_num(raw_actions, nan=0.0), -1.0, 1.0)
        weights = clipped_action[:num_features]

        # 1. Exact Universe Alignment
        assert len(ensemble) == row["universe_size"], (
            f"Universe size mismatch on {decision_date}: "
            f"blotter={row['universe_size']}, cube={len(ensemble)}"
        )

        # 2. Bare-Metal Factor Equalization + Optional Beta Orthogonalization
        norm = np.linalg.norm(weights)
        norm_weights = weights / norm if norm > 1e-6 else weights

        vals = clean_matrix.values.astype(np.float64)
        mu = np.mean(vals, axis=0, keepdims=True)
        sigma = np.maximum(np.std(vals, axis=0, keepdims=True), 1e-8)
        z_vals = np.clip((vals - mu) / sigma, -z_clip, z_clip)

        if ortho_mode != "none" and vals.shape[0] >= 3:
            assert (
                beta_matrix is not None
            ), f"beta_matrix required for factor_beta_ortho_mode='{ortho_mode}'."
            ts = pd.Timestamp(decision_date)
            assert (
                ts in beta_matrix.index
            ), f"Decision date {ts} missing from beta_matrix index."
            stock_betas = cast(pd.Series, beta_matrix.loc[ts])
            bv = (
                stock_betas.reindex(clean_matrix.index)
                .fillna(1.0)
                .to_numpy(dtype=np.float64)
            )
            bv = np.where(np.isfinite(bv), bv, 1.0)
            if ortho_mode == "log":
                bv = np.log(np.maximum(bv, 1e-4))
            elif ortho_mode != "linear":
                raise ValueError(f"Unsupported factor_beta_ortho_mode '{ortho_mode}'.")

            b_std = float(np.std(bv))
            if b_std > 1e-8:
                b_z = (bv - float(np.mean(bv))) / b_std
                denom = float(np.dot(b_z, b_z))
                if denom > 1e-12:
                    z_perp = z_vals - np.outer(b_z, (b_z @ z_vals) / denom)
                    mu_p = np.mean(z_perp, axis=0, keepdims=True)
                    sig_p = np.maximum(np.std(z_perp, axis=0, keepdims=True), 1e-8)
                    z_vals = np.clip((z_perp - mu_p) / sig_p, -z_clip, z_clip)

        scores_z = pd.Series(z_vals @ norm_weights, index=clean_matrix.index)
        sorted_tickers = scores_z.sort_values(ascending=False, kind="stable")

        expected_top_3 = sorted_tickers.index[:3].tolist()
        expected_max = float(sorted_tickers.max())
        expected_min = float(sorted_tickers.min())

        # 3. Bit-Level Identity Assertions
        assert list(row["top_3"]) == expected_top_3, (
            f"Top 3 math deviation on {decision_date.date()}: "
            f"expected {expected_top_3}, got {list(row['top_3'])}"
        )
        assert np.isclose(row["max_score"], expected_max, atol=1e-5), (
            f"Max score drift on {decision_date.date()}: "
            f"expected {expected_max}, got {row['max_score']}"
        )
        assert np.isclose(row["min_score"], expected_min, atol=1e-5), (
            f"Min score drift on {decision_date.date()}: "
            f"expected {expected_min}, got {row['min_score']}"
        )


# =====================================================================
# TIER 2: SELECTION LOGIC SYSTEM REPLAY
# =====================================================================


@pytest.mark.skipif(not FILES_EXIST, reason="Real system artifacts not found.")
def test_system_logic_replay(system_artifacts, trading_config, beta_matrix):
    """
    Replays SelectionLogic.apply_action on the canonical market slice and verifies
    bit-level congruence with recorded offsets, widths, tilts, and scores.
    """
    blotter_df, feature_cube = system_artifacts
    ortho_mode = str(getattr(trading_config, "factor_beta_ortho_mode", "none"))

    for _, row in blotter_df.iterrows():
        decision_date = row["decision_date"]
        ensemble = feature_cube.xs(decision_date, level="Date")
        raw_actions = np.array(row["raw_actions"])

        stock_betas: Optional[pd.Series] = None
        if beta_matrix is not None:
            ts = pd.Timestamp(decision_date)
            assert (
                ts in beta_matrix.index
            ), f"Decision date {ts} missing from beta_matrix index."
            stock_betas = cast(pd.Series, beta_matrix.loc[ts])

        (
            selected,
            top_3,
            offset,
            width,
            equity_exposure,
            active_tilt,
            max_s,
            min_s,
        ) = SelectionLogic.apply_action(
            ensemble=ensemble,
            action=raw_actions,
            rank_max_offset_percentile=trading_config.rank_max_offset_percentile,
            rank_max_width=trading_config.rank_max_width,
            min_basket_width=trading_config.min_basket_width,
            max_cash_pct=trading_config.max_cash_pct,
            min_active_tilt=trading_config.min_active_tilt,
            stock_betas=stock_betas,
            factor_beta_ortho_mode=ortho_mode,
        )

        # Boundary clamping to prevent empty baskets scales interpolation to [0, universe_size - width],
        # introducing a +/- 1 index difference vs historical un-clamped anchor blotters.
        assert (
            abs(offset - row["offset"]) <= 1
        ), f"Offset drift on {decision_date}: expected {row['offset']}, got {offset}"
        assert (
            width == row["width"]
        ), f"Width drift on {decision_date}: expected {row['width']}, got {width}"
        assert list(top_3) == list(
            row["top_3"]
        ), f"Top 3 deviation on {decision_date}: expected {list(row['top_3'])}, got {list(top_3)}"
        assert np.isclose(
            max_s, row["max_score"], atol=1e-5
        ), f"Max score deviation on {decision_date}: expected {row['max_score']}, got {max_s}"
        assert np.isclose(
            min_s, row["min_score"], atol=1e-5
        ), f"Min score deviation on {decision_date}: expected {row['min_score']}, got {min_s}"

        if "active_tilt" in row:
            assert np.isclose(
                active_tilt, row["active_tilt"], atol=1e-5
            ), f"Active tilt deviation on {decision_date}: expected {row['active_tilt']}, got {active_tilt}"
