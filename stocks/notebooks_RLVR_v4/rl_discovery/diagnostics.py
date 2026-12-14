"""
Consolidated Quant-GRPO Diagnostics & Counterfactual Dashboard Module.
Provides standardized Dev-OOS firewalled loading, institutional/learning-health
scorecards, training trajectory plots, behavioral geometry, and counterfactual
replay hooks for single-cell notebook execution.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.dates as mdates
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from core.logic import SelectionLogic
from core.paths import LOCAL_DATA_DIR, OUTPUT_DIR
from core.quant import QuantUtils
from core.settings import CacheConfig, TradingConfig
from data_pipeline.loader import load_processed_data
from data_pipeline.utils import get_master_trading_calendar
from rl_discovery.adapter import make_eval_env
from rl_discovery.agent import AbsoluteZeroAgent
from rl_discovery.validator import AgentEvaluator
from run_walk_forward import (
    CHUNK_SPECS,
    DEV_OOS_END_DATE,
    DEV_OOS_MAX_CHUNK,
    _cosine_similarity,
    _flatten_actor_mean,
    compute_institutional_metrics,
    compute_institutional_scorecard,
    compute_learning_health_summary,
    merge_frozen_c0_per_seed,
    stitch_continuous_blotters,
    synthesize_ex_post_blend,
)

DEFAULT_SEEDS: Tuple[int, ...] = (42, 101, 777, 26, 115, 655)
SUB_BATCH_SEEDS: Dict[str, Tuple[int, ...]] = {
    "a": (42, 101, 777),
    "b": (26, 115, 655),
}
SEED_COLORS: Dict[int, str] = {
    42: "#1f77b4",
    101: "#ff7f0e",
    777: "#2ca02c",
    26: "#9467bd",
    115: "#8c564b",
    655: "#d62728",
}
GEN_COLORS: Tuple[str, ...] = (
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#8c564b",
)

_MARKET_CACHE: Dict[Tuple[Any, ...], "MarketContext"] = {}


@dataclass
class MarketContext:
    """Lazy-loaded market, feature, beta, and IVol context for counterfactual replay."""

    config: TradingConfig
    feature_cube: pd.DataFrame
    df_ohlcv: pd.DataFrame
    df_close: pd.DataFrame
    macro_df: pd.DataFrame
    trading_calendar: pd.DatetimeIndex
    simple_ret_matrix: pd.DataFrame
    beta_matrix: pd.DataFrame
    ivol_63_wide: pd.DataFrame
    obs_dim: int
    action_dim: int


@dataclass
class CounterfactualVariant:
    """Declarative counterfactual configuration for replaying frozen checkpoints."""

    label: str
    wrap_agent: Optional[Callable[[AbsoluteZeroAgent], nn.Module]] = None
    selection_hook: Optional[Callable[..., Tuple[Any, ...]]] = None
    config_overrides: Dict[str, Any] = field(default_factory=dict)


class ZeroOffsetAgent(nn.Module):
    """Forces offset control dimension (-4) to -1.0 (rank offset = 0) at inference."""

    def __init__(self, base_agent: AbsoluteZeroAgent) -> None:
        super().__init__()
        self.base_agent = base_agent

    def get_deterministic_action(self, x: torch.Tensor) -> torch.Tensor:
        act = self.base_agent.get_deterministic_action(x).clone()
        act[..., -4] = -1.0
        return act


def _in_ipython() -> bool:
    try:
        import IPython

        fn = getattr(IPython, "get_ipython", None)
        return callable(fn) and fn() is not None
    except Exception:
        return False


def _fmt_opt(val: Any, fmt: str = "{:.3f}", scale: float = 1.0) -> str:
    if val is None:
        return "N/A"
    try:
        fval = float(val) * scale
    except (TypeError, ValueError):
        return "N/A"
    if not np.isfinite(fval):
        return "N/A"
    return fmt.format(fval)


def _render_table(
    df: pd.DataFrame,
    title: Optional[str] = None,
    float_fmt: str = "{:.4f}",
) -> None:
    if title:
        print(f"\n=== {title} ===")
    if df.empty:
        print("(empty)")
        return
    if _in_ipython():
        from IPython.display import display

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols:
            fmt_map: Dict[Any, Any] = {
                c: (
                    "{:.0f}"
                    if pd.api.types.is_integer_dtype(df[c].dtype)
                    else float_fmt
                )
                for c in num_cols
            }
            display(df.style.format(fmt_map, na_rep="—"))
        else:
            display(df)
    else:
        print(df.round(4).to_string())


def _finalize_figure(fig: Figure, render: bool) -> Figure:
    fig.tight_layout()
    if render:
        plt.show()
        plt.close(fig)
    return fig


def _to_ticker_list(val: Any) -> List[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    if isinstance(val, np.ndarray):
        return [str(x) for x in val.tolist() if x is not None and str(x) != ""]
    if isinstance(val, (list, tuple, set)):
        return [str(x) for x in val if x is not None and str(x) != ""]
    if isinstance(val, str):
        cleaned = val.strip()
        if not cleaned or cleaned == "[]":
            return []
        if cleaned.startswith("[") and cleaned.endswith("]"):
            cleaned = cleaned[1:-1]
        return [x.strip().strip("'\"") for x in cleaned.split(",") if x.strip()]
    return []


def clear_market_cache() -> None:
    """Clears cached market matrices from memory."""
    _MARKET_CACHE.clear()


def discover_generations(output_dir: Path = OUTPUT_DIR) -> List[int]:
    """Discovers all generation IDs present across blotters or checkpoint folders."""
    gens: set[int] = set()
    if output_dir.exists():
        for p in output_dir.glob("blotter_continuous_*_gen*.parquet"):
            m = re.search(r"gen(\d+)", p.name, re.IGNORECASE)
            if m:
                gens.add(int(m.group(1)))
    ckpt_root = output_dir / "model_checkpoints"
    if ckpt_root.exists():
        for p in ckpt_root.glob("walk_forward_gen*"):
            m = re.search(r"gen(\d+)", p.name, re.IGNORECASE)
            if m:
                gens.add(int(m.group(1)))
    return sorted(gens)


def resolve_ckpt_path(
    gen: int,
    chunk_id: int,
    seed: int,
    output_dir: Path = OUTPUT_DIR,
) -> Optional[Path]:
    """Resolves champion checkpoint prioritizing active sub-batch folders over unified copy."""
    ckpt_root = output_dir / "model_checkpoints"
    sub_key = "a" if seed in SUB_BATCH_SEEDS["a"] else "b"
    fname = f"model_chunk{chunk_id}_s{seed}_champion.pt"
    candidates = [
        ckpt_root / f"walk_forward_gen{gen}_sub_{sub_key}" / fname,
        ckpt_root / f"walk_forward_gen{gen}" / fname,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def resolve_blotter_path(
    gen: int,
    seed: Optional[int] = None,
    output_dir: Path = OUTPUT_DIR,
) -> Optional[Path]:
    """Resolves seed or master blend blotter path with canonical_anchors fallback."""
    fname = (
        f"blotter_continuous_s{seed}_gen{gen}.parquet"
        if seed is not None
        else f"blotter_continuous_ex_post_blend_gen{gen}.parquet"
    )
    for cand in (output_dir / fname, output_dir / "canonical_anchors" / fname):
        if cand.is_file():
            return cand
    return None


def resolve_metadata(
    gen: int,
    output_dir: Path = OUTPUT_DIR,
) -> Dict[str, Any]:
    """Loads unified or merged sub-batch run_metadata.json for a generation."""
    ckpt_root = output_dir / "model_checkpoints"
    unified_candidates = [
        ckpt_root / f"walk_forward_gen{gen}" / "run_metadata.json",
        output_dir / "canonical_anchors" / f"run_metadata_gen{gen}.json",
    ]
    sub_metas: Dict[str, Dict[str, Any]] = {}
    for sub_key in ("a", "b"):
        p_sub = ckpt_root / f"walk_forward_gen{gen}_sub_{sub_key}" / "run_metadata.json"
        if p_sub.is_file():
            sub_metas[sub_key] = json.loads(p_sub.read_text(encoding="utf-8"))

    for up in unified_candidates:
        if up.is_file():
            meta = json.loads(up.read_text(encoding="utf-8"))
            if sub_metas and not meta.get("learning_health", {}).get(
                "frozen_c0_counterfactual"
            ):
                _merge_sub_c0_into_meta(meta, sub_metas)
            return meta

    if sub_metas:
        ref = dict(sub_metas.get("a") or sub_metas.get("b") or {})
        _merge_sub_c0_into_meta(ref, sub_metas)
        return ref

    return {}


def _merge_sub_c0_into_meta(
    meta: Dict[str, Any],
    sub_metas: Dict[str, Dict[str, Any]],
) -> None:
    merged_per_seed: Dict[str, Any] = {}
    for sm in sub_metas.values():
        per_seed = (
            sm.get("learning_health", {})
            .get("frozen_c0_counterfactual", {})
            .get("per_seed", {})
        )
        for k, v in per_seed.items():
            merged_per_seed[str(k)] = v
    if not merged_per_seed:
        return
    lh = meta.setdefault("learning_health", {})
    lh["frozen_c0_counterfactual"] = merge_frozen_c0_per_seed(
        merged_per_seed, compact=False
    )


def resolve_config_for_gen(
    gen: int,
    output_dir: Path = OUTPUT_DIR,
    meta: Optional[Dict[str, Any]] = None,
) -> TradingConfig:
    """Reconstructs TradingConfig from run metadata or Chunk 0 checkpoint."""
    cfg = TradingConfig()
    meta_obj = meta if meta is not None else resolve_metadata(gen, output_dir)
    tc = meta_obj.get("trading_config", {})
    if isinstance(tc, dict) and tc:
        for k, v in tc.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg

    for s in DEFAULT_SEEDS:
        ckpt_p = resolve_ckpt_path(gen, 0, s, output_dir)
        if ckpt_p is not None:
            return TradingConfig.from_artifact(ckpt_p)
    return cfg


def slice_and_rebase_blotter(
    df: pd.DataFrame,
    start_date: Optional[Union[str, pd.Timestamp]] = None,
    end_date: Optional[Union[str, pd.Timestamp]] = None,
    dates: Optional[pd.DatetimeIndex] = None,
) -> pd.DataFrame:
    """Slices a blotter by date bounds or exact index and recomputes geometric equity."""
    if df.empty:
        return df.copy()
    sub = df.copy()
    dt_col = pd.to_datetime(sub["date"])
    mask = pd.Series(True, index=sub.index)
    if dates is not None:
        mask &= dt_col.isin(dates)
    if start_date is not None:
        mask &= dt_col >= pd.Timestamp(start_date)
    if end_date is not None:
        mask &= dt_col <= pd.Timestamp(end_date)

    sub = sub.loc[mask].copy()
    if sub.empty:
        return sub.reset_index(drop=True)

    sub["_dt_sort"] = pd.to_datetime(sub["date"])
    sub = sub.sort_values("_dt_sort").drop(columns=["_dt_sort"]).reset_index(drop=True)
    net = sub["net_daily_simple_ret"].to_numpy(dtype=float)
    bm = sub["bm_daily_simple_ret"].to_numpy(dtype=float)
    eq = np.cumprod(1.0 + net)
    bm_eq = np.cumprod(1.0 + bm)
    sub["agent_equity"] = eq
    sub["bm_equity"] = bm_eq
    sub["alpha_equity"] = eq / np.maximum(bm_eq, 1e-8)
    return sub


def compute_ensemble_stats(
    df_blend: pd.DataFrame,
    seed_blotters: Dict[int, pd.DataFrame],
) -> Dict[str, Any]:
    """Computes blend metrics, per-seed metrics, DivRatio, std(Sharpe), and 5-gate verdict."""
    bundle = compute_institutional_scorecard(
        df_blend=df_blend,
        seed_blotters=seed_blotters,
    )
    sc = bundle["scorecard"]
    return {
        "blend": bundle["blend_metrics"],
        "seeds": bundle["seed_metrics"],
        "div_ratio": bundle["diversification_ratio"],
        "std_sharpe": bundle["seed_sharpe_std"],
        "gates": {
            "consistency": sc["gate_multi_seed_consistency"]["pass"],
            "ir": sc["gate_information_ratio"]["pass"],
            "mdd": sc["gate_drawdown_defense"]["pass"],
            "beta": sc["gate_beta_discipline"]["pass"],
            "div": sc["gate_ensemble_synergy"]["pass"],
        },
        "gates_passed": bundle["gates_passed"],
        "verdict": bundle["verdict"],
    }


def load_gen_artifacts(
    gen: int,
    dev_oos_only: bool = True,
    seeds: Optional[Sequence[int]] = None,
    output_dir: Path = OUTPUT_DIR,
) -> Dict[str, Any]:
    """Loads blotters, metadata, config, and chunk specs for a generation with Dev-OOS firewall."""
    meta = resolve_metadata(gen, output_dir)
    config = resolve_config_for_gen(gen, output_dir, meta=meta)

    raw_specs = meta.get("chunk_specs")
    chunk_specs = (
        list(raw_specs)
        if isinstance(raw_specs, list) and raw_specs
        else list(CHUNK_SPECS)
    )
    if dev_oos_only:
        chunk_specs = [
            c for c in chunk_specs if int(c["chunk_id"]) <= DEV_OOS_MAX_CHUNK
        ]

    target_seeds = list(seeds) if seeds is not None else list(DEFAULT_SEEDS)
    seed_blotters: Dict[int, pd.DataFrame] = {}
    missing_explicit: List[int] = []

    for s in target_seeds:
        bp = resolve_blotter_path(gen, seed=s, output_dir=output_dir)
        if bp is None:
            if seeds is not None:
                missing_explicit.append(s)
            continue
        df_s = pd.read_parquet(bp)
        df_s = slice_and_rebase_blotter(
            df_s, end_date=DEV_OOS_END_DATE if dev_oos_only else None
        )
        seed_blotters[s] = df_s

    if missing_explicit:
        raise FileNotFoundError(
            f"Missing Gen {gen} blotters for requested seeds {missing_explicit} under {output_dir}."
        )

    if seed_blotters:
        if len(seed_blotters) < len(DEFAULT_SEEDS) and seeds is None:
            print(
                f"⚠️ Gen {gen}: loaded {len(seed_blotters)}/{len(DEFAULT_SEEDS)} seed blotters "
                f"({sorted(seed_blotters.keys())})."
            )
        df_blend = synthesize_ex_post_blend(seed_blotters)
        df_blend = slice_and_rebase_blotter(
            df_blend, end_date=DEV_OOS_END_DATE if dev_oos_only else None
        )
    else:
        bp_blend = resolve_blotter_path(gen, seed=None, output_dir=output_dir)
        if bp_blend is None:
            raise FileNotFoundError(
                f"No Gen {gen} seed or blend blotters found under {output_dir}."
            )
        df_blend = pd.read_parquet(bp_blend)
        df_blend = slice_and_rebase_blotter(
            df_blend, end_date=DEV_OOS_END_DATE if dev_oos_only else None
        )

    active_seeds = sorted(seed_blotters.keys()) if seed_blotters else target_seeds
    return {
        "gen": int(gen),
        "meta": meta,
        "config": config,
        "chunk_specs": chunk_specs,
        "chunk_ids": [int(c["chunk_id"]) for c in chunk_specs],
        "seeds": active_seeds,
        "seed_blotters": seed_blotters,
        "df_blend": df_blend,
        "dev_oos_only": bool(dev_oos_only),
    }


def load_market_context(
    config: Optional[TradingConfig] = None,
    force_reload: bool = False,
) -> MarketContext:
    """Loads and caches feature cube, OHLCV, forward returns, rolling beta, and IVol_63."""
    cfg = config or TradingConfig()
    cache_name = CacheConfig.get_filename()
    key = (
        cache_name,
        str(cfg.benchmark),
        str(cfg.calendar_ticker),
        int(cfg.beta_window),
        float(cfg.beta_clip_min),
        float(cfg.beta_clip_max),
    )
    if not force_reload and key in _MARKET_CACHE:
        return _MARKET_CACHE[key]

    data = load_processed_data()
    df_ohlcv = data.df_ohlcv
    macro_df = data.macro_df
    df_close = df_ohlcv["Adj Close"].unstack(level=0).sort_index()
    master_cal = get_master_trading_calendar(df_ohlcv, cfg.calendar_ticker)

    feature_cube = pd.read_parquet(LOCAL_DATA_DIR / cache_name)
    valid_dates = set(feature_cube.index.get_level_values("Date").unique())
    trading_calendar = master_cal[master_cal.isin(valid_dates)]

    simple_ret_matrix = df_close.pct_change(1, fill_method=None).shift(-1)
    simple_ret_matrix["CASH"] = 0.0

    hist_rets = df_close.pct_change(1, fill_method=None)
    bm_rets = hist_rets[cfg.benchmark]
    beta_matrix = QuantUtils.build_rolling_beta_matrix(
        df_close=df_close,
        benchmark=cfg.benchmark,
        window=cfg.beta_window,
        min_beta=cfg.beta_clip_min,
        max_beta=cfg.beta_clip_max,
    )
    ivol_raw = QuantUtils.calculate_rolling_ivol(hist_rets, bm_rets, window=63)
    ivol_63_wide = (
        ivol_raw if isinstance(ivol_raw, pd.DataFrame) else pd.DataFrame(ivol_raw)
    )

    obs_dim = 3 * feature_cube.shape[1] + len(macro_df.columns)
    action_dim = feature_cube.shape[1] + 4

    ctx = MarketContext(
        config=cfg,
        feature_cube=feature_cube,
        df_ohlcv=df_ohlcv,
        df_close=df_close,
        macro_df=macro_df,
        trading_calendar=trading_calendar,
        simple_ret_matrix=simple_ret_matrix,
        beta_matrix=beta_matrix,
        ivol_63_wide=ivol_63_wide,
        obs_dim=obs_dim,
        action_dim=action_dim,
    )
    _MARKET_CACHE[key] = ctx
    return ctx


def _align_bundles(
    bundles: Dict[int, Dict[str, Any]],
) -> Tuple[pd.DatetimeIndex, Dict[int, Dict[str, Any]]]:
    common_idx: Optional[pd.DatetimeIndex] = None
    for b in bundles.values():
        idx = pd.DatetimeIndex(pd.to_datetime(b["df_blend"]["date"])).sort_values()
        common_idx = idx if common_idx is None else common_idx.intersection(idx)
    if common_idx is None or len(common_idx) == 0:
        raise ValueError("Zero overlapping dates across requested generations.")

    aligned: Dict[int, Dict[str, Any]] = {}
    ref_bm: Optional[np.ndarray] = None
    ref_gen: Optional[int] = None

    for g, b in bundles.items():
        df_b = slice_and_rebase_blotter(b["df_blend"], dates=common_idx)
        bm_arr = df_b["bm_daily_simple_ret"].to_numpy(dtype=float)
        if ref_bm is None:
            ref_bm = bm_arr
            ref_gen = g
        else:
            np.testing.assert_allclose(
                bm_arr,
                ref_bm,
                atol=1e-7,
                err_msg=f"Benchmark return mismatch between Gen {ref_gen} and Gen {g}.",
            )
        sb_al = {
            s: slice_and_rebase_blotter(df_s, dates=common_idx)
            for s, df_s in b["seed_blotters"].items()
        }
        stats = compute_ensemble_stats(df_b, sb_al)
        aligned[g] = {
            **b,
            "df_blend": df_b,
            "seed_blotters": sb_al,
            "stats": stats,
        }
    return common_idx, aligned


def report_generation(
    gens: Optional[Sequence[int]] = None,
    baseline_gen: Optional[int] = None,
    dev_oos_only: bool = True,
    seeds: Optional[Sequence[int]] = None,
    output_dir: Path = OUTPUT_DIR,
    render: bool = True,
) -> Dict[str, Any]:
    """Renders aligned head-to-head scorecard, per-chunk/yearly tables, and 1x3 performance plots."""
    if gens is None:
        avail = discover_generations(output_dir)
        if not avail:
            raise FileNotFoundError(f"No generations found in {output_dir}.")
        target_gens = avail[-2:] if len(avail) >= 2 else avail[-1:]
    else:
        target_gens = [int(g) for g in gens]

    raw_bundles = {
        g: load_gen_artifacts(
            g, dev_oos_only=dev_oos_only, seeds=seeds, output_dir=output_dir
        )
        for g in target_gens
    }
    common_idx, aligned = _align_bundles(raw_bundles)

    base_g = baseline_gen if baseline_gen in aligned else target_gens[0]
    base_bm = aligned[base_g]["stats"]["blend"]
    base_std = aligned[base_g]["stats"]["std_sharpe"]
    base_div = aligned[base_g]["stats"]["div_ratio"]
    bm_ticker = aligned[target_gens[-1]]["config"].benchmark

    start_s = common_idx.min().strftime("%Y-%m-%d")
    end_s = common_idx.max().strftime("%Y-%m-%d")

    summary_rows: List[Dict[str, Any]] = []
    for g in target_gens:
        st = aligned[g]["stats"]
        m = st["blend"]
        summary_rows.append(
            {
                "Gen": f"Gen {g}",
                "N": m["sessions"],
                "Window": f"{start_s}..{end_s}",
                "TotRet%": m["total_return"] * 100.0,
                f"{bm_ticker}%": m["bm_total_return"] * 100.0,
                "Exc%": m["excess_return"] * 100.0,
                "Sharpe": m["sharpe_ratio"],
                "IR": m["information_ratio"],
                "dIR": m["information_ratio"] - base_bm["information_ratio"],
                "MDD%": m["max_drawdown"] * 100.0,
                "Beta": m["beta"],
                "DivR": st["div_ratio"],
                "dDivR": st["div_ratio"] - base_div,
                "std(Sh)": st["std_sharpe"],
                "d_std(Sh)": st["std_sharpe"] - base_std,
                "Gates": f"{st['gates_passed']}/5",
                "Verdict": st["verdict"],
            }
        )
    summary_df = pd.DataFrame(summary_rows).set_index("Gen")

    ref_specs = aligned[target_gens[-1]]["chunk_specs"]
    chunk_rows: List[Dict[str, Any]] = []
    for spec in ref_specs:
        cid = int(spec["chunk_id"])
        d0 = pd.Timestamp(spec["deploy_start"])
        raw_d1 = spec.get("deploy_end")
        d1 = pd.Timestamp(raw_d1) if raw_d1 is not None else common_idx.max()
        if dev_oos_only:
            d1 = min(d1, pd.Timestamp(DEV_OOS_END_DATE))
        sub_idx = common_idx[(common_idx >= d0) & (common_idx <= d1)]
        if len(sub_idx) < 2:
            continue
        rng_str = f"{sub_idx.min().strftime('%Y-%m-%d')}..{sub_idx.max().strftime('%Y-%m-%d')}"
        for g in target_gens:
            sub_b = slice_and_rebase_blotter(aligned[g]["df_blend"], dates=sub_idx)
            m = compute_institutional_metrics(sub_b)
            chunk_rows.append(
                {
                    "Chunk": f"C{cid}",
                    "Gen": f"Gen {g}",
                    "N": m["sessions"],
                    "Range": rng_str,
                    "TotRet%": m["total_return"] * 100.0,
                    f"{bm_ticker}%": m["bm_total_return"] * 100.0,
                    "Exc%": m["excess_return"] * 100.0,
                    "Sharpe": m["sharpe_ratio"],
                    "IR": m["information_ratio"],
                    "MDD%": m["max_drawdown"] * 100.0,
                    "Beta": m["beta"],
                }
            )
    chunk_df = (
        pd.DataFrame(chunk_rows).set_index(["Chunk", "Gen"])
        if chunk_rows
        else pd.DataFrame()
    )

    yearly_rows: List[Dict[str, Any]] = []
    years = sorted(pd.DatetimeIndex(common_idx).year.unique().tolist())
    for yr in years:
        sub_idx = common_idx[pd.DatetimeIndex(common_idx).year == yr]
        if len(sub_idx) < 2:
            continue
        for g in target_gens:
            sub_b = slice_and_rebase_blotter(aligned[g]["df_blend"], dates=sub_idx)
            m = compute_institutional_metrics(sub_b)
            yearly_rows.append(
                {
                    "Year": yr,
                    "Gen": f"Gen {g}",
                    "N": m["sessions"],
                    "TotRet%": m["total_return"] * 100.0,
                    f"{bm_ticker}%": m["bm_total_return"] * 100.0,
                    "Exc%": m["excess_return"] * 100.0,
                    "Sharpe": m["sharpe_ratio"],
                    "IR": m["information_ratio"],
                    "MDD%": m["max_drawdown"] * 100.0,
                    "Beta": m["beta"],
                }
            )
    yearly_df = (
        pd.DataFrame(yearly_rows).set_index(["Year", "Gen"])
        if yearly_rows
        else pd.DataFrame()
    )

    seed_rows: List[Dict[str, Any]] = []
    for g in target_gens:
        for s, m in sorted(aligned[g]["stats"]["seeds"].items()):
            seed_rows.append(
                {
                    "Gen": f"Gen {g}",
                    "Seed": s,
                    "TotRet%": m["total_return"] * 100.0,
                    "Exc%": m["excess_return"] * 100.0,
                    "Sharpe": m["sharpe_ratio"],
                    "IR": m["information_ratio"],
                    "MDD%": m["max_drawdown"] * 100.0,
                    "Beta": m["beta"],
                }
            )
    seed_df = (
        pd.DataFrame(seed_rows).set_index(["Gen", "Seed"])
        if seed_rows
        else pd.DataFrame()
    )

    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))

    ref_df = aligned[target_gens[0]]["df_blend"]
    dates_plot = pd.to_datetime(ref_df["date"])
    w_bm = ref_df["bm_equity"].to_numpy(dtype=float)
    axes[0].plot(
        dates_plot, w_bm, label=bm_ticker, color="black", linestyle="--", lw=1.5
    )

    for idx_g, g in enumerate(target_gens):
        col = GEN_COLORS[idx_g % len(GEN_COLORS)]
        df_g = aligned[g]["df_blend"]
        w_p = df_g["agent_equity"].to_numpy(dtype=float)
        axes[0].plot(dates_plot, w_p, label=f"Gen {g}", color=col, lw=1.8)
        axes[1].plot(
            dates_plot,
            w_p / np.maximum(w_bm, 1e-8),
            label=f"Gen {g} / {bm_ticker}",
            color=col,
            lw=1.8,
        )

    for spec in ref_specs:
        ds = pd.Timestamp(spec["deploy_start"])
        if common_idx.min() <= ds <= common_idx.max():
            axes[0].axvline(ds, color="gray", ls=":", lw=1.0)
            axes[1].axvline(ds, color="gray", ls=":", lw=1.0)

    scope_lbl = "Dev-OOS" if dev_oos_only else "Full-OOS"
    axes[0].set_title(f"Aligned {scope_lbl} Wealth ({len(common_idx)}d <= {end_s})")
    axes[0].legend(fontsize=8)
    axes[1].axhline(1.0, color="black", lw=0.8, ls="--")
    axes[1].set_title(f"Relative Alpha Wealth (Portfolio / {bm_ticker})")
    axes[1].legend(fontsize=8)
    for ax in axes[:2]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", rotation=25)

    if not chunk_df.empty:
        piv_unstacked = chunk_df["IR"].unstack("Gen")
        if isinstance(piv_unstacked, pd.DataFrame):
            gen_cols = [
                f"Gen {g}" for g in target_gens if f"Gen {g}" in piv_unstacked.columns
            ]
            piv_ir = piv_unstacked[gen_cols]
            piv_ir.plot(
                kind="bar",
                ax=axes[2],
                color=[GEN_COLORS[i % len(GEN_COLORS)] for i in range(len(gen_cols))],
            )
        axes[2].axhline(0.0, color="black", lw=0.8)
        axes[2].axhline(0.5, color="green", lw=0.9, ls="--", label="IR Gate 0.50")
        axes[2].set_title(f"Per-Chunk {scope_lbl} Information Ratio")
        axes[2].tick_params(axis="x", rotation=0)
        axes[2].legend(fontsize=8)

    if render:
        _render_table(
            summary_df,
            f"ALIGNED {scope_lbl.upper()} HEAD-TO-HEAD ({start_s} -> {end_s})",
            float_fmt="{:.3f}",
        )
        if not chunk_df.empty:
            _render_table(
                chunk_df, f"PER-CHUNK {scope_lbl.upper()} BREAKDOWN", float_fmt="{:.3f}"
            )
        if not yearly_df.empty:
            _render_table(
                yearly_df,
                f"YEARLY {scope_lbl.upper()} BREAKDOWN",
                float_fmt="{:.3f}",
            )
        if not seed_df.empty:
            _render_table(
                seed_df, f"PER-SEED {scope_lbl.upper()} BREAKDOWN", float_fmt="{:.3f}"
            )

    _finalize_figure(fig, render=render)
    return {
        "common_dates": common_idx,
        "summary_df": summary_df,
        "chunk_df": chunk_df,
        "yearly_df": yearly_df,
        "seed_df": seed_df,
        "aligned": aligned,
        "fig": fig,
    }


def _collect_checkpoint_telemetry(
    gen: int,
    chunk_ids: Sequence[int],
    seeds: Sequence[int],
    seed_blotters: Dict[int, pd.DataFrame],
    chunk_specs: Sequence[Dict[str, Any]],
    output_dir: Path = OUTPUT_DIR,
) -> Tuple[pd.DataFrame, Dict[Tuple[int, int], Dict[str, Any]], Dict[int, float]]:
    deploy_ir_map: Dict[int, float] = {}
    chunk_deploy_metrics: Dict[str, Dict[str, float]] = {}

    for s, df_s in seed_blotters.items():
        if not df_s.empty:
            deploy_ir_map[s] = compute_institutional_metrics(df_s)["information_ratio"]
            dates_s = pd.to_datetime(df_s["date"])
            for spec in chunk_specs:
                cid = int(spec["chunk_id"])
                d0 = pd.Timestamp(spec["deploy_start"])
                raw_d1 = spec.get("deploy_end")
                d1 = pd.Timestamp(raw_d1) if raw_d1 is not None else dates_s.max()
                sub = slice_and_rebase_blotter(df_s, start_date=d0, end_date=d1)
                if len(sub) > 1:
                    cm = compute_institutional_metrics(sub)
                    chunk_deploy_metrics[f"chunk{cid}_s{s}"] = {
                        "beta": float(cm["beta"]),
                        "information_ratio": float(cm["information_ratio"]),
                    }

    ckpt_rows: List[Dict[str, Any]] = []
    histories: Dict[Tuple[int, int], Dict[str, Any]] = {}

    for s in seeds:
        prev_vec: Optional[np.ndarray] = None
        for cid in chunk_ids:
            cp = resolve_ckpt_path(gen, cid, s, output_dir)
            if cp is None:
                continue
            payload = torch.load(cp, map_location="cpu", weights_only=False)
            sd = payload.get("model_state_dict", {})
            hist = payload.get("history", {})
            histories[(cid, s)] = hist

            vec = _flatten_actor_mean(sd)
            if prev_vec is not None and vec.size == prev_vec.size and vec.size > 0:
                rel_l2 = (
                    float(
                        np.linalg.norm(vec - prev_vec)
                        / max(float(np.linalg.norm(prev_vec)), 1e-12)
                    )
                    * 100.0
                )
                cos_drift = 1.0 - _cosine_similarity(prev_vec, vec)
            else:
                rel_l2 = np.nan
                cos_drift = np.nan
            if vec.size > 0:
                prev_vec = vec

            if "actor_logstd" in sd:
                ls = sd["actor_logstd"].detach().cpu().numpy().ravel()
                ls_min = float(np.min(ls))
                ls_max = float(np.max(ls))
                unpinned_pct = float(np.mean((ls > -1.999) & (ls < -0.201)) * 100.0)
            else:
                ls_min, ls_max, unpinned_pct = np.nan, np.nan, np.nan

            sc = payload.get("scaler_state", {})
            sc_cnt = int(round(sc.get("count", 0))) if isinstance(sc, dict) else 0
            ep = int(payload.get("epoch", -1))
            tot_ep = len(hist.get("epoch", [])) if isinstance(hist, dict) else ep

            c_key = f"chunk{cid}_s{s}"
            ckpt_rows.append(
                {
                    "Gen": gen,
                    "Chunk": cid,
                    "Seed": s,
                    "Epoch": ep,
                    "TotalEp": tot_ep,
                    "ValFit": payload.get("val_fitness", np.nan),
                    "ValIR": payload.get("val_ir", np.nan),
                    "ValResIR": payload.get("val_res_ir", np.nan),
                    "ValBeta": payload.get("val_beta", np.nan),
                    "ValEx%": (
                        float(payload["val_excess"]) * 100.0
                        if payload.get("val_excess") is not None
                        else np.nan
                    ),
                    "LogStdMin": ls_min,
                    "LogStdMax": ls_max,
                    "Unpinned%": unpinned_pct,
                    "ScalerCnt": sc_cnt,
                    "RelL2%_Prev": rel_l2,
                    "CosDrift_Prev": cos_drift,
                    "ChunkDepIR": chunk_deploy_metrics.get(c_key, {}).get(
                        "information_ratio", np.nan
                    ),
                    "FullDepIR": deploy_ir_map.get(s, np.nan),
                }
            )

    df_ckpt = pd.DataFrame(ckpt_rows)
    return df_ckpt, histories, deploy_ir_map


def report_learning_health(
    gen: int,
    baseline_gen: Optional[int] = None,
    dev_oos_only: bool = True,
    seeds: Optional[Sequence[int]] = None,
    output_dir: Path = OUTPUT_DIR,
    render: bool = True,
) -> Dict[str, Any]:
    """Audits Quant-GRPO learning health, Val-to-Deploy calibration, C0 epoch traps, and Frozen-C0."""
    art = load_gen_artifacts(
        gen, dev_oos_only=dev_oos_only, seeds=seeds, output_dir=output_dir
    )
    df_ckpt, histories, deploy_ir_map = _collect_checkpoint_telemetry(
        gen=gen,
        chunk_ids=art["chunk_ids"],
        seeds=art["seeds"],
        seed_blotters=art["seed_blotters"],
        chunk_specs=art["chunk_specs"],
        output_dir=output_dir,
    )

    base_ckpt = pd.DataFrame()
    if baseline_gen is not None:
        base_art = load_gen_artifacts(
            baseline_gen, dev_oos_only=dev_oos_only, seeds=seeds, output_dir=output_dir
        )
        base_ckpt, _, _ = _collect_checkpoint_telemetry(
            gen=baseline_gen,
            chunk_ids=base_art["chunk_ids"],
            seeds=base_art["seeds"],
            seed_blotters=base_art["seed_blotters"],
            chunk_specs=base_art["chunk_specs"],
            output_dir=output_dir,
        )

    ckpt_path_map: Dict[str, Path] = {}
    for cid in art["chunk_ids"]:
        for s in art["seeds"]:
            cp = resolve_ckpt_path(gen, cid, s, output_dir)
            if cp is not None:
                ckpt_path_map[f"chunk{cid}_s{s}"] = cp

    spec_by_id = {int(c["chunk_id"]): c for c in art["chunk_specs"]}
    chunk_deploy_metrics: Dict[str, Dict[str, float]] = {}
    if not df_ckpt.empty:
        for _, r in df_ckpt.iterrows():
            cid_i = int(r["Chunk"])
            seed_i = int(r["Seed"])
            c_key = f"chunk{cid_i}_s{seed_i}"
            spec_i = spec_by_id.get(cid_i, {})
            sub = slice_and_rebase_blotter(
                art["seed_blotters"][seed_i],
                start_date=spec_i.get("deploy_start"),
                end_date=spec_i.get("deploy_end"),
            )
            dep_b = (
                compute_institutional_metrics(sub)["beta"] if len(sub) > 1 else np.nan
            )
            chunk_deploy_metrics[c_key] = {
                "beta": float(dep_b),
                "information_ratio": float(r["ChunkDepIR"]),
            }

    fc0_data = (
        art["meta"].get("learning_health", {}).get("frozen_c0_counterfactual", {})
    )
    lh = compute_learning_health_summary(
        seed_blotters=art["seed_blotters"],
        checkpoint_paths=ckpt_path_map,
        seeds=art["seeds"],
        chunk_deploy_metrics=chunk_deploy_metrics,
        frozen_c0_data=fc0_data,
    )

    fc0_per_seed = fc0_data.get("per_seed", {})
    c0_diag_rows: List[Dict[str, Any]] = []
    for s in art["seeds"]:
        h0 = histories.get((0, s), {})
        vf = np.asarray(h0.get("val_fitness", []), dtype=float)
        vb = np.asarray(h0.get("val_beta", []), dtype=float)
        if len(vf) == 0:
            continue
        c0_row = df_ckpt[(df_ckpt["Chunk"] == 0) & (df_ckpt["Seed"] == s)]
        ch_ep = int(c0_row["Epoch"].iloc[0]) if not c0_row.empty else len(vf)
        idx_ch = max(0, min(ch_ep - 1, len(vf) - 1))
        fc0_s = fc0_per_seed.get(str(s), {})
        c0_diag_rows.append(
            {
                "Seed": s,
                "FullDepIR": deploy_ir_map.get(s, np.nan),
                "ChampEp": ch_ep,
                "ArgmaxFit": float(vf[idx_ch]),
                "MeanFit_26_50": float(np.mean(vf[25:50])) if len(vf) >= 50 else np.nan,
                "MeanFit_51_90": float(np.mean(vf[50:90])) if len(vf) >= 90 else np.nan,
                "Last5Fit": float(np.mean(vf[-5:])),
                "Last5ValBeta": float(np.mean(vb[-5:])) if len(vb) > 0 else np.nan,
                "ClipFrac_Last": float(h0.get("clip_fraction", [np.nan])[-1]),
                "RefKL_C1_End": float(
                    histories.get((1, s), {}).get("ref_kl", [np.nan])[-1]
                ),
                "RefKL_C2_End": float(
                    histories.get((2, s), {}).get("ref_kl", [np.nan])[-1]
                ),
                "FrozenC0_IR": fc0_s.get("ir_c0", np.nan),
                "WF_C12_IR": fc0_s.get("ir_wf", np.nan),
                "dIR_adapt": fc0_s.get("delta_ir_adapt", np.nan),
            }
        )
    c0_diag_df = (
        pd.DataFrame(c0_diag_rows).sort_values("FullDepIR", ascending=False)
        if c0_diag_rows
        else pd.DataFrame()
    )

    spearman_df = pd.DataFrame()
    if len(c0_diag_df) >= 4:
        corr_rows = []
        for col in [
            "ChampEp",
            "ArgmaxFit",
            "MeanFit_26_50",
            "MeanFit_51_90",
            "Last5Fit",
            "Last5ValBeta",
        ]:
            sub_c = c0_diag_df[["FullDepIR", col]].dropna()
            r_val = (
                float(sub_c["FullDepIR"].corr(sub_c[col], method="spearman"))
                if len(sub_c) >= 3
                and sub_c["FullDepIR"].nunique() > 1
                and sub_c[col].nunique() > 1
                else np.nan
            )
            corr_rows.append({"Metric": col, "Spearman_with_DeployIR": r_val})
        spearman_df = pd.DataFrame(corr_rows).set_index("Metric")

    act_s = lh.get("action_sensitivity", {})
    exp_h = lh.get("exploration_health", {})
    cal_h = lh.get("val_to_deploy_calibration", {})
    div_h = lh.get("behavioral_diversity", {})
    p_drift_str = _fmt_opt(lh.get("param_cos_drift_c0_to_latest_dev"), "{:.2e}")

    health_rows = [
        {
            "Dimension": "1. Frozen-C0 dIR_adapt (Blend / MeanSeed)",
            "Value": (
                f"{_fmt_opt(fc0_data.get('blend_delta_ir_adapt'), '{:+.3f}')} / "
                f"{_fmt_opt(fc0_data.get('mean_seed_delta_ir_adapt'), '{:+.3f}')}"
                if fc0_data
                else "N/A"
            ),
            "Detail": f"ParamCosDrift(C0->last)={p_drift_str}",
        },
        {
            "Dimension": "2. Action Sensitivity std_t(A_t)",
            "Value": _fmt_opt(act_s.get("std_t_mean"), "{:.4f}"),
            "Detail": (
                f"min={_fmt_opt(act_s.get('std_t_min'), '{:.4f}')}, "
                f"max={_fmt_opt(act_s.get('std_t_max'), '{:.4f}')}"
                if act_s
                else ""
            ),
        },
        {
            "Dimension": "3. Exploration Health (Unpinned logstd %)",
            "Value": (
                f"{_fmt_opt(exp_h.get('unpinned_logstd_pct'), '{:.1f}')}%"
                if exp_h.get("unpinned_logstd_pct") is not None
                else "N/A"
            ),
            "Detail": (
                f"range=[{_fmt_opt(exp_h.get('logstd_min'))}, "
                f"{_fmt_opt(exp_h.get('logstd_max'))}], "
                f"Sprd={_fmt_opt(exp_h.get('tournament_return_std_mean'), '{:.1f}', 10000.0)}bps"
                if exp_h.get("logstd_min") is not None
                else ""
            ),
        },
        {
            "Dimension": "4. Val-to-Deploy |dBeta|, IR_deploy/IR_val",
            "Value": (
                f"{_fmt_opt(cal_h.get('mean_abs_beta_gap'))}, "
                f"{_fmt_opt(cal_h.get('ir_deploy_over_val'), '{:.2f}')}"
                if cal_h.get("mean_abs_beta_gap") is not None
                else "N/A"
            ),
            "Detail": (
                f"ValIR={_fmt_opt(cal_h.get('mean_val_ir'), '{:+.3f}')}, "
                f"DepIR={_fmt_opt(cal_h.get('mean_deploy_ir'), '{:+.3f}')}"
                if cal_h.get("mean_val_ir") is not None
                else ""
            ),
        },
        {
            "Dimension": "5. Behavioral Diversity (ActiveCorr / Jaccard)",
            "Value": (
                f"{_fmt_opt(div_h.get('pairwise_active_ret_corr'), '{:.4f}')} / "
                f"{_fmt_opt(div_h.get('pairwise_jaccard'), '{:.4f}')}"
                if div_h.get("pairwise_active_ret_corr") is not None
                else "N/A"
            ),
            "Detail": f"pairs={div_h.get('num_pairs', 0)}",
        },
    ]
    health_summary_df = pd.DataFrame(health_rows).set_index("Dimension")

    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))

    if not base_ckpt.empty and "ValBeta" in base_ckpt.columns:
        axes[0].scatter(
            base_ckpt["Chunk"] - 0.12,
            base_ckpt["ValBeta"],
            label=f"Gen {baseline_gen}",
            color="#1f77b4",
            marker="o",
            s=50,
            alpha=0.8,
        )
    if not df_ckpt.empty and "ValBeta" in df_ckpt.columns:
        axes[0].scatter(
            df_ckpt["Chunk"] + (0.12 if not base_ckpt.empty else 0.0),
            df_ckpt["ValBeta"],
            label=f"Gen {gen}",
            color="#d62728",
            marker="s",
            s=55,
            alpha=0.85,
        )
    axes[0].axhspan(
        0.90, 1.25, color="green", alpha=0.10, label="Corridor [0.90, 1.25]"
    )
    cids = sorted(art["chunk_ids"])
    axes[0].set_xticks(cids)
    axes[0].set_xticklabels([f"C{c}" for c in cids])
    axes[0].set_title(f"Gen {gen} Champion Validation Beta")
    axes[0].legend(fontsize=8)

    c0_sub = df_ckpt[df_ckpt["Chunk"] == 0] if not df_ckpt.empty else pd.DataFrame()
    if not c0_sub.empty:
        axes[1].scatter(c0_sub["ValIR"], c0_sub["FullDepIR"], color="#d62728", s=65)
        for _, r in c0_sub.iterrows():
            axes[1].annotate(
                f"s{int(r['Seed'])}",
                (r["ValIR"], r["FullDepIR"]),
                xytext=(4, 4),
                textcoords="offset points",
            )
    axes[1].axhline(0.0, color="gray", lw=0.8)
    axes[1].set_xlabel("Chunk 0 Validation IR")
    axes[1].set_ylabel("Full Dev-OOS Deploy IR")
    axes[1].set_title(f"Gen {gen} C0: Val IR vs Deploy IR")

    if fc0_per_seed:
        s_labels = [str(s) for s in art["seeds"] if str(s) in fc0_per_seed]
        ir_c0 = [fc0_per_seed[s]["ir_c0"] for s in s_labels]
        ir_wf = [fc0_per_seed[s]["ir_wf"] for s in s_labels]
        x = np.arange(len(s_labels))
        axes[2].bar(x - 0.18, ir_c0, width=0.35, label="Frozen-C0 IR", color="#1f77b4")
        axes[2].bar(
            x + 0.18, ir_wf, width=0.35, label="Walk-Forward IR", color="#d62728"
        )
        axes[2].axhline(0.0, color="black", lw=0.8)
        axes[2].set_xticks(x)
        axes[2].set_xticklabels([f"s{s}" for s in s_labels])
        axes[2].set_title(f"Gen {gen} Chunks 1-2: Frozen-C0 vs Adapted WF IR")
        axes[2].legend(fontsize=8)
    else:
        axes[2].set_title("Frozen-C0 Counterfactual Unavailable")

    if render:
        _render_table(
            health_summary_df,
            f"GEN {gen} LEARNING HEALTH SCORECARD (Dev-OOS)",
        )
        if not df_ckpt.empty:
            _render_table(
                df_ckpt, f"GEN {gen} CHECKPOINT TELEMETRY", float_fmt="{:.3f}"
            )
        if not c0_diag_df.empty:
            _render_table(
                c0_diag_df, f"GEN {gen} CHUNK 0 EPOCH DIAGNOSTIC", float_fmt="{:.4f}"
            )
        if not spearman_df.empty:
            _render_table(
                spearman_df,
                f"GEN {gen} SPEARMAN RANK CORR WITH DEPLOY IR",
                float_fmt="{:+.3f}",
            )

    _finalize_figure(fig, render=render)
    return {
        "learning_health": lh,
        "health_summary_df": health_summary_df,
        "ckpt_df": df_ckpt,
        "c0_diag_df": c0_diag_df,
        "spearman_df": spearman_df,
        "fig": fig,
    }


def plot_training_dynamics(
    gen: int,
    chunks: Sequence[int] = (0, 1, 2),
    seeds: Optional[Sequence[int]] = None,
    output_dir: Path = OUTPUT_DIR,
    render: bool = True,
) -> Dict[str, Any]:
    """Plots epoch-by-epoch validation, reward, KL, and entropy curves from checkpoints."""
    target_seeds = list(seeds) if seeds is not None else list(DEFAULT_SEEDS)
    meta = resolve_metadata(gen, output_dir)
    const_m = meta.get("constituent_metrics", {})
    raw_specs = meta.get("chunk_specs") or CHUNK_SPECS
    spec_by_id = {int(c["chunk_id"]): c for c in raw_specs}

    histories: Dict[Tuple[int, int], Dict[str, Any]] = {}
    champions: Dict[Tuple[int, int], Dict[str, Any]] = {}
    summary_rows: List[Dict[str, Any]] = []

    for cid in chunks:
        for s in target_seeds:
            cp = resolve_ckpt_path(gen, cid, s, output_dir)
            if cp is None:
                continue
            payload = torch.load(cp, map_location="cpu", weights_only=False)
            hist = payload.get("history", {})
            histories[(cid, s)] = hist
            ep = int(payload.get("epoch", -1))
            dep_ir = const_m.get(str(s), {}).get("information_ratio", np.nan)
            champions[(cid, s)] = {
                "epoch": ep,
                "val_fitness": payload.get("val_fitness", np.nan),
                "deploy_ir": dep_ir,
            }
            if isinstance(hist, dict) and hist.get("epoch"):
                idx = max(0, min(ep - 1, len(hist["epoch"]) - 1))
                sprd_list = hist.get("tournament_return_std", [])
                sprd_val = (
                    float(sprd_list[idx]) * 10000.0 if idx < len(sprd_list) else np.nan
                )
                summary_rows.append(
                    {
                        "Chunk": cid,
                        "Seed": s,
                        "ChampEp": ep,
                        "TotalEp": len(hist["epoch"]),
                        "ValFit": payload.get("val_fitness", np.nan),
                        "ValResIR": payload.get("val_res_ir", np.nan),
                        "ValBeta": payload.get("val_beta", np.nan),
                        "AvgRew_End": hist.get("avg_reward", [np.nan])[-1],
                        "Sprd_bps": sprd_val,
                        "ApproxKL_Mean": float(
                            np.mean(hist.get("approx_kl", [np.nan]))
                        ),
                        "RefKL_End": hist.get("ref_kl", [np.nan])[-1],
                        "ClipFrac_End": hist.get("clip_fraction", [np.nan])[-1],
                        "Entropy_End": hist.get("entropy", [np.nan])[-1],
                    }
                )

    summary_df = pd.DataFrame(summary_rows)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
    figs: List[Figure] = []

    if 0 in chunks and any((0, s) in histories for s in target_seeds):
        fig_c0, axes_c0 = plt.subplots(2, 3, figsize=(16, 8))
        warmup_ep = int(spec_by_id.get(0, {}).get("warmup_epochs", 25))
        c0_specs = [
            ("val_fitness", "Chunk 0: val_fitness"),
            ("val_res_ir", "Chunk 0: val_res_ir (Feasible Hedged IR)"),
            ("val_beta", "Chunk 0: val_beta (Corridor [0.90, 1.25])"),
            ("avg_reward", "Chunk 0: Training avg_reward"),
            ("approx_kl", "Chunk 0: approx_kl (per-dim)"),
            ("entropy", "Chunk 0: Policy Entropy"),
        ]
        for ax, (key, title) in zip(axes_c0.ravel(), c0_specs):
            for s in target_seeds:
                h = histories.get((0, s), {})
                vals = h.get(key, [])
                eps = h.get("epoch", list(range(1, len(vals) + 1)))
                if not vals:
                    continue
                ch_ep = champions[(0, s)]["epoch"]
                dep_ir = champions[(0, s)]["deploy_ir"]
                col = SEED_COLORS.get(s, "#333333")
                lbl = (
                    f"s{s} (ep{ch_ep}, IR={dep_ir:+.2f})"
                    if key == "val_fitness" and np.isfinite(dep_ir)
                    else (f"s{s} (ep{ch_ep})" if key == "val_fitness" else f"s{s}")
                )
                ax.plot(eps, vals, label=lbl, color=col, lw=1.4, alpha=0.9)
                if key == "val_fitness" and 1 <= ch_ep <= len(vals):
                    ax.scatter(
                        [ch_ep],
                        [vals[ch_ep - 1]],
                        color=col,
                        s=45,
                        zorder=5,
                        edgecolor="black",
                    )
            if key == "val_beta":
                ax.axhspan(0.90, 1.25, color="green", alpha=0.10)
            if key == "val_fitness":
                ax.axvline(
                    warmup_ep,
                    color="black",
                    ls="--",
                    lw=1.0,
                    label=f"Warmup ({warmup_ep})",
                )
                ax.legend(fontsize=7.5, ncol=2)
            ax.set_title(f"Gen {gen} {title}")
            ax.set_xlabel("Epoch")
        _finalize_figure(fig_c0, render=render)
        figs.append(fig_c0)

    ft_chunks = [
        c for c in chunks if c >= 1 and any((c, s) in histories for s in target_seeds)
    ]
    if ft_chunks:
        fig_ft, axes_ft = plt.subplots(
            len(ft_chunks), 3, figsize=(16, 3.6 * len(ft_chunks)), squeeze=False
        )
        for row_i, cid in enumerate(ft_chunks):
            for col_i, (key, title) in enumerate(
                [
                    ("val_fitness", f"Chunk {cid}: val_fitness"),
                    ("ref_kl", f"Chunk {cid}: ref_kl vs anchor"),
                    (
                        "approx_kl",
                        f"Chunk {cid}: approx_kl (solid) & clip_frac (dashed)",
                    ),
                ]
            ):
                ax = axes_ft[row_i, col_i]
                ax2 = ax.twinx() if key == "approx_kl" else None
                for s in target_seeds:
                    h = histories.get((cid, s), {})
                    vals = h.get(key, [])
                    eps = h.get("epoch", list(range(1, len(vals) + 1)))
                    if not vals:
                        continue
                    ch_ep = champions[(cid, s)]["epoch"]
                    col = SEED_COLORS.get(s, "#333333")
                    lbl = f"s{s} (ep{ch_ep})" if key == "val_fitness" else None
                    ax.plot(eps, vals, label=lbl, color=col, lw=1.5, marker="o", ms=3)
                    if key == "val_fitness" and 1 <= ch_ep <= len(vals):
                        ax.scatter(
                            [ch_ep],
                            [vals[ch_ep - 1]],
                            color=col,
                            s=55,
                            zorder=5,
                            edgecolor="black",
                        )
                    if ax2 is not None and h.get("clip_fraction"):
                        ax2.plot(
                            eps,
                            h["clip_fraction"],
                            color=col,
                            lw=1.0,
                            ls="--",
                            alpha=0.55,
                        )
                if key == "val_fitness":
                    ax.legend(fontsize=7.5, ncol=2)
                if ax2 is not None:
                    ax2.set_ylabel("clip_fraction", fontsize=8)
                    ax2.grid(False)
                ax.set_title(f"Gen {gen} {title}")
                ax.set_xlabel("Epoch")
        _finalize_figure(fig_ft, render=render)
        figs.append(fig_ft)

    if render and not summary_df.empty:
        _render_table(
            summary_df, f"GEN {gen} EPOCH OPTIMIZATION SUMMARY", float_fmt="{:.4f}"
        )

    return {
        "summary_df": summary_df,
        "histories": histories,
        "champions": champions,
        "figs": figs,
    }


def _worst_drawdown_window(df: pd.DataFrame) -> Dict[str, Any]:
    eq = df["agent_equity"].to_numpy(dtype=float)
    dates = pd.to_datetime(df["date"]).reset_index(drop=True)
    rmax = np.maximum.accumulate(eq)
    dd = (eq - rmax) / np.maximum(rmax, 1e-8)
    trough_i = int(np.argmin(dd))
    peak_i = int(np.argmax(eq[: trough_i + 1]))
    return {
        "mdd": float(dd[trough_i]),
        "peak_date": str(dates.iloc[peak_i].date()),
        "trough_date": str(dates.iloc[trough_i].date()),
        "sub": df.iloc[peak_i : trough_i + 1],
    }


def report_behavior_and_risk(
    gen: int,
    dev_oos_only: bool = True,
    seeds: Optional[Sequence[int]] = None,
    include_ivol: bool = False,
    output_dir: Path = OUTPUT_DIR,
    render: bool = True,
) -> Dict[str, Any]:
    """Audits cross-seed diversity, alpha factor loadings, controls, IVol, and drawdowns."""
    art = load_gen_artifacts(
        gen, dev_oos_only=dev_oos_only, seeds=seeds, output_dir=output_dir
    )
    seed_blotters = art["seed_blotters"]
    active_seeds = art["seeds"]
    if not seed_blotters:
        raise ValueError(
            f"Gen {gen} requires constituent seed blotters for behavioral audit."
        )

    ctx = load_market_context(art["config"]) if include_ivol else None
    feature_names = list(ctx.feature_cube.columns) if ctx is not None else None

    behavior_rows: List[Dict[str, Any]] = []
    alpha_mean_vecs: Dict[int, np.ndarray] = {}
    act_rets: Dict[int, np.ndarray] = {}
    ticker_sets: Dict[int, List[set[str]]] = {}

    for s in active_seeds:
        df_s = seed_blotters[s]
        m = compute_institutional_metrics(df_s)
        dd_info = _worst_drawdown_window(df_s)
        act_rets[s] = df_s["net_daily_simple_ret"].to_numpy(dtype=float) - df_s[
            "bm_daily_simple_ret"
        ].to_numpy(dtype=float)

        t_counts: Counter[str] = Counter()
        day_sets: List[set[str]] = []
        ivs: List[float] = []
        if "tickers" in df_s.columns:
            for row in df_s.itertuples():
                tks = _to_ticker_list(getattr(row, "tickers"))
                t_counts.update(tks)
                day_sets.append(set(tks))
                if ctx is not None and tks:
                    dt = pd.Timestamp(getattr(row, "date"))
                    if dt in ctx.ivol_63_wide.index:
                        vals = (
                            ctx.ivol_63_wide.loc[dt]
                            .reindex(tks)
                            .dropna()
                            .to_numpy(dtype=float)
                        )
                        if len(vals) > 0:
                            ivs.append(float(np.mean(vals)) * np.sqrt(252.0) * 100.0)
        ticker_sets[s] = day_sets

        std_t_mean = np.nan
        if "raw_actions" in df_s.columns:
            raw_mat = np.stack(df_s["raw_actions"].to_list(), axis=0)
            std_t_mean = float(np.mean(np.std(raw_mat, axis=0)))
            k_dim = raw_mat.shape[1] - 4
            w_raw = np.clip(raw_mat[:, :k_dim], -1.0, 1.0)
            norms = np.linalg.norm(w_raw, axis=1, keepdims=True)
            w_unit = np.where(norms > 1e-6, w_raw / np.maximum(norms, 1e-6), w_raw)
            w_mean = np.mean(w_unit, axis=0)
            w_norm = float(np.linalg.norm(w_mean))
            alpha_mean_vecs[s] = w_mean / w_norm if w_norm > 1e-8 else w_mean

        top5 = ",".join(f"{k}({v})" for k, v in t_counts.most_common(5))
        behavior_rows.append(
            {
                "Seed": s,
                "Sharpe": m["sharpe_ratio"],
                "IR": m["information_ratio"],
                "MDD%": m["max_drawdown"] * 100.0,
                "Peak->Trough": f"{dd_info['peak_date']}->{dd_info['trough_date']}",
                "Beta": m["beta"],
                "OffsetMean": (
                    float(df_s["offset"].mean()) if "offset" in df_s.columns else np.nan
                ),
                "WidthMean": (
                    float(df_s["width"].mean()) if "width" in df_s.columns else np.nan
                ),
                "TiltMean": (
                    float(df_s["active_tilt"].mean())
                    if "active_tilt" in df_s.columns
                    else np.nan
                ),
                "BasketBeta": (
                    float(df_s["basket_beta"].mean())
                    if "basket_beta" in df_s.columns
                    else np.nan
                ),
                "PortIVol%": float(np.mean(ivs)) if ivs else np.nan,
                "std_t(A)": std_t_mean,
                "Top5Tickers": top5,
            }
        )

    seed_behavior_df = pd.DataFrame(behavior_rows).set_index("Seed")

    n_s = len(active_seeds)
    corr_mat = np.eye(n_s, dtype=float)
    jacc_mat = np.eye(n_s, dtype=float)
    for i, s1 in enumerate(active_seeds):
        for j in range(i + 1, n_s):
            s2 = active_seeds[j]
            c = (
                float(np.corrcoef(act_rets[s1], act_rets[s2])[0, 1])
                if np.std(act_rets[s1]) > 1e-12 and np.std(act_rets[s2]) > 1e-12
                else 0.0
            )
            corr_mat[i, j] = corr_mat[j, i] = c
            if ticker_sets[s1] and len(ticker_sets[s1]) == len(ticker_sets[s2]):
                jvals = [
                    len(a & b) / len(a | b) if (a | b) else 1.0
                    for a, b in zip(ticker_sets[s1], ticker_sets[s2])
                ]
                jv = float(np.mean(jvals)) if jvals else np.nan
            else:
                jv = np.nan
            jacc_mat[i, j] = jacc_mat[j, i] = jv

    labels = [f"s{s}" for s in active_seeds]
    pair_corr_df = pd.DataFrame(corr_mat, index=labels, columns=labels)
    pair_jacc_df = pd.DataFrame(jacc_mat, index=labels, columns=labels)

    alpha_weights_df = pd.DataFrame()
    if alpha_mean_vecs:
        k_len = len(next(iter(alpha_mean_vecs.values())))
        idx_names = (
            feature_names
            if feature_names is not None and len(feature_names) == k_len
            else [f"f{i}" for i in range(k_len)]
        )
        alpha_weights_df = pd.DataFrame(
            {f"s{s}": alpha_mean_vecs[s] for s in active_seeds if s in alpha_mean_vecs},
            index=idx_names,
        )

    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    im0 = axes[0].imshow(corr_mat, vmin=-0.2, vmax=1.0, cmap="coolwarm")
    axes[0].set_xticks(range(n_s))
    axes[0].set_xticklabels(labels)
    axes[0].set_yticks(range(n_s))
    axes[0].set_yticklabels(labels)
    for i in range(n_s):
        for j in range(n_s):
            axes[0].text(
                j, i, f"{corr_mat[i, j]:.2f}", ha="center", va="center", fontsize=8
            )
    axes[0].set_title(f"Gen {gen} Pairwise Active-Return Corr")
    axes[0].grid(False)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    if not alpha_weights_df.empty:
        w_mat = alpha_weights_df.to_numpy(dtype=float)
        im1 = axes[1].imshow(w_mat, vmin=-0.8, vmax=0.8, cmap="RdBu_r", aspect="auto")
        axes[1].set_xticks(range(alpha_weights_df.shape[1]))
        axes[1].set_xticklabels(list(alpha_weights_df.columns))
        axes[1].set_yticks(range(alpha_weights_df.shape[0]))
        axes[1].set_yticklabels(list(alpha_weights_df.index), fontsize=8)
        axes[1].set_title(f"Gen {gen} Mean Alpha Weight Loadings")
        axes[1].grid(False)
        fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    else:
        axes[1].set_title("Alpha Weights Unavailable")

    df_b = art["df_blend"]
    dates_b = pd.to_datetime(df_b["date"])
    for s in active_seeds:
        df_s = seed_blotters[s]
        eq = df_s["agent_equity"].to_numpy(dtype=float)
        dd = (eq / np.maximum.accumulate(eq) - 1.0) * 100.0
        axes[2].plot(
            pd.to_datetime(df_s["date"]),
            dd,
            color=SEED_COLORS.get(s, "#888888"),
            lw=1.0,
            alpha=0.55,
            label=f"s{s}",
        )
    eq_b = df_b["agent_equity"].to_numpy(dtype=float)
    dd_b = (eq_b / np.maximum.accumulate(eq_b) - 1.0) * 100.0
    axes[2].plot(dates_b, dd_b, color="black", lw=2.0, label="BLEND")
    axes[2].axhline(-25.0, color="red", ls="--", lw=0.9, label="MDD Gate -25%")
    axes[2].set_title(f"Gen {gen} Drawdown Curves (%)")
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[2].tick_params(axis="x", rotation=25)
    axes[2].legend(fontsize=7.5, ncol=2)

    if render:
        _render_table(
            seed_behavior_df,
            f"GEN {gen} SEED BEHAVIOR & RISK ANATOMY",
            float_fmt="{:.3f}",
        )
        _render_table(
            pair_corr_df, f"GEN {gen} PAIRWISE ACTIVE-RETURN CORR", float_fmt="{:.3f}"
        )
        _render_table(
            pair_jacc_df, f"GEN {gen} PAIRWISE DAILY JACCARD", float_fmt="{:.3f}"
        )
        if not alpha_weights_df.empty:
            _render_table(
                alpha_weights_df,
                f"GEN {gen} MEAN L2-NORMALIZED ALPHA LOADINGS",
                float_fmt="{:+.3f}",
            )

    _finalize_figure(fig, render=render)
    return {
        "seed_behavior_df": seed_behavior_df,
        "pair_corr_df": pair_corr_df,
        "pair_jacc_df": pair_jacc_df,
        "alpha_weights_df": alpha_weights_df,
        "fig": fig,
    }


@contextmanager
def _patched_selection_apply(
    hook_fn: Optional[Callable[..., Tuple[Any, ...]]],
    orig_apply: Callable[..., Tuple[Any, ...]],
    sub_env: Any,
):
    if hook_fn is None:
        yield
        return

    def wrapped_apply(*args: Any, **kwargs: Any) -> Tuple[Any, ...]:
        return hook_fn(orig_apply, sub_env, *args, **kwargs)

    SelectionLogic.apply_action = staticmethod(wrapped_apply)
    try:
        yield
    finally:
        SelectionLogic.apply_action = staticmethod(orig_apply)


def run_counterfactual(
    gen: int,
    variants: Sequence[CounterfactualVariant],
    dev_oos_only: bool = True,
    seeds: Optional[Sequence[int]] = None,
    output_dir: Path = OUTPUT_DIR,
    render: bool = True,
) -> Dict[str, Any]:
    """Replays frozen checkpoints under modified agent/selection rules with safe cleanup."""
    art = load_gen_artifacts(
        gen, dev_oos_only=dev_oos_only, seeds=seeds, output_dir=output_dir
    )
    base_cfg = art["config"]
    ctx = load_market_context(base_cfg)
    device = torch.device("cpu")
    orig_apply = SelectionLogic.apply_action

    base_stats = compute_ensemble_stats(art["df_blend"], art["seed_blotters"])
    rows: List[Dict[str, Any]] = [
        {
            "Variant": f"Baseline (Gen {gen})",
            "TotRet%": base_stats["blend"]["total_return"] * 100.0,
            "Exc%": base_stats["blend"]["excess_return"] * 100.0,
            "Sharpe": base_stats["blend"]["sharpe_ratio"],
            "IR": base_stats["blend"]["information_ratio"],
            "dIR": 0.0,
            "MDD%": base_stats["blend"]["max_drawdown"] * 100.0,
            "Beta": base_stats["blend"]["beta"],
            "DivR": base_stats["div_ratio"],
            "std(Sh)": base_stats["std_sharpe"],
            "PortIVol%": np.nan,
        }
    ]
    variant_blends: Dict[str, pd.DataFrame] = {f"Baseline (Gen {gen})": art["df_blend"]}

    for var in variants:
        cfg_dict = base_cfg.to_dict()
        cfg_dict.update(var.config_overrides)
        var_cfg = TradingConfig()
        for k, v in cfg_dict.items():
            if hasattr(var_cfg, k):
                setattr(var_cfg, k, v)

        seed_blotters_v: Dict[int, pd.DataFrame] = {}
        seed_ivols: List[float] = []

        for s in art["seeds"]:
            chunk_blotters: List[List[Dict[str, Any]]] = []
            for spec in art["chunk_specs"]:
                cid = int(spec["chunk_id"])
                ckpt_p = resolve_ckpt_path(gen, cid, s, output_dir)
                if ckpt_p is None:
                    raise FileNotFoundError(
                        f"Missing Gen {gen} checkpoint for chunk={cid}, seed={s}"
                    )
                payload = torch.load(ckpt_p, map_location=device, weights_only=False)
                agent = AbsoluteZeroAgent(
                    obs_dim=ctx.obs_dim, action_dim=ctx.action_dim
                ).to(device)
                agent.load_state_dict(payload["model_state_dict"])
                agent.eval()
                eval_agent: Any = (
                    var.wrap_agent(agent) if var.wrap_agent is not None else agent
                )

                d_start = pd.Timestamp(spec["deploy_start"])
                raw_d1 = spec.get("deploy_end")
                d_end = (
                    pd.Timestamp(raw_d1)
                    if raw_d1 is not None
                    else ctx.trading_calendar.max()
                )
                if dev_oos_only:
                    d_end = min(d_end, pd.Timestamp(DEV_OOS_END_DATE))
                cal_deploy = ctx.trading_calendar[
                    (ctx.trading_calendar >= d_start) & (ctx.trading_calendar <= d_end)
                ]
                if len(cal_deploy) == 0:
                    continue

                env = make_eval_env(
                    feature_cube=ctx.feature_cube,
                    simple_ret_matrix=ctx.simple_ret_matrix,
                    calendar=cal_deploy,
                    macro_df=ctx.macro_df,
                    config=var_cfg,
                    scaler_state=payload.get("scaler_state"),
                    seed=s,
                    beta_matrix=ctx.beta_matrix,
                )
                sub_env = getattr(env, "env", getattr(env, "unwrapped", env))
                with _patched_selection_apply(var.selection_hook, orig_apply, sub_env):
                    res = AgentEvaluator.evaluate(
                        eval_agent, env, device=device, detailed_log=True
                    )
                chunk_blotters.append(res["blotter"])

            df_s = stitch_continuous_blotters(chunk_blotters)
            df_s = slice_and_rebase_blotter(
                df_s, end_date=DEV_OOS_END_DATE if dev_oos_only else None
            )
            seed_blotters_v[s] = df_s

            ivs = []
            for row in df_s.itertuples():
                dt = pd.Timestamp(getattr(row, "date"))
                tks = _to_ticker_list(getattr(row, "tickers", None))
                if dt in ctx.ivol_63_wide.index and tks:
                    vals = (
                        ctx.ivol_63_wide.loc[dt]
                        .reindex(tks)
                        .dropna()
                        .to_numpy(dtype=float)
                    )
                    if len(vals) > 0:
                        ivs.append(float(np.mean(vals)) * np.sqrt(252.0) * 100.0)
            if ivs:
                seed_ivols.append(float(np.mean(ivs)))

        df_blend_v = synthesize_ex_post_blend(seed_blotters_v)
        df_blend_v = slice_and_rebase_blotter(
            df_blend_v, end_date=DEV_OOS_END_DATE if dev_oos_only else None
        )
        st_v = compute_ensemble_stats(df_blend_v, seed_blotters_v)
        bm_v = st_v["blend"]
        variant_blends[var.label] = df_blend_v
        rows.append(
            {
                "Variant": var.label,
                "TotRet%": bm_v["total_return"] * 100.0,
                "Exc%": bm_v["excess_return"] * 100.0,
                "Sharpe": bm_v["sharpe_ratio"],
                "IR": bm_v["information_ratio"],
                "dIR": bm_v["information_ratio"]
                - base_stats["blend"]["information_ratio"],
                "MDD%": bm_v["max_drawdown"] * 100.0,
                "Beta": bm_v["beta"],
                "DivR": st_v["div_ratio"],
                "std(Sh)": st_v["std_sharpe"],
                "PortIVol%": float(np.mean(seed_ivols)) if seed_ivols else np.nan,
            }
        )

    summary_df = pd.DataFrame(rows).set_index("Variant")

    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5))
    for i, (lbl, df_v) in enumerate(variant_blends.items()):
        col = "black" if i == 0 else GEN_COLORS[(i - 1) % len(GEN_COLORS)]
        ls = "--" if i == 0 else "-"
        axes[0].plot(
            pd.to_datetime(df_v["date"]),
            df_v["alpha_equity"].to_numpy(dtype=float),
            label=lbl,
            color=col,
            ls=ls,
            lw=1.7,
        )
    axes[0].axhline(1.0, color="gray", ls=":", lw=0.9)
    axes[0].set_title(
        f"Gen {gen} Counterfactual Relative Alpha (Port / {base_cfg.benchmark})"
    )
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend(fontsize=8)

    chunk_ir_rows = []
    for spec in art["chunk_specs"]:
        cid = int(spec["chunk_id"])
        d0 = pd.Timestamp(spec["deploy_start"])
        raw_d1 = spec.get("deploy_end")
        d1 = (
            pd.Timestamp(raw_d1)
            if raw_d1 is not None
            else pd.Timestamp(DEV_OOS_END_DATE)
        )
        if dev_oos_only:
            d1 = min(d1, pd.Timestamp(DEV_OOS_END_DATE))
        row_d: Dict[str, Any] = {"Chunk": f"C{cid}"}
        for lbl, df_v in variant_blends.items():
            sub_v = slice_and_rebase_blotter(df_v, start_date=d0, end_date=d1)
            row_d[lbl] = (
                compute_institutional_metrics(sub_v)["information_ratio"]
                if len(sub_v) > 1
                else np.nan
            )
        chunk_ir_rows.append(row_d)
    if chunk_ir_rows:
        piv = pd.DataFrame(chunk_ir_rows).set_index("Chunk")
        piv.plot(kind="bar", ax=axes[1])
        axes[1].axhline(0.0, color="black", lw=0.8)
        axes[1].axhline(0.5, color="green", ls="--", lw=0.8)
        axes[1].set_title("Per-Chunk Information Ratio by Variant")
        axes[1].tick_params(axis="x", rotation=0)
        axes[1].legend(fontsize=8)

    if render:
        _render_table(
            summary_df, f"GEN {gen} COUNTERFACTUAL COMPARISON", float_fmt="{:.3f}"
        )

    _finalize_figure(fig, render=render)
    return {
        "summary_df": summary_df,
        "variant_blends": variant_blends,
        "fig": fig,
    }
