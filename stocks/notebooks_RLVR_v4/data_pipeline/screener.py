import logging
from pathlib import Path
from typing import Iterable, List, Optional, Set, cast

import pandas as pd

from core.contracts import EngineInput, MarketObservation
from core.paths import LOCAL_DATA_DIR
from core.settings import TradingConfig

NON_EQUITY_FINVIZ_INDUSTRIES: frozenset[str] = frozenset(
    {
        "Exchange Traded Fund",
        "Closed-End Fund - Debt",
    }
)

# Physical commodity trusts tagged under Asset Management + Finviz-missing ETFs/ETNs/CEFs
EXTRA_NON_EQUITY_TICKERS: frozenset[str] = frozenset(
    {
        "CEF",
        "PHYS",
        "PSLV",
        "ASHR",
        "BATT",
        "BNO",
        "BOTZ",
        "BSOL",
        "CLOU",
        "CNBS",
        "CRAK",
        "DBA",
        "DBB",
        "DEM",
        "DES",
        "DGRS",
        "DGS",
        "DHS",
        "DIV",
        "DJD",
        "DRIV",
        "DTD",
        "DVYE",
        "ETHB",
        "FCG",
        "FENY",
        "FINX",
        "FNDB",
        "FNDC",
        "FRA",
        "FREL",
        "GCOW",
        "GRN",
        "GSY",
        "HAIL",
        "HEDJ",
        "ICF",
        "IDRV",
        "IQDF",
        "IXC",
        "IYE",
        "IYG",
        "IYLD",
        "IYT",
        "KBE",
        "KBWY",
        "KIE",
        "KRBN",
        "LEO",
        "LGLV",
        "LIT",
        "MEAR",
        "MJ",
        "MORT",
        "MSOS",
        "OIH",
        "PEY",
        "RDIV",
        "REM",
        "REMX",
        "REZ",
        "ROBT",
        "SNSR",
        "SOCL",
        "SPGP",
        "TIPX",
        "UNG",
        "USO",
        "USRT",
        "VRIG",
        "WIP",
        "YOLO",
    }
)


def build_excluded_non_equity_tickers(
    global_data_dir: Path,
    output_path: Optional[Path] = None,
) -> Set[str]:
    """Scans Finviz snapshots for non-equity funds and writes a sorted exclusion manifest."""
    snaps = sorted(
        [
            p
            for p in global_data_dir.rglob("*_df_finviz_stocks_etfs.parquet")
            if p.is_file()
        ],
        key=lambda p: p.name,
    )
    if not snaps:
        raise FileNotFoundError(
            f"No *_df_finviz_stocks_etfs.parquet snapshots found under {global_data_dir}."
        )

    excluded: Set[str] = set(EXTRA_NON_EQUITY_TICKERS)
    for snap in snaps:
        df_s = pd.read_parquet(snap)
        if "Ticker" not in df_s.columns:
            df_s = df_s.reset_index()
        if not {"Ticker", "Industry"}.issubset(df_s.columns):
            continue
        mask = df_s["Industry"].isin(NON_EQUITY_FINVIZ_INDUSTRIES)
        tickers = df_s.loc[mask, "Ticker"].dropna().astype(str).str.strip()
        excluded.update(t for t in tickers if t)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(sorted(excluded)) + "\n", encoding="utf-8")

    return excluded


def load_excluded_tickers(
    config: TradingConfig,
    data_dir: Optional[Path] = None,
    require_manifest: bool = False,
) -> Set[str]:
    """Loads dynamic benchmark/CASH exclusions plus persisted non-equity manifest."""
    excluded: Set[str] = {"CASH"}
    bm = getattr(config, "benchmark", None)
    if isinstance(bm, str) and bm:
        excluded.add(bm)
    cal = getattr(config, "calendar_ticker", None)
    if isinstance(cal, str) and cal:
        excluded.add(cal)

    manifest_name = getattr(
        config, "excluded_tickers_filename", "excluded_non_equity_tickers.txt"
    )
    if not isinstance(manifest_name, str) or not manifest_name:
        manifest_name = "excluded_non_equity_tickers.txt"

    base_dir = data_dir if data_dir is not None else LOCAL_DATA_DIR
    manifest_path = base_dir / manifest_name

    if manifest_path.is_file():
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
        excluded.update(ln.strip() for ln in lines if ln.strip())
    elif require_manifest:
        raise FileNotFoundError(
            f"Required non-equity exclusion manifest missing: {manifest_path}. "
            "Run build_excluded_non_equity_tickers() first."
        )

    return excluded


class UniverseScreener:
    """
    Handles temporal validation, universe gating, and State Observation construction.
    Isolates data-prep complexity away from execution engines.
    """

    def __init__(
        self,
        df_close: pd.DataFrame,
        features_df: pd.DataFrame,
        macro_df: pd.DataFrame,
        trading_calendar: pd.DatetimeIndex,
        config: TradingConfig,
        excluded_tickers: Optional[Iterable[str]] = None,
    ):
        self.df_close = df_close
        self.features_df = features_df
        self.macro_df = macro_df
        self.trading_calendar = trading_calendar
        self.config = config

        if excluded_tickers is not None:
            self.excluded_tickers: Set[str] = {str(t).strip() for t in excluded_tickers}
        elif getattr(config, "exclude_non_equities", False) is True:
            self.excluded_tickers = load_excluded_tickers(
                config, require_manifest=False
            )
        else:
            self.excluded_tickers = set()

    def validate_timeline(
        self, inputs: EngineInput
    ) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
        cal = self.trading_calendar
        last_idx = len(cal) - 1

        if len(cal) <= inputs.lookback_period:
            raise ValueError(
                f"[ERROR] Dataset too small. Need > {inputs.lookback_period} days."
            )

        min_decision_date = cal[inputs.lookback_period]
        if inputs.decision_date < min_decision_date:
            raise ValueError(
                f"[ERROR] Not enough history. Earliest valid: {min_decision_date.date()}"
            )

        required_future_days = 1 + inputs.holding_period
        latest_valid_idx = last_idx - required_future_days

        if latest_valid_idx < 0:
            raise ValueError("[ERROR] Holding period too long for available data.")

        if inputs.decision_date > cal[latest_valid_idx]:
            latest_date = cal[latest_valid_idx].date()
            logging.warning(
                f"\n{'='*65}\n"
                f"[WARNING] DATA/UI MISMATCH WARNING\n"
                f"Requested Decision Date: {inputs.decision_date.date()} is not available.\n"
                f"The UI Decision Date input box is showing a date beyond available history.\n"
                f"REPLACING WITH LATEST AVAILABLE DATE: {latest_date}\n"
                f"{'='*65}"
            )
            decision_idx = latest_valid_idx
        else:
            decision_idx = cal.searchsorted(inputs.decision_date)

        start_idx = decision_idx - inputs.lookback_period
        entry_idx = decision_idx + 1
        end_idx = entry_idx + inputs.holding_period

        return (
            cal[int(start_idx)],
            cal[int(decision_idx)],
            cal[int(entry_idx)],
            cal[int(end_idx)],
        )

    def filter_universe(
        self, date_ts: pd.Timestamp, thresholds, audit_container: Optional[dict] = None
    ) -> List[str]:
        avail_dates = self.features_df.index.get_level_values("Date").unique()

        if date_ts not in avail_dates:
            logging.debug(
                f"{date_ts.date()} missing from features. Returning empty universe."
            )
            return []

        day_features = self.features_df.xs(date_ts, level="Date")
        excluded_count = 0
        if self.excluded_tickers:
            eligible_mask = ~day_features.index.isin(self.excluded_tickers)
            excluded_count = int((~eligible_mask).sum())
            day_features = day_features.loc[eligible_mask]
            if day_features.empty:
                return []

        vol_cutoff = thresholds.min_median_dollar_volume

        if thresholds.min_liquidity_percentile is not None:
            vol_cutoff = max(
                vol_cutoff,
                day_features["RollMedDollarVol"].quantile(
                    thresholds.min_liquidity_percentile
                ),
            )

        valid_price_mask = pd.Series(True, index=day_features.index)
        if not self.df_close.empty and date_ts in self.df_close.index:
            prices_today = self.df_close.loc[date_ts]
            valid_price_mask = prices_today.notna() & (prices_today > 0)
            valid_price_mask = valid_price_mask.reindex(day_features.index).fillna(
                False
            )

        mask = (
            (day_features["RollMedDollarVol"] >= vol_cutoff)
            & (day_features["RollingStalePct"] <= thresholds.max_stale_pct)
            & (day_features["RollingSameVolCount"] <= thresholds.max_same_vol_count)
            & (
                day_features["RecentStaleDays"] < 3
            )  # magic number belongs in TradingConfig?
            & (
                day_features["IsZeroPrice"] == 0
            )  # magic number belongs in TradingConfig?
            & valid_price_mask
        )

        if audit_container is not None:
            audit_container.update(
                {
                    "date": date_ts,
                    "total_tickers_available": len(day_features),
                    "excluded_non_equity_count": excluded_count,
                    "percentile_setting": thresholds.min_liquidity_percentile,
                    "final_cutoff_usd": vol_cutoff,
                    "tickers_passed": mask.sum(),
                    "universe_snapshot": day_features.assign(Passed_Final=mask),
                }
            )

        return day_features[mask].index.tolist()

    def build_observation(
        self,
        decision_date: pd.Timestamp,
        candidates: List[str],
        start_date: pd.Timestamp,
    ) -> MarketObservation:
        try:
            full_window_dates = self.trading_calendar[
                (self.trading_calendar >= start_date)
                & (self.trading_calendar <= decision_date)
            ]
            active_dates = full_window_dates[1:]

            idx = pd.IndexSlice
            feat_window = self.features_df.loc[idx[candidates, active_dates], :]

            obs_atrp = (
                feat_window["ATRP"].groupby(level="Ticker").mean().reindex(candidates)
            )
            obs_trp = (
                feat_window["TRP"].groupby(level="Ticker").mean().reindex(candidates)
            )

            if decision_date not in self.features_df.index.get_level_values("Date"):
                raise ValueError(
                    f"[ERROR] Decision date {decision_date.date()} missing from features database."
                )

            feat_now = self.features_df.xs(decision_date, level="Date").reindex(
                candidates
            )

            macro_snapshot = cast(pd.Series, self.macro_df.loc[decision_date])
            lookback_close = self.df_close.loc[full_window_dates, candidates]

            return MarketObservation(
                lookback_close=lookback_close,
                lookback_returns=lookback_close.ffill().pct_change(fill_method=None),
                atrp=obs_atrp,
                trp=obs_trp,
                atr=feat_now["ATR"],
                rsi=feat_now["RSI"],
                consistency=feat_now["Consistency"],
                mom_21=feat_now["Mom_21"],
                ir_63=feat_now["IR_63"],
                beta_63=feat_now["Beta_63"],
                dd_21=feat_now["DD_21"],
                mom_63=feat_now["Mom_63"],
                mom_126=feat_now["Mom_126"],
                ivol_63=feat_now["IVol_63"],
                mom_252_21=feat_now["Mom_252_21"],
                semidev_63=feat_now["SemiDev_63"],
                trend_r2_63=feat_now["Trend_R2_63"],
                macro_trend=float(macro_snapshot["Macro_Trend"]),
                macro_trend_vel=float(macro_snapshot["Macro_Trend_Vel_Z"]),
                macro_vix_z=float(macro_snapshot["Macro_Vix_Z"]),
                macro_vix_ratio=float(macro_snapshot["Macro_Vix_Ratio"]),
            )

        except Exception as e:
            raise ValueError(f"[ERROR] Data Assembly Error: {str(e)}")
