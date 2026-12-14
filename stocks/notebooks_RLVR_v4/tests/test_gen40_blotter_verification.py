import numpy as np
import pandas as pd
from core.paths import OUTPUT_DIR

gen = 40
files = {
    "s42": OUTPUT_DIR / f"blotter_continuous_s42_gen{gen}.parquet",
    "s101": OUTPUT_DIR / f"blotter_continuous_s101_gen{gen}.parquet",
    "s777": OUTPUT_DIR / f"blotter_continuous_s777_gen{gen}.parquet",
    "blend": OUTPUT_DIR / f"blotter_continuous_ex_post_blend_gen{gen}.parquet",
    "committee": OUTPUT_DIR / f"blotter_continuous_committee_gen{gen}.parquet",
}

print(f"=== 1. ARTIFACT EXISTENCE AUDIT (GEN {gen}) ===")
for name, p in files.items():
    print(f"  {name}: {p.name} -> exists: {p.exists()}")

blotters = {}
for name in ["s42", "s101", "s777", "blend"]:
    p = files[name]
    if p.exists():
        df = pd.read_parquet(p)
        date_col = "date" if "date" in df.columns else "decision_date"
        df["date"] = pd.to_datetime(df[date_col])
        df = df.sort_values("date").reset_index(drop=True)
        blotters[name] = df

print("\n=== 2. TEMPORAL CONTINUITY AUDIT ===")
ref_dates = blotters["blend"]["date"]
start_d = ref_dates.iloc[0].date()
end_d = ref_dates.iloc[-1].date()
print(f"Total sessions: {len(ref_dates)}")
print(f"Start date: {start_d} | End date: {end_d}")
for name, df in blotters.items():
    dates_match = df["date"].equals(ref_dates)
    print(f"  {name} dates match blend: {dates_match}")


def calc_metrics(df):
    daily_net = df["net_daily_simple_ret"].to_numpy(dtype=float)
    daily_bm = df["bm_daily_simple_ret"].to_numpy(dtype=float)
    daily_spread = daily_net - daily_bm

    total_ret = float(np.prod(1.0 + daily_net) - 1.0)
    bm_ret = float(np.prod(1.0 + daily_bm) - 1.0)
    excess_ret = total_ret - bm_ret

    std_net = float(np.std(daily_net, ddof=1))
    sharpe = (
        float((np.mean(daily_net) / std_net) * np.sqrt(252)) if std_net > 0 else 0.0
    )

    downside = daily_spread[daily_spread < 0]
    std_down = float(np.std(downside, ddof=1)) if len(downside) > 1 else 1e-8
    sortino = float((np.mean(daily_spread) / std_down) * np.sqrt(252))

    bm_var = float(np.var(daily_bm, ddof=1))
    beta = float(np.cov(daily_net, daily_bm)[0, 1] / bm_var) if bm_var > 0 else 1.0

    return {
        "total_return": total_ret,
        "bm_return": bm_ret,
        "excess_return": excess_ret,
        "sharpe": sharpe,
        "sortino": sortino,
        "beta": beta,
        "std": std_net,
    }


print("\n=== 3. FORENSIC METRICS LEDGER ===")
metrics = {}
for name, df in blotters.items():
    m = calc_metrics(df)
    metrics[name] = m
    tot_pct = m["total_return"] * 100
    bm_pct = m["bm_return"] * 100
    sh = m["sharpe"]
    so = m["sortino"]
    be = m["beta"]
    print(
        f"  {name:5s} -> Ret: {tot_pct:7.2f}% | BM: {bm_pct:6.2f}% | Sharpe: {sh:6.3f} | Sortino: {so:6.3f} | Beta: {be:5.3f}"
    )

# Diversification ratio
mean_vol = (
    metrics["s42"]["std"] + metrics["s101"]["std"] + metrics["s777"]["std"]
) / 3.0
blend_vol = metrics["blend"]["std"]
div_ratio = mean_vol / blend_vol
print(f"\nDiversification Ratio: {div_ratio:.4f}")

# Linear blend residual
r_42 = blotters["s42"]["net_daily_simple_ret"].to_numpy(dtype=float)
r_101 = blotters["s101"]["net_daily_simple_ret"].to_numpy(dtype=float)
r_777 = blotters["s777"]["net_daily_simple_ret"].to_numpy(dtype=float)
r_blend = blotters["blend"]["net_daily_simple_ret"].to_numpy(dtype=float)
residual = float(np.max(np.abs(r_blend - (r_42 + r_101 + r_777) / 3.0)))
print(f"Linear blend max residual: {residual:.8e}")
