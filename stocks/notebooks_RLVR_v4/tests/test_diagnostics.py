import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch

from core.logic import SelectionLogic
import rl_discovery.diagnostics as diag
from run_walk_forward import DEV_OOS_END_DATE


def _make_synthetic_blotter(
    dates: pd.DatetimeIndex,
    seed: int,
    daily_alpha: float = 0.0005,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(dates)
    day_idx = (dates - pd.Timestamp("2020-01-01")).days.to_numpy(dtype=float)
    bm = 0.0003 + 0.008 * np.sin(day_idx * 0.37)
    net = bm + daily_alpha + 0.003 * rng.normal(0.0, 1.0, size=n)
    eq = np.cumprod(1.0 + net)
    bm_eq = np.cumprod(1.0 + bm)
    tickers = [
        ["AAPL", "MSFT", "NVDA"] if i % 2 == 0 else ["AMZN", "META", "GOOG"]
        for i in range(n)
    ]
    raw_actions = [rng.normal(0.0, 0.4, size=16).tolist() for _ in range(n)]
    return pd.DataFrame(
        {
            "date": dates,
            "net_daily_simple_ret": net,
            "bm_daily_simple_ret": bm,
            "alpha_daily_simple_ret": net - bm,
            "agent_equity": eq,
            "bm_equity": bm_eq,
            "alpha_equity": eq / np.maximum(bm_eq, 1e-8),
            "offset": np.full(n, 25.0 + (seed % 10)),
            "width": np.full(n, 6.0),
            "active_tilt": np.full(n, 0.75),
            "basket_beta": np.full(n, 1.10),
            "tickers": tickers,
            "raw_actions": raw_actions,
        }
    )


def _write_synthetic_gen(
    root: Path,
    gen: int,
    dates: pd.DatetimeIndex,
    seeds: Sequence[int] = (42, 101, 777, 26, 115, 655),
    daily_alpha: float = 0.0006,
    bm_shift: float = 0.0,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        df = _make_synthetic_blotter(dates, seed=s, daily_alpha=daily_alpha)
        if bm_shift != 0.0:
            df["bm_daily_simple_ret"] = df["bm_daily_simple_ret"] + bm_shift
            df["bm_equity"] = np.cumprod(1.0 + df["bm_daily_simple_ret"])
        df.to_parquet(root / f"blotter_continuous_s{s}_gen{gen}.parquet", index=False)

    for sub_key, sub_seeds in (("a", (42, 101, 777)), ("b", (26, 115, 655))):
        sub_dir = root / "model_checkpoints" / f"walk_forward_gen{gen}_sub_{sub_key}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        per_seed_c0: dict[str, Any] = {}
        for s in sub_seeds:
            if s not in seeds:
                continue
            per_seed_c0[str(s)] = {
                "ir_wf": 0.45,
                "ir_c0": 0.30,
                "delta_ir_adapt": 0.15,
                "act_cos_drift": 0.01,
                "jaccard_c0_vs_wf": 0.85,
                "wf_net_rets": [0.001, 0.002, -0.001],
                "c0_net_rets": [0.0005, 0.0015, -0.0015],
                "bm_net_rets": [0.0004, 0.001, -0.001],
            }
            for cid in (0, 1, 2):
                epochs = list(range(1, 16 if cid > 0 else 91))
                hist = {
                    "epoch": epochs,
                    "val_fitness": [0.2 + 0.003 * e for e in epochs],
                    "val_res_ir": [0.3 + 0.002 * e for e in epochs],
                    "val_beta": [
                        1.05 + 0.01 * (s % 5) + 0.001 * (e % 10) for e in epochs
                    ],
                    "avg_reward": [0.0001 * e for e in epochs],
                    "approx_kl": [0.005 for _ in epochs],
                    "ref_kl": [0.01 * cid for _ in epochs],
                    "clip_fraction": [0.02 for _ in epochs],
                    "entropy": [15.0 - 0.005 * e for e in epochs],
                    "tournament_return_std": [0.0012 for _ in epochs],
                }
                payload = {
                    "model_state_dict": {
                        "actor_mean.0.weight": torch.full((4, 4), float(s + cid * 0.1)),
                        "actor_logstd": torch.full((1, 16), -0.5),
                    },
                    "scaler_state": {
                        "mean": np.zeros(4),
                        "var": np.ones(4),
                        "count": float(80000 + cid * 10000),
                    },
                    "epoch": (45 + (s % 10)) if cid == 0 else (6 + (s % 5)),
                    "val_fitness": float(hist["val_fitness"][49 if cid == 0 else 7]),
                    "val_ir": 0.4 + 0.05 * cid,
                    "val_res_ir": 0.35 + 0.04 * cid,
                    "val_beta": 1.08,
                    "val_excess": 0.12,
                    "history": hist,
                }
                torch.save(payload, sub_dir / f"model_chunk{cid}_s{s}_champion.pt")

        meta = {
            "generation": gen,
            "trading_config": {"benchmark": "QQQ", "holding_period": 5},
            "learning_health": {"frozen_c0_counterfactual": {"per_seed": per_seed_c0}},
        }
        (sub_dir / "run_metadata.json").write_text(json.dumps(meta), encoding="utf-8")


def test_discover_and_resolve_sub_batch_priority(tmp_path: Path) -> None:
    ckpt_sub = tmp_path / "model_checkpoints" / "walk_forward_gen60_sub_a"
    ckpt_main = tmp_path / "model_checkpoints" / "walk_forward_gen60"
    ckpt_sub.mkdir(parents=True)
    ckpt_main.mkdir(parents=True)

    sub_file = ckpt_sub / "model_chunk0_s42_champion.pt"
    main_file = ckpt_main / "model_chunk0_s42_champion.pt"
    main_b_only = ckpt_main / "model_chunk0_s26_champion.pt"
    sub_file.write_bytes(b"sub")
    main_file.write_bytes(b"main")
    main_b_only.write_bytes(b"main_b")

    assert diag.discover_generations(tmp_path) == [60]
    assert diag.resolve_ckpt_path(60, 0, 42, tmp_path) == sub_file
    assert diag.resolve_ckpt_path(60, 0, 26, tmp_path) == main_b_only


def test_load_gen_artifacts_dev_oos_firewall_and_rebasing(tmp_path: Path) -> None:
    dates = pd.date_range("2022-03-25", "2026-06-01", freq="B")
    _write_synthetic_gen(tmp_path, gen=59, dates=dates)

    art_dev = diag.load_gen_artifacts(59, dev_oos_only=True, output_dir=tmp_path)
    assert pd.to_datetime(art_dev["df_blend"]["date"]).max() <= pd.Timestamp(
        DEV_OOS_END_DATE
    )
    assert art_dev["chunk_ids"] == [0, 1, 2]
    assert art_dev["config"].benchmark == "QQQ"

    r0 = float(art_dev["df_blend"]["net_daily_simple_ret"].iloc[0])
    assert float(art_dev["df_blend"]["agent_equity"].iloc[0]) == pytest.approx(1.0 + r0)

    art_full = diag.load_gen_artifacts(59, dev_oos_only=False, output_dir=tmp_path)
    assert pd.to_datetime(art_full["df_blend"]["date"]).max() > pd.Timestamp(
        DEV_OOS_END_DATE
    )


def test_report_generation_exact_alignment_and_bm_mismatch_fails_hard(
    tmp_path: Path,
) -> None:
    d1 = pd.date_range("2022-03-25", "2025-03-20", freq="B")
    d2 = pd.date_range("2022-04-01", "2025-06-01", freq="B")
    _write_synthetic_gen(tmp_path, gen=55, dates=d1, daily_alpha=0.0002)
    _write_synthetic_gen(tmp_path, gen=59, dates=d2, daily_alpha=0.0008)

    res = diag.report_generation(
        gens=[55, 59],
        baseline_gen=55,
        dev_oos_only=True,
        output_dir=tmp_path,
        render=False,
    )
    plt.close(res["fig"])

    expected_dates = d1.intersection(d2)
    expected_dates = expected_dates[expected_dates <= pd.Timestamp(DEV_OOS_END_DATE)]
    assert len(res["common_dates"]) == len(expected_dates)
    assert list(res["summary_df"].index) == ["Gen 55", "Gen 59"]
    assert "QQQ%" in res["summary_df"].columns
    assert float(res["summary_df"].loc["Gen 59", "dIR"]) > 0.0
    assert not res["chunk_df"].empty
    assert not res["yearly_df"].empty

    _write_synthetic_gen(tmp_path, gen=61, dates=d2, daily_alpha=0.0008, bm_shift=0.01)
    with pytest.raises(AssertionError, match="Benchmark return mismatch"):
        diag.report_generation(
            gens=[55, 61], dev_oos_only=True, output_dir=tmp_path, render=False
        )
    plt.close("all")


def test_learning_health_and_training_dynamics_outputs(tmp_path: Path) -> None:
    dates = pd.date_range("2022-03-25", "2025-03-20", freq="B")
    _write_synthetic_gen(tmp_path, gen=59, dates=dates)

    lh_res = diag.report_learning_health(
        59, dev_oos_only=True, output_dir=tmp_path, render=False
    )
    plt.close(lh_res["fig"])
    assert len(lh_res["ckpt_df"]) == 18
    assert bool((lh_res["ckpt_df"]["Unpinned%"] == 100.0).all())
    assert len(lh_res["c0_diag_df"]) == 6
    assert not lh_res["spearman_df"].empty
    fc0 = lh_res["learning_health"]["frozen_c0_counterfactual"]
    assert fc0["blend_delta_ir_adapt"] == pytest.approx(
        fc0["blend_ir_wf"] - fc0["blend_ir_c0"]
    )

    td_res = diag.plot_training_dynamics(
        59, chunks=(0, 1, 2), output_dir=tmp_path, render=False
    )
    for fig in td_res["figs"]:
        plt.close(fig)
    assert len(td_res["figs"]) == 2
    assert len(td_res["summary_df"]) == 18


def test_behavior_and_risk_geometry(tmp_path: Path) -> None:
    dates = pd.date_range("2022-03-25", "2025-03-20", freq="B")
    _write_synthetic_gen(tmp_path, gen=59, dates=dates)

    beh = diag.report_behavior_and_risk(
        59, dev_oos_only=True, include_ivol=False, output_dir=tmp_path, render=False
    )
    plt.close(beh["fig"])
    assert len(beh["seed_behavior_df"]) == 6
    assert beh["pair_corr_df"].shape == (6, 6)
    assert beh["pair_jacc_df"].shape == (6, 6)
    assert beh["alpha_weights_df"].shape == (12, 6)
    norms = np.linalg.norm(beh["alpha_weights_df"].to_numpy(dtype=float), axis=0)
    np.testing.assert_allclose(norms, np.ones(6), atol=1e-6)


def test_selection_hook_restoration_on_exception() -> None:
    orig = SelectionLogic.apply_action

    def bad_hook(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        with diag._patched_selection_apply(bad_hook, orig, sub_env=None):
            assert SelectionLogic.apply_action is not orig
            SelectionLogic.apply_action(pd.DataFrame(), np.zeros(16))

    assert SelectionLogic.apply_action is orig
