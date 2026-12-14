import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pytest
import torch

from core.settings import TradingConfig
import rl_discovery.consolidation as cons


def _write_sub_batch_gen(
    root: Path,
    gen: int,
    dates: pd.DatetimeIndex,
    seeds: Sequence[int] = (42, 101, 777, 26, 115, 655),
    daily_alpha: float = 0.0006,
    cache_a: str = "alpha_cache_41d_2015.parquet",
    cache_b: str = "alpha_cache_41d_2015.parquet",
    max_chunk: int = 2,
    bm_shift: float = 0.0,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        rng = np.random.default_rng(s)
        n = len(dates)
        bm = 0.0003 + 0.008 * np.sin(np.arange(n) * 0.37) + bm_shift
        net = bm + daily_alpha + 0.003 * rng.normal(0.0, 1.0, size=n)
        eq = np.cumprod(1.0 + net)
        bm_eq = np.cumprod(1.0 + bm)
        df = pd.DataFrame(
            {
                "date": dates,
                "net_daily_simple_ret": net,
                "bm_daily_simple_ret": bm,
                "alpha_daily_simple_ret": net - bm,
                "agent_equity": eq,
                "bm_equity": bm_eq,
                "alpha_equity": eq / np.maximum(bm_eq, 1e-8),
                "raw_actions": [
                    rng.normal(0.0, 0.4, size=16).tolist() for _ in range(n)
                ],
                "tickers": [["AAPL", "MSFT"] for _ in range(n)],
            }
        )
        df.to_parquet(root / f"blotter_continuous_s{s}_gen{gen}.parquet", index=False)

    chunk_specs = [
        {
            "chunk_id": cid,
            "deploy_start": str(dates[0].date()),
            "deploy_end": str(dates[-1].date()),
        }
        for cid in range(max_chunk + 1)
    ]

    for sub_key, sub_seeds, cache_file in (
        ("a", (42, 101, 777), cache_a),
        ("b", (26, 115, 655), cache_b),
    ):
        sub_dir = root / "model_checkpoints" / f"walk_forward_gen{gen}_sub_{sub_key}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        per_seed_c0: dict[str, Any] = {}
        for s in sub_seeds:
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
            for cid in range(max_chunk + 1):
                payload = {
                    "model_state_dict": {
                        "actor_mean.0.weight": torch.full((4, 4), float(s + cid)),
                        "actor_logstd": torch.full((1, 16), -0.5),
                    },
                    "epoch": 10 + cid,
                    "val_beta": 1.08,
                    "val_ir": 0.40,
                    "history": {"tournament_return_std": [0.001] * 15},
                    "source_tag": "fresh_sub",
                }
                torch.save(payload, sub_dir / f"model_chunk{cid}_s{s}_champion.pt")

        meta = {
            "generation": gen,
            "dev_oos_firewall": {
                "max_chunk": max_chunk,
                "is_full_horizon": max_chunk >= 4,
            },
            "chunk_specs": chunk_specs,
            "data_lineage": {"cache_file": cache_file},
            "trading_config": TradingConfig().to_dict(),
            "learning_health": {"frozen_c0_counterfactual": {"per_seed": per_seed_c0}},
        }
        (sub_dir / "run_metadata.json").write_text(json.dumps(meta), encoding="utf-8")


def test_consolidation_dev_oos_firewall_and_fresh_sub_priority(tmp_path: Path) -> None:
    dates = pd.bdate_range("2022-03-25", "2024-03-20")
    _write_sub_batch_gen(tmp_path, gen=60, dates=dates, max_chunk=2)

    stale_dir = tmp_path / "model_checkpoints" / "walk_forward_gen60"
    stale_dir.mkdir(parents=True, exist_ok=True)
    stale_ckpt = stale_dir / "model_chunk0_s42_champion.pt"
    torch.save({"source_tag": "stale_unified"}, stale_ckpt)

    res = cons.run_consolidation(generations=[60], output_dir=tmp_path)
    assert isinstance(res, dict)
    assert res["generation"] == 60
    assert (tmp_path / "blotter_continuous_ex_post_blend_gen60.parquet").is_file()
    assert not (
        tmp_path
        / "canonical_anchors"
        / "blotter_continuous_ex_post_blend_gen60.parquet"
    ).exists()
    assert not (tmp_path / "canonical_anchors" / "run_metadata_gen60.json").exists()

    reloaded = torch.load(stale_ckpt, map_location="cpu", weights_only=False)
    assert reloaded["source_tag"] == "fresh_sub"

    manifest = json.loads((stale_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert manifest["dev_oos_firewall"]["lockbox_sealed"] is True
    c0_cf = manifest["learning_health"]["frozen_c0_counterfactual"]
    assert c0_cf["blend_delta_ir_adapt"] == pytest.approx(
        c0_cf["blend_ir_wf"] - c0_cf["blend_ir_c0"]
    )
    assert "wf_net_rets" not in c0_cf["per_seed"]["42"]


def test_consolidation_fails_hard_on_cache_or_config_divergence(tmp_path: Path) -> None:
    dates = pd.bdate_range("2022-03-25", "2023-03-24")
    _write_sub_batch_gen(
        tmp_path,
        gen=61,
        dates=dates,
        cache_a="cache_a.parquet",
        cache_b="cache_b.parquet",
    )
    with pytest.raises(ValueError, match="Feature Cache Lineage Divergence"):
        cons.run_consolidation(generations=[61], output_dir=tmp_path)

    sub_b_meta = (
        tmp_path
        / "model_checkpoints"
        / "walk_forward_gen61_sub_b"
        / "run_metadata.json"
    )
    meta = json.loads(sub_b_meta.read_text(encoding="utf-8"))
    meta["data_lineage"]["cache_file"] = "cache_a.parquet"
    meta["trading_config"]["beta_penalty_lambda"] = 0.999
    sub_b_meta.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError, match="TradingConfig Divergence"):
        cons.run_consolidation(generations=[61], output_dir=tmp_path)


def test_comparison_aligns_mismatched_horizons_and_checks_bm_parity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d_long = pd.bdate_range("2022-03-25", "2025-06-01")
    d_short = pd.bdate_range("2022-03-25", "2024-03-20")
    _write_sub_batch_gen(tmp_path, gen=55, dates=d_long, daily_alpha=0.0002)
    _write_sub_batch_gen(tmp_path, gen=60, dates=d_short, daily_alpha=0.0008)

    res = cons.run_consolidation(generations=[55, 60], output_dir=tmp_path)
    assert set(res.keys()) == {55, 60}
    out = capsys.readouterr().out
    assert "Horizon Alignment Active" in out

    _write_sub_batch_gen(
        tmp_path, gen=62, dates=d_short, daily_alpha=0.0008, bm_shift=0.01
    )
    with pytest.raises(AssertionError, match="Benchmark return mismatch"):
        cons.run_consolidation(generations=[55, 62], output_dir=tmp_path)
