"""
Master Ensemble Consolidation & Institutional Scorecard Engine.
Executes headless post-flight consolidation across parallel walk-forward sub-batches.
Integrates constituent blotters, verifies linear associativity, unifies model checkpoints,
audits institutional gates, and records multi-instance hardware and PyTorch provenance.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch

from core.paths import OUTPUT_DIR
from core.settings import CacheConfig, TradingConfig
from rl_discovery.diagnostics import (
    DEFAULT_SEEDS,
    SUB_BATCH_SEEDS,
    discover_generations,
    resolve_blotter_path,
    slice_and_rebase_blotter,
)
from run_walk_forward import (
    CHUNK_SPECS,
    compute_institutional_metrics,
    compute_institutional_scorecard,
    compute_learning_health_summary,
    get_cpu_model,
    get_cpu_type,
    merge_frozen_c0_per_seed,
    synthesize_ex_post_blend,
)


def resolve_target_generations(
    target_gens: Optional[Union[int, Sequence[int]]] = None,
    output_dir: Path = OUTPUT_DIR,
) -> List[int]:
    """Resolves target generations prioritizing explicit argument -> auto-detect."""
    if target_gens is not None:
        if isinstance(target_gens, (int, np.integer)):
            return [int(target_gens)]
        return sorted({int(g) for g in target_gens})

    available = discover_generations(output_dir)
    if len(available) >= 2:
        latest_pair = available[-2:]
        print(
            f"🔍 Auto-detected latest generation pair for comparison: Gen {latest_pair} (Available: {available})"
        )
        return latest_pair
    if available:
        latest = [available[-1]]
        print(
            f"🔍 Auto-detected single latest generation: Gen {latest[0]} (Available: {available})"
        )
        return latest

    return [40, 41]


def load_and_verify_blotters(
    generation: int,
    seeds: Sequence[int],
    output_dir: Path = OUTPUT_DIR,
) -> Dict[int, pd.DataFrame]:
    """Loads all constituent continuous blotters and verifies temporal index identity."""
    seed_blotters: Dict[int, pd.DataFrame] = {}
    missing_seeds: List[int] = []

    for s in seeds:
        blotter_path = resolve_blotter_path(generation, seed=s, output_dir=output_dir)
        if blotter_path is None:
            missing_seeds.append(s)
            continue
        seed_blotters[s] = pd.read_parquet(blotter_path)

    if missing_seeds:
        available = discover_generations(output_dir)
        raise FileNotFoundError(
            f"❌ Missing Gen {generation} constituent blotters for seeds: {missing_seeds}.\n"
            f"   Looking in: {output_dir}\n"
            f"   Available generations on disk: {available}\n"
            f"   Ensure both Sub-batch A (seeds {list(SUB_BATCH_SEEDS['a'])}) and "
            f"Sub-batch B (seeds {list(SUB_BATCH_SEEDS['b'])}) have completed and flushed to disk."
        )

    seed_list = list(seeds)
    ref_seed = seed_list[0]
    ref_df = seed_blotters[ref_seed]
    ref_len = len(ref_df)
    ref_dates = pd.to_datetime(ref_df["date"]).reset_index(drop=True)

    for s in seed_list[1:]:
        s_df = seed_blotters[s]
        if len(s_df) != ref_len:
            raise ValueError(
                f"🚨 Temporal Length Divergence: Seed {s} has {len(s_df)} sessions, "
                f"but Seed {ref_seed} has {ref_len} sessions."
            )
        s_dates = pd.to_datetime(s_df["date"]).reset_index(drop=True)
        if not s_dates.equals(ref_dates):
            raise ValueError(
                f"🚨 Date Index Divergence: Calendar alignment failed between seed {s} and {ref_seed}."
            )

        bm_ref = ref_df["bm_daily_simple_ret"].to_numpy(dtype=float)
        bm_s = s_df["bm_daily_simple_ret"].to_numpy(dtype=float)
        np.testing.assert_allclose(
            bm_s,
            bm_ref,
            atol=1e-7,
            err_msg=f"🚨 Benchmark return divergence detected in Seed {s} blotter.",
        )

    print(
        f"✅ Verified calendar and session alignment for all {len(seed_list)} seeds ({ref_len} market sessions)."
    )
    return seed_blotters


def consolidate_model_checkpoints(
    generation: int,
    seeds: Sequence[int],
    chunk_ids: Sequence[int],
    output_dir: Path = OUTPUT_DIR,
) -> Tuple[Path, Dict[str, Path]]:
    """Collects champion checkpoint weights from sub-batch directories into canonical directory."""
    canonical_ckpt_dir = (
        output_dir / "model_checkpoints" / f"walk_forward_gen{generation}"
    )
    canonical_ckpt_dir.mkdir(parents=True, exist_ok=True)

    sub_dirs = {
        "a": output_dir / "model_checkpoints" / f"walk_forward_gen{generation}_sub_a",
        "b": output_dir / "model_checkpoints" / f"walk_forward_gen{generation}_sub_b",
    }

    collected_checkpoints: Dict[str, Path] = {}

    for chunk_id in chunk_ids:
        for s in seeds:
            filename = f"model_chunk{chunk_id}_s{s}_champion.pt"
            canonical_path = canonical_ckpt_dir / filename

            sub_key = "a" if s in SUB_BATCH_SEEDS["a"] else "b"
            source_dir = sub_dirs[sub_key]
            source_path = source_dir / filename

            if source_path.exists():
                shutil.copyfile(source_path, canonical_path)
                collected_checkpoints[f"chunk{chunk_id}_s{s}"] = canonical_path
            elif canonical_path.exists():
                collected_checkpoints[f"chunk{chunk_id}_s{s}"] = canonical_path
            else:
                print(
                    f"⚠️ Warning: Checkpoint {filename} not found in {source_dir.name} or {canonical_ckpt_dir.name}"
                )

    expected_total = len(chunk_ids) * len(seeds)
    print(
        f"✅ Consolidated {len(collected_checkpoints)}/{expected_total} champion checkpoints into {canonical_ckpt_dir.name}/"
    )
    return canonical_ckpt_dir, collected_checkpoints


def extract_hardware_provenance(
    generation: int,
    output_dir: Path = OUTPUT_DIR,
) -> Dict[str, Any]:
    """Extracts hardware and PyTorch environment specs from sub-batch or unified manifests."""
    provenance: Dict[str, Any] = {
        "consolidation_host": {
            "cpu_type": get_cpu_type(),
            "cpu_model": get_cpu_model(),
            "platform": sys.platform,
            "torch_version": torch.__version__,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
    }

    for sub_key in ("a", "b"):
        sub_meta_path = (
            output_dir
            / "model_checkpoints"
            / f"walk_forward_gen{generation}_sub_{sub_key}"
            / "run_metadata.json"
        )
        if sub_meta_path.exists():
            try:
                sub_meta = json.loads(sub_meta_path.read_text(encoding="utf-8"))
                env = sub_meta.get("environment", {})
                provenance[f"sub_batch_{sub_key}"] = {
                    "cpu_type": env.get("cpu_type", "Unknown"),
                    "cpu_model": env.get("cpu_model", "Unknown"),
                    "platform": env.get("platform", "Unknown"),
                    "torch_version": env.get("torch_version", "Unknown"),
                    "device_name": env.get("device_name", "Unknown"),
                    "timestamp_utc": sub_meta.get("timestamp_utc", "Unknown"),
                }
            except Exception as exc:
                provenance[f"sub_batch_{sub_key}"] = {"error": str(exc)}
        else:
            provenance[f"sub_batch_{sub_key}"] = {"status": "metadata_not_found"}

    if (
        "cpu_type" not in provenance["sub_batch_a"]
        and "cpu_type" not in provenance["sub_batch_b"]
    ):
        for fallback_path in (
            output_dir
            / "model_checkpoints"
            / f"walk_forward_gen{generation}"
            / "run_metadata.json",
            output_dir / "canonical_anchors" / f"run_metadata_gen{generation}.json",
        ):
            if fallback_path.exists():
                try:
                    meta = json.loads(fallback_path.read_text(encoding="utf-8"))
                    prior_hw = meta.get("hardware_provenance", {})
                    for sub_key in ("a", "b"):
                        k = f"sub_batch_{sub_key}"
                        if (
                            isinstance(prior_hw.get(k), dict)
                            and "cpu_type" in prior_hw[k]
                        ):
                            provenance[k] = prior_hw[k]
                    break
                except Exception:
                    pass

    return provenance


def _format_runtime_summary(hardware_provenance: Dict[str, Any]) -> str:
    sub_a = hardware_provenance.get("sub_batch_a", {})
    sub_b = hardware_provenance.get("sub_batch_b", {})
    return (
        f"CPU(A={sub_a.get('cpu_type', 'N/A')}, B={sub_b.get('cpu_type', 'N/A')}) | "
        f"PyTorch(A={sub_a.get('torch_version', 'N/A')}, B={sub_b.get('torch_version', 'N/A')})"
    )


def audit_linear_associativity(
    seed_blotters: Dict[int, pd.DataFrame],
    df_blend: pd.DataFrame,
) -> None:
    """Enforces mathematical invariant: r_blend == 0.5 * (r_sub_a + r_sub_b)."""
    available = set(seed_blotters.keys())
    if not (
        set(SUB_BATCH_SEEDS["a"]).issubset(available)
        and set(SUB_BATCH_SEEDS["b"]).issubset(available)
    ):
        return

    rets_a = np.mean(
        [
            seed_blotters[s]["net_daily_simple_ret"].to_numpy(dtype=float)
            for s in SUB_BATCH_SEEDS["a"]
        ],
        axis=0,
    )
    rets_b = np.mean(
        [
            seed_blotters[s]["net_daily_simple_ret"].to_numpy(dtype=float)
            for s in SUB_BATCH_SEEDS["b"]
        ],
        axis=0,
    )
    blend_rets = df_blend["net_daily_simple_ret"].to_numpy(dtype=float)
    sub_mean_rets = 0.5 * (rets_a + rets_b)

    np.testing.assert_allclose(
        blend_rets,
        sub_mean_rets,
        atol=1e-12,
        err_msg="🚨 Linear return blending associativity violated across sub-batches!",
    )
    print("✅ Verified linear return blending associativity across Sub-batch A and B.")


def extract_manifest_cache_file(manifest: Dict[str, Any]) -> Optional[str]:
    """Safely extracts cache_file name from a manifest dictionary."""
    if not isinstance(manifest, dict):
        return None
    data_lineage = manifest.get("data_lineage")
    if isinstance(data_lineage, dict) and "cache_file" in data_lineage:
        val = data_lineage.get("cache_file")
        if val and str(val) != "N/A":
            return Path(str(val)).name
    if "cache_file" in manifest:
        val = manifest.get("cache_file")
        if val and str(val) != "N/A":
            return Path(str(val)).name
    return None


def resolve_and_verify_cache_file(
    generation: int,
    output_dir: Path = OUTPUT_DIR,
) -> str:
    """Resolves and validates identical cache_file across Sub-batch A and B."""
    sub_caches: Dict[str, str] = {}

    for sub_key in ("a", "b"):
        sub_meta_path = (
            output_dir
            / "model_checkpoints"
            / f"walk_forward_gen{generation}_sub_{sub_key}"
            / "run_metadata.json"
        )
        if not sub_meta_path.exists():
            anchor_sub_path = (
                output_dir
                / "canonical_anchors"
                / f"run_metadata_gen{generation}_sub_{sub_key}.json"
            )
            if anchor_sub_path.exists():
                sub_meta_path = anchor_sub_path

        if sub_meta_path.exists():
            try:
                sub_meta = json.loads(sub_meta_path.read_text(encoding="utf-8"))
                cf = extract_manifest_cache_file(sub_meta)
                if cf:
                    sub_caches[sub_key] = cf
            except Exception as exc:
                print(
                    f"⚠️ Warning: Could not read manifest from {sub_meta_path.name}: {exc}"
                )

    if "a" in sub_caches and "b" in sub_caches:
        if sub_caches["a"] != sub_caches["b"]:
            raise ValueError(
                f"🚨 Feature Cache Lineage Divergence in Generation {generation}: "
                f"Sub-batch A used '{sub_caches['a']}', but Sub-batch B used '{sub_caches['b']}'. "
                f"Both sub-batches must be trained on the exact same cache file."
            )
        print(
            f"✅ Verified identical feature cache across Sub-batch A and B: {sub_caches['a']}"
        )
        return sub_caches["a"]

    if "a" in sub_caches:
        print(f"ℹ️ Resolved cache file from Sub-batch A manifest: {sub_caches['a']}")
        return sub_caches["a"]
    if "b" in sub_caches:
        print(f"ℹ️ Resolved cache file from Sub-batch B manifest: {sub_caches['b']}")
        return sub_caches["b"]

    for fallback_path in (
        output_dir
        / "model_checkpoints"
        / f"walk_forward_gen{generation}"
        / "run_metadata.json",
        output_dir / "canonical_anchors" / f"run_metadata_gen{generation}.json",
    ):
        if fallback_path.exists():
            try:
                fallback_meta = json.loads(fallback_path.read_text(encoding="utf-8"))
                cf = extract_manifest_cache_file(fallback_meta)
                if cf:
                    print(
                        f"ℹ️ Resolved cache file from existing manifest ({fallback_path.name}): {cf}"
                    )
                    return cf
            except Exception:
                pass

    default_cf = CacheConfig.get_filename()
    print(
        f"⚠️ Warning: No sub-batch manifests found for Gen {generation}; defaulting cache to: {default_cf}"
    )
    return default_cf


def resolve_and_verify_trading_config(
    generation: int,
    output_dir: Path,
    fallback_config: TradingConfig,
) -> Dict[str, Any]:
    """Preserves each generation's recorded trading_config and verifies sub-batch parity."""
    sub_configs: Dict[str, Dict[str, Any]] = {}

    for sub_key in ("a", "b"):
        sub_meta_path = (
            output_dir
            / "model_checkpoints"
            / f"walk_forward_gen{generation}_sub_{sub_key}"
            / "run_metadata.json"
        )
        if sub_meta_path.exists():
            sub_meta = json.loads(sub_meta_path.read_text(encoding="utf-8"))
            tc = sub_meta.get("trading_config")
            if isinstance(tc, dict):
                sub_configs[sub_key] = tc

    if "a" in sub_configs and "b" in sub_configs:
        if sub_configs["a"] != sub_configs["b"]:
            raise ValueError(
                f"🚨 TradingConfig Divergence in Generation {generation}: "
                f"Sub-batch A and Sub-batch B were launched with different parameters."
            )
        return sub_configs["a"]

    if "a" in sub_configs:
        return sub_configs["a"]
    if "b" in sub_configs:
        return sub_configs["b"]

    for fallback_path in (
        output_dir
        / "model_checkpoints"
        / f"walk_forward_gen{generation}"
        / "run_metadata.json",
        output_dir / "canonical_anchors" / f"run_metadata_gen{generation}.json",
    ):
        if fallback_path.exists():
            meta = json.loads(fallback_path.read_text(encoding="utf-8"))
            tc = meta.get("trading_config")
            if isinstance(tc, dict):
                return tc

    return fallback_config.to_dict()


def resolve_sub_batch_lineage(
    generation: int,
    output_dir: Path = OUTPUT_DIR,
) -> Dict[str, Any]:
    """Resolves active chunk_specs, dev_oos_firewall, and sub-batch learning_health across A/B."""
    sub_metas: Dict[str, Dict[str, Any]] = {}
    for sub_key in ("a", "b"):
        sub_meta_path = (
            output_dir
            / "model_checkpoints"
            / f"walk_forward_gen{generation}_sub_{sub_key}"
            / "run_metadata.json"
        )
        if sub_meta_path.exists():
            sub_metas[sub_key] = json.loads(sub_meta_path.read_text(encoding="utf-8"))

    if "a" in sub_metas and "b" in sub_metas:
        fw_a = sub_metas["a"].get("dev_oos_firewall", {})
        fw_b = sub_metas["b"].get("dev_oos_firewall", {})
        if fw_a != fw_b:
            raise ValueError(
                f"🚨 Firewall Divergence in Gen {generation}: Sub-batch A ({fw_a}) != Sub-batch B ({fw_b})."
            )

    ref_meta = sub_metas.get("a") or sub_metas.get("b") or {}
    active_chunk_specs = ref_meta.get("chunk_specs")
    if isinstance(active_chunk_specs, list) and active_chunk_specs:
        chunk_ids = [int(c["chunk_id"]) for c in active_chunk_specs]
    else:
        active_chunk_specs = CHUNK_SPECS
        chunk_ids = [int(c["chunk_id"]) for c in CHUNK_SPECS]

    full_max = max(int(c["chunk_id"]) for c in CHUNK_SPECS)
    fw = ref_meta.get("dev_oos_firewall", {})
    max_chunk = int(fw.get("max_chunk", max(chunk_ids)))
    is_full_horizon = bool(fw.get("is_full_horizon", max_chunk >= full_max))

    merged_per_seed_c0: Dict[str, Any] = {}
    for sub_meta in sub_metas.values():
        lh = sub_meta.get("learning_health", {})
        c0 = lh.get("frozen_c0_counterfactual", {})
        for sk, sv in c0.get("per_seed", {}).items():
            merged_per_seed_c0[str(sk)] = sv

    frozen_c0_merged = merge_frozen_c0_per_seed(merged_per_seed_c0, compact=True)
    return {
        "chunk_specs": active_chunk_specs,
        "chunk_ids": chunk_ids,
        "max_chunk": max_chunk,
        "is_full_horizon": is_full_horizon,
        "frozen_c0_data": frozen_c0_merged,
    }


def _consolidate_single_generation(
    generation: int,
    seeds: List[int],
    config: TradingConfig,
    output_dir: Path = OUTPUT_DIR,
) -> Dict[str, Any]:
    """Executes end-to-end post-flight consolidation and scorecard audit for a single generation."""
    print("\n" + "=" * 78)
    print(
        f"🏛️ MASTER ENSEMBLE CONSOLIDATION: GENERATION {generation} ({len(seeds)} SEEDS)"
    )
    print(f"⚙️ Target Benchmark              : {config.benchmark}")
    print(f"⚖️ Minimum Active Tilt           : {config.min_active_tilt:.2f}")
    print("=" * 78)

    lineage = resolve_sub_batch_lineage(generation=generation, output_dir=output_dir)
    active_chunk_specs = lineage["chunk_specs"]
    chunk_ids = lineage["chunk_ids"]
    max_chunk = lineage["max_chunk"]
    is_full_horizon = lineage["is_full_horizon"]

    seed_blotters = load_and_verify_blotters(
        generation=generation, seeds=seeds, output_dir=output_dir
    )
    df_blend = synthesize_ex_post_blend(seed_blotters)
    audit_linear_associativity(seed_blotters, df_blend)

    canonical_ckpt_dir, checkpoint_paths = consolidate_model_checkpoints(
        generation=generation,
        seeds=seeds,
        chunk_ids=chunk_ids,
        output_dir=output_dir,
    )

    hardware_provenance = extract_hardware_provenance(
        generation=generation, output_dir=output_dir
    )
    sub_a_env = hardware_provenance.get("sub_batch_a", {})
    sub_b_env = hardware_provenance.get("sub_batch_b", {})
    cpu_a, cpu_b = sub_a_env.get("cpu_type"), sub_b_env.get("cpu_type")
    torch_a, torch_b = sub_a_env.get("torch_version"), sub_b_env.get("torch_version")

    if cpu_a and cpu_b and cpu_a != cpu_b:
        print(
            f"⚠️ Hardware Vendor Mismatch in Gen {generation}: Sub-batch A ({cpu_a}) != Sub-batch B ({cpu_b})"
        )
    elif cpu_a and cpu_b:
        print(f"✅ Verified homogeneous CPU vendor across Sub-batch A and B: {cpu_a}")

    if torch_a and torch_b:
        if torch_a != torch_b:
            print(
                f"⚠️ PyTorch Version Mismatch in Gen {generation}: Sub-batch A ({torch_a}) != Sub-batch B ({torch_b})"
            )
        else:
            print(f"✅ Verified PyTorch version across Sub-batch A and B: {torch_a}")
    elif torch_a or torch_b:
        print(f"ℹ️ Recorded PyTorch version for Gen {generation}: {torch_a or torch_b}")

    eval_bundle = compute_institutional_scorecard(
        df_blend=df_blend, seed_blotters=seed_blotters, seeds=seeds
    )
    seed_metrics = eval_bundle["seed_metrics"]
    blend_metrics = eval_bundle["blend_metrics"]
    seed_sharpe_std = eval_bundle["seed_sharpe_std"]
    div_ratio = eval_bundle["diversification_ratio"]
    scorecard = eval_bundle["scorecard"]
    verdict = eval_bundle["verdict"]
    gate_consistency = scorecard["gate_multi_seed_consistency"]["pass"]
    gate_ir = scorecard["gate_information_ratio"]["pass"]
    gate_mdd = scorecard["gate_drawdown_defense"]["pass"]
    gate_beta = scorecard["gate_beta_discipline"]["pass"]
    gate_div = scorecard["gate_ensemble_synergy"]["pass"]

    master_blotter_path = (
        output_dir / f"blotter_continuous_ex_post_blend_gen{generation}.parquet"
    )
    df_blend.to_parquet(master_blotter_path, index=False)
    print(f"💾 Saved Master Blended Blotter: {master_blotter_path.name}")

    canonical_dir = output_dir / "canonical_anchors"
    canonical_dir.mkdir(parents=True, exist_ok=True)
    if is_full_horizon:
        canonical_blend_path = (
            canonical_dir / f"blotter_continuous_ex_post_blend_gen{generation}.parquet"
        )
        df_blend.to_parquet(canonical_blend_path, index=False)
        print(f"💾 Synchronized Canonical Anchor: {canonical_blend_path.name}")
    else:
        canonical_blend_path = master_blotter_path
        print(
            f"🔒 Dev-OOS Firewall active (max_chunk={max_chunk}): "
            "Skipping canonical_anchors overwrite."
        )

    chunk_deploy_metrics: Dict[str, Dict[str, float]] = {}
    for chunk in active_chunk_specs:
        cid = int(chunk["chunk_id"])
        d_start = pd.Timestamp(chunk["deploy_start"])
        d_end = (
            pd.Timestamp(chunk["deploy_end"])
            if chunk["deploy_end"] is not None
            else pd.to_datetime(df_blend["date"]).max()
        )
        for s in seeds:
            sub_s = slice_and_rebase_blotter(
                seed_blotters[s], start_date=d_start, end_date=d_end
            )
            if len(sub_s) > 1:
                cm = compute_institutional_metrics(sub_s)
                chunk_deploy_metrics[f"chunk{cid}_s{s}"] = {
                    "beta": float(cm["beta"]),
                    "information_ratio": float(cm["information_ratio"]),
                }

    learning_health = compute_learning_health_summary(
        seed_blotters=seed_blotters,
        checkpoint_paths=checkpoint_paths,
        seeds=seeds,
        chunk_deploy_metrics=chunk_deploy_metrics,
        frozen_c0_data=lineage["frozen_c0_data"],
    )

    resolved_cache_file = resolve_and_verify_cache_file(
        generation=generation, output_dir=output_dir
    )
    min_date_str = str(pd.to_datetime(df_blend["date"].min()).date())
    max_date_str = str(pd.to_datetime(df_blend["date"].max()).date())

    unified_manifest = {
        "generation": generation,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": verdict,
        "seeds": seeds,
        "dev_oos_firewall": {
            "max_chunk": max_chunk,
            "is_full_horizon": is_full_horizon,
            "lockbox_sealed": not is_full_horizon,
        },
        "hardware_provenance": hardware_provenance,
        "data_lineage": {
            "cache_file": resolved_cache_file,
            "sessions": len(df_blend),
            "start_date": min_date_str,
            "end_date": max_date_str,
            "calendar_start": min_date_str,
            "calendar_end": max_date_str,
        },
        "chunk_specs": active_chunk_specs,
        "trading_config": resolve_and_verify_trading_config(
            generation=generation, output_dir=output_dir, fallback_config=config
        ),
        "institutional_scorecard": scorecard,
        "blend_metrics": blend_metrics,
        "constituent_metrics": {str(k): v for k, v in seed_metrics.items()},
        "diversification_ratio": div_ratio,
        "learning_health": learning_health,
        "artifacts": {
            "master_blend_blotter": str(master_blotter_path),
            "canonical_blend_blotter": str(canonical_blend_path),
            "checkpoints": {k: str(v) for k, v in checkpoint_paths.items()},
        },
    }

    manifest_path = canonical_ckpt_dir / "run_metadata.json"
    manifest_path.write_text(
        json.dumps(unified_manifest, indent=2, default=str), encoding="utf-8"
    )
    if is_full_horizon:
        shutil.copyfile(
            manifest_path, canonical_dir / f"run_metadata_gen{generation}.json"
        )
    print(f"💾 Saved Unified Run Manifest: {manifest_path.name}")

    runtime_summary = _format_runtime_summary(hardware_provenance)
    print("\n" + "#" * 78)
    print(f"📊 INSTITUTIONAL SCORECARD: GENERATION {generation} MASTER BLEND")
    print(f"🖥️ Runtime : {runtime_summary}")
    print("#" * 78)
    print(
        f"{'Seed / Metric':<14} | {'Tot Ret':<9} | {'Sharpe':<7} | {'IR':<7} | {'Max DD':<9} | {'Beta':<6}"
    )
    print("-" * 78)
    for s in seeds:
        m = seed_metrics[s]
        print(
            f"Seed {s:<9} | {m['total_return']*100:+7.2f}% | {m['sharpe_ratio']:6.3f} | {m['information_ratio']:6.3f} | {m['max_drawdown']*100:+7.2f}% | {m['beta']:5.2f}"
        )
    print("-" * 78)
    bm_ret = blend_metrics["bm_total_return"] * 100
    print(
        f"Benchmark ({config.benchmark:<4}) | {bm_ret:+7.2f}% |   N/A   |   N/A   |   N/A     |  1.00"
    )
    print(
        f"MASTER BLEND   | {blend_metrics['total_return']*100:+7.2f}% | {blend_metrics['sharpe_ratio']:6.3f} | {blend_metrics['information_ratio']:6.3f} | {blend_metrics['max_drawdown']*100:+7.2f}% | {blend_metrics['beta']:5.2f}"
    )
    print("#" * 78)
    print(f"GATE AUDIT RESULTS [VERDICT: {verdict}]")
    print(
        f"  1. Multi-Seed Consistency (std) : {seed_sharpe_std:.3f} [<= 0.150]  -> {'✅ PASS' if gate_consistency else '❌ FAIL'}"
    )
    print(
        f"  2. Blended Information Ratio    : {blend_metrics['information_ratio']:.3f} [>= 0.500]  -> {'✅ PASS' if gate_ir else '❌ FAIL'}"
    )
    print(
        f"  3. Maximum Drawdown Defense     : {blend_metrics['max_drawdown']*100:+.2f}% [>= -25.0%] -> {'✅ PASS' if gate_mdd else '❌ FAIL'}"
    )
    print(
        f"  4. Market Beta Discipline       : {blend_metrics['beta']:.3f} [0.90 - 1.25] -> {'✅ PASS' if gate_beta else '❌ FAIL'}"
    )
    print(
        f"  5. Diversification Synergy      : {div_ratio:.4f} [>= 1.050]  -> {'✅ PASS' if gate_div else '❌ FAIL'}"
    )
    print("-" * 78)

    c0_cf = learning_health.get("frozen_c0_counterfactual", {})
    act_s = learning_health.get("action_sensitivity", {})
    exp_h = learning_health.get("exploration_health", {})
    cal_h = learning_health.get("val_to_deploy_calibration", {})
    div_h = learning_health.get("behavioral_diversity", {})
    dir_str = (
        f"{c0_cf['blend_delta_ir_adapt']:+.3f} (WF={c0_cf['blend_ir_wf']:+.3f}, C0={c0_cf['blend_ir_c0']:+.3f})"
        if "blend_delta_ir_adapt" in c0_cf
        else "N/A"
    )
    p_drift = learning_health.get("param_cos_drift_c0_to_latest_dev")
    p_drift_str = f"{p_drift:.2e}" if p_drift is not None else "N/A"
    std_t_str = f"{act_s['std_t_mean']:.4f}" if "std_t_mean" in act_s else "N/A"
    unpin_str = (
        f"{exp_h['unpinned_logstd_pct']:.1f}%"
        if exp_h.get("unpinned_logstd_pct") is not None
        else "N/A"
    )
    bgap_str = (
        f"{cal_h['mean_abs_beta_gap']:.3f}"
        if cal_h.get("mean_abs_beta_gap") is not None
        else "N/A"
    )
    ir_rat_str = (
        f"{cal_h['ir_deploy_over_val']:.2f}"
        if cal_h.get("ir_deploy_over_val") is not None
        else "N/A"
    )
    arc_str = (
        f"{div_h['pairwise_active_ret_corr']:.4f}"
        if div_h.get("pairwise_active_ret_corr") is not None
        else "N/A"
    )
    jacc_str = (
        f"{div_h['pairwise_jaccard']:.4f}"
        if div_h.get("pairwise_jaccard") is not None
        else "N/A"
    )
    print("LEARNING HEALTH SCORECARD (Dev-OOS <= 2025-03-24)")
    print(
        f"  1. Frozen-C0 dIR_adapt          : {dir_str} | ParamCosDrift: {p_drift_str}"
    )
    print(f"  2. Action Sensitivity std_t(A)  : {std_t_str}")
    print(f"  3. Unpinned actor_logstd %      : {unpin_str}")
    print(f"  4. Val-to-Deploy |dBeta|, IR_r  : {bgap_str}, {ir_rat_str}")
    print(f"  5. Pairwise ActiveCorr / Jacc   : {arc_str} / {jacc_str}")
    print("#" * 78 + "\n")

    return {
        "generation": generation,
        "verdict": verdict,
        "scorecard": scorecard,
        "blend_metrics": blend_metrics,
        "seed_metrics": seed_metrics,
        "diversification_ratio": div_ratio,
        "seed_sharpe_std": seed_sharpe_std,
        "learning_health": learning_health,
        "hardware_provenance": hardware_provenance,
        "manifest_path": str(manifest_path),
        "df_blend": df_blend,
        "seed_blotters": seed_blotters,
        "seeds": seeds,
    }


def render_generation_comparison(
    res_base: Dict[str, Any],
    res_cand: Dict[str, Any],
    config: TradingConfig,
) -> None:
    """Renders Quant-GRPO Head-to-Head Comparative Delta Audit on exact aligned dates."""
    gen_base = res_base["generation"]
    gen_cand = res_cand["generation"]

    df_b_raw = res_base["df_blend"]
    df_c_raw = res_cand["df_blend"]
    dates_b = pd.DatetimeIndex(pd.to_datetime(df_b_raw["date"]))
    dates_c = pd.DatetimeIndex(pd.to_datetime(df_c_raw["date"]))
    common_dates = dates_b.intersection(dates_c).sort_values()

    if len(common_dates) == 0:
        raise ValueError(
            f"🚨 Zero overlapping sessions between Gen {gen_base} and Gen {gen_cand}."
        )

    horizon_aligned = (len(dates_b) != len(common_dates)) or (
        len(dates_c) != len(common_dates)
    )
    if horizon_aligned:
        df_b_al = slice_and_rebase_blotter(df_b_raw, dates=common_dates)
        df_c_al = slice_and_rebase_blotter(df_c_raw, dates=common_dates)
        sb_b_al = {
            s: slice_and_rebase_blotter(df, dates=common_dates)
            for s, df in res_base["seed_blotters"].items()
        }
        sb_c_al = {
            s: slice_and_rebase_blotter(df, dates=common_dates)
            for s, df in res_cand["seed_blotters"].items()
        }
        eval_base = compute_institutional_scorecard(df_b_al, sb_b_al, res_base["seeds"])
        eval_cand = compute_institutional_scorecard(df_c_al, sb_c_al, res_cand["seeds"])
    else:
        df_b_al = df_b_raw
        df_c_al = df_c_raw
        eval_base = res_base
        eval_cand = res_cand

    np.testing.assert_allclose(
        df_b_al["bm_daily_simple_ret"].to_numpy(dtype=float),
        df_c_al["bm_daily_simple_ret"].to_numpy(dtype=float),
        atol=1e-7,
        err_msg=f"🚨 Benchmark return mismatch between Gen {gen_base} and Gen {gen_cand} on aligned calendar.",
    )

    m_base = eval_base["blend_metrics"]
    m_cand = eval_cand["blend_metrics"]
    sc_base = eval_base["scorecard"]
    sc_cand = eval_cand["scorecard"]
    div_base = eval_base["diversification_ratio"]
    div_cand = eval_cand["diversification_ratio"]
    std_base = eval_base["seed_sharpe_std"]
    std_cand = eval_cand["seed_sharpe_std"]
    verd_base = eval_base["verdict"]
    verd_cand = eval_cand["verdict"]
    hw_base = _format_runtime_summary(res_base.get("hardware_provenance", {}))
    hw_cand = _format_runtime_summary(res_cand.get("hardware_provenance", {}))

    gates_base_passed = sum(1 for g in sc_base.values() if g.get("pass", False))
    gates_cand_passed = sum(1 for g in sc_cand.values() if g.get("pass", False))

    d_tot_ret = m_cand["total_return"] - m_base["total_return"]
    d_bm_ret = m_cand["bm_total_return"] - m_base["bm_total_return"]
    d_excess = m_cand["excess_return"] - m_base["excess_return"]
    d_sharpe = m_cand["sharpe_ratio"] - m_base["sharpe_ratio"]
    d_ir = m_cand["information_ratio"] - m_base["information_ratio"]
    d_sortino = m_cand["sortino_ratio"] - m_base["sortino_ratio"]
    d_mdd = m_cand["max_drawdown"] - m_base["max_drawdown"]
    d_beta = m_cand["beta"] - m_base["beta"]
    d_div = div_cand - div_base
    d_std = std_cand - std_base
    d_gates = gates_cand_passed - gates_base_passed

    status_ir = "🟢 PASS" if sc_cand["gate_information_ratio"]["pass"] else "❌ FAIL"
    status_mdd = "🟢 PASS" if sc_cand["gate_drawdown_defense"]["pass"] else "❌ FAIL"
    status_beta = "🟢 PASS" if sc_cand["gate_beta_discipline"]["pass"] else "❌ FAIL"
    status_div = "🟢 PASS" if sc_cand["gate_ensemble_synergy"]["pass"] else "❌ FAIL"
    status_std = (
        "🟢 PASS" if sc_cand["gate_multi_seed_consistency"]["pass"] else "❌ FAIL"
    )

    promotion_badge = (
        "🏆 PROMOTION CONFIRMED"
        if verd_cand == "CONFIRMED"
        else (
            "🛑 REJECTED / REFUTED"
            if verd_cand == "REFUTED"
            else "⏳ INCONCLUSIVE PENDING GATES"
        )
    )

    d_start = common_dates.min().strftime("%Y-%m-%d")
    d_end = common_dates.max().strftime("%Y-%m-%d")
    print("=" * 102)
    print(
        f"⚖️ QUANT-GRPO HEAD-TO-HEAD COMPARATIVE AUDIT: GEN {gen_base} (BASELINE) vs GEN {gen_cand} (CANDIDATE)"
    )
    print(
        f"🏛️ Benchmark: {config.benchmark} | Holding Period: {config.holding_period}d | Aligned Window: {len(common_dates)}d ({d_start} -> {d_end})"
    )
    if horizon_aligned:
        print(
            f"📅 Horizon Alignment Active: Truncated comparison to common window [Gen {gen_base}={len(dates_b)}d, Gen {gen_cand}={len(dates_c)}d]"
        )
    print(f"🖥️ Gen {gen_base:<3} Runtime: {hw_base}")
    print(f"🖥️ Gen {gen_cand:<3} Runtime: {hw_cand}")
    print("=" * 102)
    base_lbl = f"Gen {gen_base}"
    cand_lbl = f"Gen {gen_cand}"
    print(
        f"{'Institutional Metric':<32} | {base_lbl:<12} | {cand_lbl:<12} | {'Delta (Δ)':<12} | {'Candidate Gate'}"
    )
    print("-" * 102)
    print(
        f"{'Total Portfolio Return':<32} | {m_base['total_return']*100:+10.2f}% | {m_cand['total_return']*100:+10.2f}% | {d_tot_ret*100:+10.2f}% |"
    )
    bm_label = f"Benchmark Return ({config.benchmark})"
    print(
        f"{bm_label:<32} | {m_base['bm_total_return']*100:+10.2f}% | {m_cand['bm_total_return']*100:+10.2f}% | {d_bm_ret*100:+10.2f}% |"
    )
    print(
        f"{'Cumulative Excess Alpha':<32} | {m_base['excess_return']*100:+10.2f}% | {m_cand['excess_return']*100:+10.2f}% | {d_excess*100:+10.2f}% |"
    )
    print(
        f"{'Blended Sharpe Ratio':<32} | {m_base['sharpe_ratio']:11.3f}  | {m_cand['sharpe_ratio']:11.3f}  | {d_sharpe:+11.3f}  |"
    )
    print(
        f"{'Information Ratio (IR)':<32} | {m_base['information_ratio']:11.3f}  | {m_cand['information_ratio']:11.3f}  | {d_ir:+11.3f}  | [>= 0.500] {status_ir}"
    )
    print(
        f"{'Sortino Ratio':<32} | {m_base['sortino_ratio']:11.3f}  | {m_cand['sortino_ratio']:11.3f}  | {d_sortino:+11.3f}  |"
    )
    print(
        f"{'Maximum Drawdown (Max DD)':<32} | {m_base['max_drawdown']*100:+10.2f}% | {m_cand['max_drawdown']*100:+10.2f}% | {d_mdd*100:+10.2f}% | [>= -25.0%] {status_mdd}"
    )
    print(
        f"{'Realized Market Beta':<32} | {m_base['beta']:11.3f}  | {m_cand['beta']:11.3f}  | {d_beta:+11.3f}  | [0.90-1.25] {status_beta}"
    )
    print(
        f"{'Diversification Synergy Ratio':<32} | {div_base:11.4f}  | {div_cand:11.4f}  | {d_div:+11.4f}  | [>= 1.050] {status_div}"
    )
    print(
        f"{'Seed Consistency σ(Sharpe)':<32} | {std_base:11.3f}  | {std_cand:11.3f}  | {d_std:+11.3f}  | [<= 0.150] {status_std}"
    )
    print("-" * 102)
    gates_base_str = f"{gates_base_passed} / 5"
    gates_cand_str = f"{gates_cand_passed} / 5"
    d_gates_str = f"{d_gates:+d}"
    print(
        f"{'INSTITUTIONAL GATES PASSED':<32} | {gates_base_str:<12} | {gates_cand_str:<12} | {d_gates_str:<12} |"
    )
    print(
        f"{'SCIENTIFIC RESEARCH VERDICT':<32} | {verd_base:<12} | {verd_cand:<12} | {'':<12} | {promotion_badge}"
    )
    print("=" * 102 + "\n")


def run_consolidation(
    generations: Optional[Union[int, Sequence[int]]] = None,
    seeds: Optional[List[int]] = None,
    config: Optional[TradingConfig] = None,
    output_dir: Path = OUTPUT_DIR,
) -> Union[Dict[str, Any], Dict[int, Dict[str, Any]]]:
    """Consolidates one or more generations and executes comparative audits when 2 are supplied."""
    target_gens = resolve_target_generations(generations, output_dir)
    seeds = list(seeds) if seeds is not None else list(DEFAULT_SEEDS)
    config = config or TradingConfig()

    available_gens = discover_generations(output_dir)
    print(f"📁 Available Generations on Disk : {available_gens}")
    print(f"🎯 Target Consolidation Queue    : Gen {target_gens}")

    results: Dict[int, Dict[str, Any]] = {}
    for gen in target_gens:
        results[gen] = _consolidate_single_generation(
            generation=gen, seeds=seeds, config=config, output_dir=output_dir
        )

    if len(target_gens) == 2:
        render_generation_comparison(
            res_base=results[target_gens[0]],
            res_cand=results[target_gens[1]],
            config=config,
        )

    if len(target_gens) == 1:
        return results[target_gens[0]]
    return results


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Master Ensemble Consolidation & Institutional Scorecard Engine"
    )
    parser.add_argument(
        "--generations",
        "--generation",
        "-g",
        nargs="+",
        type=int,
        default=None,
        help="One or two generation numbers to consolidate and compare (e.g. 59 60)",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default=None,
        help="Optional override for benchmark ticker",
    )
    parser.add_argument(
        "--min-active-tilt",
        type=float,
        default=None,
        help="Optional override for min_active_tilt",
    )

    args, _ = parser.parse_known_args(argv)
    cfg = TradingConfig()
    if args.benchmark is not None:
        cfg.benchmark = str(args.benchmark)
    if args.min_active_tilt is not None:
        cfg.min_active_tilt = float(args.min_active_tilt)

    t0 = time.time()
    run_consolidation(generations=args.generations, config=cfg)
    print(
        f"⏱️ Consolidation pipeline completed in {time.strftime('%H:%M:%S', time.gmtime(time.time() - t0))}"
    )


if __name__ == "__main__":
    main()
