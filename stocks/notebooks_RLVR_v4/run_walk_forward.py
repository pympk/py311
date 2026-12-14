"""
Walk-Forward Multi-Seed Ex-Post Blend Engine Orchestrator (Chunks 0..4).
Executes expanding walk-forward fine-tuning under Quant-GRPO (Group Relative Policy Optimization).
Decoupled: Zero critic parameters, zero value bootstrapping, zero GAE temporal discounting.
Strict Invariant: Zero inter-generation model migration. Each generation trains native weights.
"""

import os

# Strict Intra-Machine Thread Locking Protocol (Must precede numpy/torch imports)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import copy
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import platform
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch

from core.oracle import VectorizedGroupSleeveOracle
from core.paths import LOCAL_DATA_DIR, OUTPUT_DIR
from core.quant import QuantUtils
from core.settings import CacheConfig, TradingConfig
from data_pipeline.loader import load_processed_data
from data_pipeline.utils import get_master_trading_calendar
from rl_discovery.adapter import (
    ObservationScaler,
    make_eval_env,
    make_stratified_train_envs,
    sync_vector_env_scalers,
)
from rl_discovery.agent import AbsoluteZeroAgent
from rl_discovery.trainer import GRPORolloutBuffer, GRPOTrainer
from rl_discovery.validator import (
    AgentEvaluator,
    assert_chunk_split_invariants,
    build_purged_oos_val_split,
    evaluate_purged_val_blocks,
)

# =============================================================================
# WALK-FORWARD HORIZON DEFINITION CONTRACT (CHUNKS 0..4)
# =============================================================================
CHUNK_SPECS = [
    {
        "chunk_id": 0,
        "name": "Chunk_0_Base_Pretraining",
        "train_start": "2016-01-04",
        "train_end": "2022-03-24",
        "hist_cutoff_date": None,
        "deploy_start": "2022-03-25",
        "deploy_end": "2023-03-24",
        "is_base": True,
        "epochs": 90,
        "warmup_epochs": 25,
        "min_epochs": 90,
        "patience": 30,
        "lr": 2.0e-4,
        "kl_ref_coef": 0.0,
        "stratified_sampling": False,
    },
    {
        "chunk_id": 1,
        "name": "Chunk_1_FineTune_Y1",
        "train_start": "2016-01-04",
        "train_end": "2023-03-24",
        "hist_cutoff_date": "2022-03-24",
        "deploy_start": "2023-03-25",
        "deploy_end": "2024-03-24",
        "is_base": False,
        "epochs": 15,
        "warmup_epochs": 0,
        "min_epochs": 15,
        "patience": 15,
        "lr": 2.0e-5,
        "kl_ref_coef": 0.05,
        "stratified_sampling": True,
    },
    {
        "chunk_id": 2,
        "name": "Chunk_2_FineTune_Y2",
        "train_start": "2016-01-04",
        "train_end": "2024-03-24",
        "hist_cutoff_date": "2023-03-24",
        "deploy_start": "2024-03-25",
        "deploy_end": "2025-03-24",
        "is_base": False,
        "epochs": 15,
        "warmup_epochs": 0,
        "min_epochs": 15,
        "patience": 15,
        "lr": 2.0e-5,
        "kl_ref_coef": 0.05,
        "stratified_sampling": True,
    },
    {
        "chunk_id": 3,
        "name": "Chunk_3_FineTune_Y3",
        "train_start": "2016-01-04",
        "train_end": "2025-03-24",
        "hist_cutoff_date": "2024-03-24",
        "deploy_start": "2025-03-25",
        "deploy_end": "2026-03-24",
        "is_base": False,
        "epochs": 15,
        "warmup_epochs": 0,
        "min_epochs": 15,
        "patience": 15,
        "lr": 2.0e-5,
        "kl_ref_coef": 0.05,
        "stratified_sampling": True,
    },
    {
        "chunk_id": 4,
        "name": "Chunk_4_FineTune_Y4",
        "train_start": "2016-01-04",
        "train_end": "2026-03-24",
        "hist_cutoff_date": "2025-03-24",
        "deploy_start": "2026-03-25",
        "deploy_end": None,  # Dynamically binds to trading_calendar.max()
        "is_base": False,
        "epochs": 15,
        "warmup_epochs": 0,
        "min_epochs": 15,
        "patience": 15,
        "lr": 2.0e-5,
        "kl_ref_coef": 0.05,
        "stratified_sampling": True,
    },
]


def get_cpu_type() -> str:
    """Extracts CPU vendor string (e.g., 'AuthenticAMD', 'GenuineIntel') cross-platform."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        try:
            with open(cpuinfo, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.strip().startswith("vendor_id"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    proc_id = os.environ.get("PROCESSOR_IDENTIFIER", "")
    if "AuthenticAMD" in proc_id or "AMD" in proc_id:
        return "AuthenticAMD"
    if "GenuineIntel" in proc_id or "Intel" in proc_id:
        return "GenuineIntel"
    return platform.processor() or "Unknown"


def get_cpu_model() -> str:
    """Extracts CPU model name (e.g., 'AMD EPYC 7B12', 'Intel Xeon...') cross-platform."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        try:
            with open(cpuinfo, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.strip().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or "Unknown"


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)

    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass

    try:
        import threadpoolctl

        threadpoolctl.threadpool_limits(1)
    except ImportError:
        pass


def train_single_seed_chunk(
    seed: int,
    chunk_spec: Dict[str, Any],
    config: TradingConfig,
    feature_cube: pd.DataFrame,
    simple_ret_matrix: pd.DataFrame,
    macro_df: pd.DataFrame,
    cal_train: pd.DatetimeIndex,
    cal_val: Union[pd.DatetimeIndex, List[pd.DatetimeIndex]],
    hist_cutoff_idx: Optional[int],
    prior_checkpoint_path: Optional[Path],
    device: torch.device,
    checkpoint_dir: Path,
    generation: int = 40,
    force_retrain: bool = False,
    beta_matrix: Optional[pd.DataFrame] = None,
    valid_segments: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[Path, Dict[str, Any]]:
    chunk_id = chunk_spec["chunk_id"]
    best_checkpoint_path = checkpoint_dir / f"model_chunk{chunk_id}_s{seed}_champion.pt"

    if not force_retrain and best_checkpoint_path.exists():
        print(
            f"      ⏩ [CACHE HIT] Checkpoint exists: {best_checkpoint_path.name}. Skipping training."
        )
        payload = torch.load(
            best_checkpoint_path, map_location=device, weights_only=False
        )
        return best_checkpoint_path, payload.get("scaler_state", {})

    set_seed(seed)
    obs_dim = 3 * feature_cube.shape[1] + len(macro_df.columns)
    action_dim = feature_cube.shape[1] + 4

    agent = AbsoluteZeroAgent(obs_dim=obs_dim, action_dim=action_dim).to(device)
    ref_agent: Optional[AbsoluteZeroAgent] = None
    initial_scaler_state: Optional[Dict[str, Any]] = None

    kl_ref_coef = float(chunk_spec.get("kl_ref_coef", 0.0))

    if prior_checkpoint_path is not None and prior_checkpoint_path.exists():
        print(f"      [Warm-Start] Loading prior weights: {prior_checkpoint_path.name}")
        payload = torch.load(
            prior_checkpoint_path, map_location=device, weights_only=False
        )
        agent.load_state_dict(payload["model_state_dict"])
        initial_scaler_state = payload.get("scaler_state", None)

        if kl_ref_coef > 0.0:
            ref_agent = AbsoluteZeroAgent(obs_dim=obs_dim, action_dim=action_dim).to(
                device
            )
            ref_agent.load_state_dict(payload["model_state_dict"])
            ref_agent.eval()
            for p in ref_agent.parameters():
                p.requires_grad = False
            print(
                f"      [Behavioral Anchor] Initialized reference agent with kl_ref_coef={kl_ref_coef}"
            )

    num_envs = getattr(config, "num_envs", 8)
    num_steps = getattr(config, "num_steps", 512)
    mini_batch_size = getattr(config, "mini_batch_size", 256)
    group_size = getattr(config, "group_size", 8)

    envs = make_stratified_train_envs(
        feature_cube=feature_cube,
        simple_ret_matrix=simple_ret_matrix,
        calendar=cal_train,
        macro_df=macro_df,
        config=config,
        num_envs=num_envs,
        episode_steps=num_steps,
        hist_cutoff_idx=hist_cutoff_idx,
        initial_scaler_state=initial_scaler_state,
        seed=seed,
        beta_matrix=beta_matrix,
        valid_segments=valid_segments,
    )

    synced_scaler_state: Dict[str, Any] = envs.get_attr("scaler")[0].get_state()

    val_calendars = cal_val if isinstance(cal_val, list) else [cal_val]

    trainer = GRPOTrainer(
        agent=agent,
        lr=chunk_spec["lr"],
        clip_coef=config.clip_coef,
        ent_coef=config.entropy_coef_start,
        ref_agent=ref_agent,
        kl_ref_coef=kl_ref_coef,
        seed=seed,
    )

    buffer = GRPORolloutBuffer(
        num_steps=num_steps,
        group_size=group_size,
        obs_dim=obs_dim,
        action_dim=action_dim,
        num_envs=num_envs,
        device=device,
    )

    oracle = VectorizedGroupSleeveOracle(
        config=config,
        simple_ret_matrix=simple_ret_matrix,
        calendar=cal_train,
        beta_matrix=beta_matrix,
    )

    best_fitness = -np.inf
    best_scaler_state: Dict[str, Any] = initial_scaler_state or {}
    patience_counter = 0

    total_epochs = chunk_spec["epochs"]
    warmup_epochs = chunk_spec["warmup_epochs"]
    min_epochs = chunk_spec["min_epochs"]
    patience = chunk_spec["patience"]

    runtime_grid_params = {
        **config.to_dict(),
        **chunk_spec,
        "holding_period": config.holding_period,
        "benchmark": config.benchmark,
    }

    history: Dict[str, List[Any]] = {
        "epoch": [],
        "total_loss": [],
        "policy_loss": [],
        "entropy": [],
        "approx_kl": [],
        "clip_fraction": [],
        "ref_kl": [],
        "avg_reward": [],
        "step_reward": [],
        "group_advantage_mean": [],
        "group_advantage_std": [],
        "tournament_return_std": [],
        "val_fitness": [],
        "val_sharpe": [],
        "val_excess": [],
        "val_ir": [],
        "val_beta": [],
        "val_res_excess": [],
        "val_res_ir": [],
    }

    for epoch in range(total_epochs):
        t_epoch_start = time.time()
        obs, _ = envs.reset()
        epoch_rewards = []
        epoch_spreads = []

        for step in range(num_steps):
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                actions, logprobs = agent.sample_group_actions(
                    obs_tensor, group_size=group_size
                )

            # Temporal Leakage Tripwire: observation date strictly precedes T+1 execution
            raw_env_0 = envs.envs[0]
            sub_env_0: Any = getattr(
                raw_env_0, "env", getattr(raw_env_0, "unwrapped", raw_env_0)
            )
            curr_idx_0 = getattr(
                sub_env_0, "current_date_idx", getattr(sub_env_0, "current_idx", None)
            )
            if (
                curr_idx_0 is not None
                and hasattr(sub_env_0, "calendar")
                and (curr_idx_0 + 1) < len(sub_env_0.calendar)
            ):
                obs_date = sub_env_0.calendar[curr_idx_0]
                holding_start_date = sub_env_0.calendar[curr_idx_0 + 1]
                assert obs_date < holding_start_date, (
                    f"🚨 Temporal Leakage Tripwire: Observation date {obs_date} "
                    f"must be strictly before holding execution date {holding_start_date}."
                )

            # Pre-step observation extraction for hermetic date alignment
            group_rewards = torch.zeros((num_envs, group_size), device=device)
            for env_i in range(num_envs):
                raw_worker_env = envs.envs[env_i]
                sub_env: Any = getattr(
                    raw_worker_env,
                    "env",
                    getattr(raw_worker_env, "unwrapped", raw_worker_env),
                )
                obs_dict = sub_env._get_observation()
                ensemble_t = obs_dict["ensemble"]

                date_val = obs_dict.get("date", None)
                if date_val is None or date_val == pd.Timestamp.min:
                    curr_idx = getattr(
                        sub_env,
                        "current_date_idx",
                        getattr(sub_env, "current_idx", None),
                    )
                    if curr_idx is not None and hasattr(sub_env, "calendar"):
                        date_val = sub_env.calendar[curr_idx]

                if date_val is None or pd.isna(date_val):
                    raise ValueError(
                        f"Worker {env_i} could not resolve current decision date"
                    )
                date_ts = pd.Timestamp(date_val)
                res = oracle.evaluate_group_by_date(
                    ensemble=ensemble_t,
                    actions=actions[env_i],
                    date=date_ts,
                )
                group_rewards[env_i] = torch.tensor(
                    res.rewards, dtype=torch.float32, device=device
                )

            primary_actions = actions[:, 0, :].cpu().numpy()
            next_obs, step_rewards, terminations, truncations, infos = envs.step(
                primary_actions
            )

            mu_G = group_rewards.mean(dim=-1, keepdim=True)
            sigma_G = group_rewards.std(dim=-1, keepdim=True)
            epoch_spreads.append(float(sigma_G.mean().item()))
            group_adv = torch.where(
                sigma_G > 1e-8,
                (group_rewards - mu_G) / (sigma_G + 1e-8),
                torch.zeros_like(group_rewards),
            )

            buffer.add(
                obs=obs,
                actions=actions,
                logprobs=logprobs,
                advantages=group_adv,
                rewards=group_rewards,
            )
            epoch_rewards.append(float(np.mean(step_rewards)))
            obs = next_obs

        trainer.update_schedules(
            current_epoch=epoch + 1,
            total_epochs=total_epochs,
            ent_start=config.entropy_coef_start,
            ent_end=config.entropy_coef_end,
        )

        update_epochs = int(config.grpo_epochs)
        diag = trainer.update(
            buffer=buffer,
            update_epochs=update_epochs,
            mini_batch_size=mini_batch_size,
            stratified_sampling=chunk_spec.get("stratified_sampling", False),
        )
        buffer.reset()

        synced_scaler_state = sync_vector_env_scalers(envs, synced_scaler_state)
        val_res = evaluate_purged_val_blocks(
            agent=agent,
            feature_cube=feature_cube,
            simple_ret_matrix=simple_ret_matrix,
            macro_df=macro_df,
            config=config,
            scaler_state=synced_scaler_state,
            val_calendars=val_calendars,
            seed=seed,
            beta_matrix=beta_matrix,
            device=device,
        )

        raw_fitness = float(val_res["val_fitness"])
        fitness = raw_fitness if np.isfinite(raw_fitness) else -999.0

        ep_idx = epoch + 1
        mean_rew = float(np.mean(epoch_rewards)) if epoch_rewards else 0.0
        tot_l = float(diag.get("total_loss", 0.0))
        pol_l = float(diag.get("policy_loss", 0.0))
        ent_v = float(diag.get("entropy", 0.0))
        kl_v = float(diag.get("approx_kl", 0.0))
        clip_v = float(diag.get("clip_fraction", 0.0))
        ref_kl_v = float(diag.get("ref_kl", 0.0))
        adv_mean = float(diag.get("group_advantage_mean", 0.0))
        adv_std = float(diag.get("group_advantage_std", 1.0))
        tourn_std = float(
            diag.get(
                "tournament_return_std",
                np.mean(epoch_spreads) if epoch_spreads else 0.0,
            )
        )

        history["epoch"].append(ep_idx)
        history["total_loss"].append(tot_l)
        history["policy_loss"].append(pol_l)
        history["entropy"].append(ent_v)
        history["approx_kl"].append(kl_v)
        history["clip_fraction"].append(clip_v)
        history["ref_kl"].append(ref_kl_v)
        history["avg_reward"].append(mean_rew)
        history["step_reward"].append(mean_rew)
        history["group_advantage_mean"].append(adv_mean)
        history["group_advantage_std"].append(adv_std)
        history["tournament_return_std"].append(tourn_std)
        history["val_fitness"].append(fitness)
        history["val_sharpe"].append(float(val_res["sharpe_ratio"]))
        history["val_excess"].append(float(val_res["excess_return"]))
        history["val_ir"].append(float(val_res["information_ratio"]))
        history["val_beta"].append(float(val_res["val_beta"]))
        history["val_res_excess"].append(float(val_res["res_excess_return"]))
        history["val_res_ir"].append(float(val_res["res_information_ratio"]))

        is_warmup = (epoch + 1) <= warmup_epochs
        t_epoch_sec = time.time() - t_epoch_start
        new_best_flag = ""

        if not is_warmup and fitness > best_fitness and fitness > -900.0:
            best_fitness = fitness
            patience_counter = 0
            best_scaler_state = {
                "mean": synced_scaler_state["mean"].copy(),
                "var": synced_scaler_state["var"].copy(),
                "count": float(synced_scaler_state["count"]),
            }
            torch.save(
                {
                    "model_state_dict": agent.state_dict(),
                    "scaler_state": best_scaler_state,
                    "val_fitness": fitness,
                    "val_sharpe": val_res["sharpe_ratio"],
                    "val_excess": val_res["excess_return"],
                    "val_ir": val_res["information_ratio"],
                    "val_beta": val_res["val_beta"],
                    "val_res_excess": val_res["res_excess_return"],
                    "val_res_ir": val_res["res_information_ratio"],
                    "epoch": epoch + 1,
                    "seed": seed,
                    "chunk_id": chunk_id,
                    "generation": generation,
                    "grid_params": runtime_grid_params,
                    "holding_period": config.holding_period,
                    "benchmark": config.benchmark,
                    "history": {k: list(v) for k, v in history.items()},
                },
                best_checkpoint_path,
            )
            new_best_flag = f" ⭐ [NEW BEST! Fit: {fitness:.4f}]"
        else:
            if not is_warmup:
                patience_counter += 1

        warmup_tag = "🔥[WARMUP]" if is_warmup else f"P:{patience_counter}/{patience}"
        print(
            f"      [Chunk {chunk_id}|s{seed}] Ep {epoch+1:02d}/{total_epochs:02d} | "
            f"Rew: {mean_rew:+.4f} | "
            f"Sprd: {tourn_std*10000:.1f}bps | "
            f"Loss: {tot_l:.4f} | "
            f"RefKL: {ref_kl_v:.4f} | "
            f"Val Sh: {val_res['sharpe_ratio']:.3f} | "
            f"Exc: {val_res['excess_return']*100:+.2f}% | "
            f"ResA: {val_res['res_excess_return']*100:+.2f}% | "
            f"vB: {val_res['val_beta']:.2f} | "
            f"{t_epoch_sec:.1f}s | {warmup_tag}{new_best_flag}"
        )

        if (epoch + 1) >= min_epochs and patience_counter >= patience:
            print(
                f"      🛑 [Early Stop] Seed {seed} stopped at Epoch {epoch+1} (Best Fitness: {best_fitness:.4f})"
            )
            break

    if best_checkpoint_path.exists():
        champion_payload = torch.load(
            best_checkpoint_path, map_location=device, weights_only=False
        )
        champion_payload["history"] = {k: list(v) for k, v in history.items()}
        champion_payload["grid_params"] = runtime_grid_params
        champion_payload["generation"] = generation
        torch.save(champion_payload, best_checkpoint_path)
    else:
        if prior_checkpoint_path is not None and prior_checkpoint_path.exists():
            print(
                f"      ⚠️ [Fallback] Retaining prior weights: {prior_checkpoint_path.name}"
            )
            shutil.copyfile(prior_checkpoint_path, best_checkpoint_path)
            prior_payload = torch.load(
                prior_checkpoint_path, map_location=device, weights_only=False
            )
            prior_payload["history"] = {k: list(v) for k, v in history.items()}
            prior_payload["grid_params"] = runtime_grid_params
            prior_payload["generation"] = generation
            torch.save(prior_payload, best_checkpoint_path)
            best_scaler_state = prior_payload.get("scaler_state", best_scaler_state)
        else:
            torch.save(
                {
                    "model_state_dict": agent.state_dict(),
                    "scaler_state": best_scaler_state,
                    "epoch": total_epochs,
                    "seed": seed,
                    "chunk_id": chunk_id,
                    "generation": generation,
                    "grid_params": runtime_grid_params,
                    "holding_period": config.holding_period,
                    "benchmark": config.benchmark,
                    "history": {k: list(v) for k, v in history.items()},
                },
                best_checkpoint_path,
            )

    envs.close()
    del envs, buffer, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best_checkpoint_path, best_scaler_state


def stitch_continuous_blotters(
    chunk_blotters: List[List[Dict[str, Any]]],
) -> pd.DataFrame:
    """Stitches sequential deployment blotters using strict geometric compounding."""
    all_rows = []
    for blotter in chunk_blotters:
        all_rows.extend(blotter)

    df_stitched = (
        pd.DataFrame(all_rows)
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    net_rets = df_stitched["net_daily_simple_ret"].to_numpy(dtype=float)
    bm_rets = df_stitched["bm_daily_simple_ret"].to_numpy(dtype=float)

    p_curve = np.cumprod(1.0 + net_rets)
    bm_curve = np.cumprod(1.0 + bm_rets)
    alpha_curve = p_curve / np.maximum(bm_curve, 1e-8)

    df_stitched["agent_equity"] = p_curve
    df_stitched["bm_equity"] = bm_curve
    df_stitched["alpha_equity"] = alpha_curve

    return df_stitched


def synthesize_ex_post_blend(
    seed_blotters: Dict[int, pd.DataFrame],
) -> pd.DataFrame:
    """Synthesizes the ex-post blended portfolio from constituent seed blotters."""
    seeds = sorted(list(seed_blotters.keys()))
    if not seeds:
        raise ValueError("seed_blotters dictionary is empty")

    base_df = seed_blotters[seeds[0]].copy()
    num_sessions = len(base_df)

    for s in seeds[1:]:
        s_df = seed_blotters[s]
        if len(s_df) != num_sessions:
            raise ValueError(
                f"Seed {s} session count ({len(s_df)}) diverges from seed {seeds[0]} ({num_sessions})"
            )
        if not s_df["date"].equals(base_df["date"]):
            raise ValueError(
                f"Seed {s} date index diverges from seed {seeds[0]} reference dates"
            )

    rets_stack = np.stack(
        [seed_blotters[s]["net_daily_simple_ret"].to_numpy(dtype=float) for s in seeds],
        axis=0,
    )
    blend_net_rets = np.mean(rets_stack, axis=0)
    bm_rets = base_df["bm_daily_simple_ret"].to_numpy(dtype=float)

    p_curve = np.cumprod(1.0 + blend_net_rets)
    bm_curve = np.cumprod(1.0 + bm_rets)
    alpha_curve = p_curve / np.maximum(bm_curve, 1e-8)

    blend_df = base_df.copy()
    blend_df["net_daily_simple_ret"] = blend_net_rets
    blend_df["bm_daily_simple_ret"] = bm_rets
    blend_df["alpha_daily_simple_ret"] = blend_net_rets - bm_rets
    blend_df["agent_equity"] = p_curve
    blend_df["bm_equity"] = bm_curve
    blend_df["alpha_equity"] = alpha_curve
    numeric_cols = [
        "weight_active",
        "weight_benchmark",
        "weight_cash",
        "equity_exposure",
        "active_tilt",
        "basket_beta",
        "candidate_beta",
        "w_active_max",
        "gross_stock_daily_simple_ret",
        "gross_daily_simple_ret",
        "slippage_daily_simple_loss",
    ]
    for col in numeric_cols:
        if all(col in seed_blotters[s].columns for s in seeds):
            col_stack = np.stack(
                [seed_blotters[s][col].to_numpy(dtype=float) for s in seeds],
                axis=0,
            )
            blend_df[col] = np.mean(col_stack, axis=0)

    return blend_df


def compute_institutional_metrics(df_blotter: pd.DataFrame) -> Dict[str, float]:
    """Computes authoritative institutional risk/return metrics from continuous blotter."""
    net_arr = df_blotter["net_daily_simple_ret"].to_numpy(dtype=float)
    bm_arr = df_blotter["bm_daily_simple_ret"].to_numpy(dtype=float)
    eq_arr = df_blotter["agent_equity"].to_numpy(dtype=float)
    bm_eq_arr = df_blotter["bm_equity"].to_numpy(dtype=float)

    total_return = float(eq_arr[-1] - 1.0) if len(eq_arr) > 0 else 0.0
    bm_total_return = float(bm_eq_arr[-1] - 1.0) if len(bm_eq_arr) > 0 else 0.0
    excess_return = float(total_return - bm_total_return)

    mean_ret = float(np.mean(net_arr)) if len(net_arr) > 0 else 0.0
    std_ret = float(np.std(net_arr, ddof=1)) if len(net_arr) > 1 else 0.0
    sharpe = float((mean_ret / std_ret) * np.sqrt(252.0)) if std_ret > 1e-8 else 0.0

    spread = net_arr - bm_arr
    mean_spread = float(np.mean(spread)) if len(spread) > 0 else 0.0
    std_spread = float(np.std(spread, ddof=1)) if len(spread) > 1 else 0.0
    info_ratio = (
        float((mean_spread / std_spread) * np.sqrt(252.0)) if std_spread > 1e-8 else 0.0
    )

    downside = spread[spread < 0.0]
    downside_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 0.0
    sortino = (
        float((mean_spread / downside_std) * np.sqrt(252.0))
        if downside_std > 1e-8
        else 0.0
    )

    running_max = np.maximum.accumulate(eq_arr)
    drawdowns = (eq_arr - running_max) / np.maximum(running_max, 1e-8)
    max_dd = float(np.min(drawdowns)) if len(drawdowns) > 0 else 0.0

    bm_var = float(np.var(bm_arr, ddof=1)) if len(bm_arr) > 1 else 0.0
    if bm_var > 1e-8 and len(net_arr) > 1:
        cov_mat = np.cov(net_arr, bm_arr)
        beta = float(cov_mat[0, 1] / bm_var)
    else:
        beta = 1.0

    return {
        "total_return": total_return,
        "bm_total_return": bm_total_return,
        "excess_return": excess_return,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "information_ratio": info_ratio,
        "max_drawdown": max_dd,
        "beta": beta,
        "sessions": len(net_arr),
    }


def compute_institutional_scorecard(
    df_blend: pd.DataFrame,
    seed_blotters: Dict[int, pd.DataFrame],
    seeds: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Single source of truth for institutional metrics, 5-gate audit, and verdict."""
    active_seeds = list(seeds) if seeds is not None else sorted(seed_blotters.keys())
    seed_metrics: Dict[int, Dict[str, float]] = {
        s: compute_institutional_metrics(seed_blotters[s]) for s in active_seeds
    }
    blend_metrics = compute_institutional_metrics(df_blend)

    constituent_sharpes = [seed_metrics[s]["sharpe_ratio"] for s in active_seeds]
    seed_sharpe_std = (
        float(np.std(constituent_sharpes, ddof=1))
        if len(constituent_sharpes) > 1
        else 0.0
    )

    constituent_vols = [
        float(
            np.std(
                seed_blotters[s]["net_daily_simple_ret"].to_numpy(dtype=float),
                ddof=1,
            )
        )
        for s in active_seeds
        if len(seed_blotters[s]) > 1
    ]
    mean_constituent_vol = float(np.mean(constituent_vols)) if constituent_vols else 0.0
    blend_vol = (
        float(np.std(df_blend["net_daily_simple_ret"].to_numpy(dtype=float), ddof=1))
        if len(df_blend) > 1
        else 0.0
    )
    div_ratio = (
        float(mean_constituent_vol / blend_vol)
        if constituent_vols and blend_vol > 1e-8
        else 1.0
    )

    gate_consistency = (
        (seed_sharpe_std <= 0.150) if len(constituent_sharpes) > 1 else False
    )
    gate_ir = blend_metrics["information_ratio"] >= 0.500
    gate_mdd = blend_metrics["max_drawdown"] >= -0.250
    gate_beta = 0.900 <= blend_metrics["beta"] <= 1.250
    gate_div = div_ratio >= 1.050

    scorecard = {
        "gate_multi_seed_consistency": {
            "pass": bool(gate_consistency),
            "cand_sharpe_std": seed_sharpe_std,
            "threshold": 0.150,
        },
        "gate_information_ratio": {
            "pass": bool(gate_ir),
            "cand_ir": blend_metrics["information_ratio"],
            "threshold": 0.500,
        },
        "gate_drawdown_defense": {
            "pass": bool(gate_mdd),
            "cand_mdd": blend_metrics["max_drawdown"],
            "threshold": -0.250,
        },
        "gate_beta_discipline": {
            "pass": bool(gate_beta),
            "cand_beta": blend_metrics["beta"],
            "corridor": [0.900, 1.250],
        },
        "gate_ensemble_synergy": {
            "pass": bool(gate_div),
            "div_ratio": div_ratio,
            "threshold": 1.050,
        },
    }

    gates_passed = (
        int(gate_consistency)
        + int(gate_ir)
        + int(gate_mdd)
        + int(gate_beta)
        + int(gate_div)
    )
    if gates_passed == 5:
        verdict = "CONFIRMED"
    elif not gate_ir and not gate_consistency:
        verdict = "REFUTED"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "verdict": verdict,
        "gates_passed": gates_passed,
        "scorecard": scorecard,
        "blend_metrics": blend_metrics,
        "seed_metrics": seed_metrics,
        "diversification_ratio": div_ratio,
        "seed_sharpe_std": seed_sharpe_std,
    }


def merge_frozen_c0_per_seed(
    merged_per_seed: Dict[str, Any],
    compact: bool = False,
) -> Dict[str, Any]:
    """Synthesizes multi-seed Frozen-C0 blend counterfactual metrics from per-seed records."""
    if not merged_per_seed:
        return {}

    wf_list = [
        np.asarray(v["wf_net_rets"], dtype=float)
        for v in merged_per_seed.values()
        if v.get("wf_net_rets")
    ]
    c0_list = [
        np.asarray(v["c0_net_rets"], dtype=float)
        for v in merged_per_seed.values()
        if v.get("c0_net_rets")
    ]
    bm_list = [
        np.asarray(v["bm_net_rets"], dtype=float)
        for v in merged_per_seed.values()
        if v.get("bm_net_rets")
    ]

    per_seed_out = (
        {
            sk: {
                "ir_wf": sv["ir_wf"],
                "ir_c0": sv["ir_c0"],
                "delta_ir_adapt": sv["delta_ir_adapt"],
                "act_cos_drift": sv["act_cos_drift"],
                "jaccard_c0_vs_wf": sv["jaccard_c0_vs_wf"],
            }
            for sk, sv in merged_per_seed.items()
        }
        if compact
        else merged_per_seed
    )

    out: Dict[str, Any] = {
        "mean_seed_delta_ir_adapt": float(
            np.mean([v["delta_ir_adapt"] for v in merged_per_seed.values()])
        ),
        "mean_act_cos_drift": float(
            np.mean([v.get("act_cos_drift", 0.0) for v in merged_per_seed.values()])
        ),
        "mean_jaccard_c0_vs_wf": float(
            np.mean([v.get("jaccard_c0_vs_wf", 1.0) for v in merged_per_seed.values()])
        ),
        "per_seed": per_seed_out,
    }

    if wf_list and len(wf_list) == len(c0_list) and bm_list:
        bm_arr = bm_list[0]
        wf_df = pd.DataFrame(
            {
                "net_daily_simple_ret": np.mean(np.stack(wf_list, axis=0), axis=0),
                "bm_daily_simple_ret": bm_arr,
            }
        )
        wf_df["agent_equity"] = np.cumprod(1.0 + wf_df["net_daily_simple_ret"])
        wf_df["bm_equity"] = np.cumprod(1.0 + wf_df["bm_daily_simple_ret"])

        c0_df = pd.DataFrame(
            {
                "net_daily_simple_ret": np.mean(np.stack(c0_list, axis=0), axis=0),
                "bm_daily_simple_ret": bm_arr,
            }
        )
        c0_df["agent_equity"] = np.cumprod(1.0 + c0_df["net_daily_simple_ret"])
        c0_df["bm_equity"] = np.cumprod(1.0 + c0_df["bm_daily_simple_ret"])

        m_wf = compute_institutional_metrics(wf_df)
        m_c0 = compute_institutional_metrics(c0_df)
        out.update(
            {
                "sessions": int(len(bm_arr)),
                "blend_ir_wf": float(m_wf["information_ratio"]),
                "blend_ir_c0": float(m_c0["information_ratio"]),
                "blend_delta_ir_adapt": float(
                    m_wf["information_ratio"] - m_c0["information_ratio"]
                ),
            }
        )

    return out


DEV_OOS_MAX_CHUNK = 2
DEV_OOS_END_DATE = "2025-03-24"


def _cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 <= 1e-12 or n2 <= 1e-12:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def _flatten_actor_mean(state_dict: Dict[str, Any]) -> np.ndarray:
    parts = [
        v.detach().cpu().numpy().ravel()
        for k, v in state_dict.items()
        if str(k).startswith("actor_mean.") and torch.is_tensor(v)
    ]
    return np.concatenate(parts) if parts else np.array([], dtype=np.float32)


def _filter_dev_oos_blotter(
    df_blotter: pd.DataFrame, dev_oos_end: str = DEV_OOS_END_DATE
) -> pd.DataFrame:
    if df_blotter.empty or "date" not in df_blotter.columns:
        return df_blotter.iloc[0:0].copy()
    dates = pd.to_datetime(df_blotter["date"])
    mask = dates <= pd.Timestamp(dev_oos_end)
    return df_blotter.loc[mask].reset_index(drop=True)


def evaluate_frozen_c0_counterfactual(
    seeds: List[int],
    checkpoint_paths: Dict[str, Path],
    seed_chunk_blotters: Dict[int, List[List[Dict[str, Any]]]],
    chunk_specs: List[Dict[str, Any]],
    trading_calendar: pd.DatetimeIndex,
    feature_cube: pd.DataFrame,
    simple_ret_matrix: pd.DataFrame,
    macro_df: pd.DataFrame,
    config: TradingConfig,
    beta_matrix: Optional[pd.DataFrame],
    obs_dim: int,
    action_dim: int,
    device: torch.device,
    dev_oos_end: str = DEV_OOS_END_DATE,
) -> Dict[str, Any]:
    """Evaluates Chunk 0 frozen policy across Dev-OOS Chunks 1..2 against WF Chunks 1..2."""
    dev_end_ts = pd.Timestamp(dev_oos_end)
    adapt_chunks = [
        c for c in chunk_specs if 1 <= int(c["chunk_id"]) <= DEV_OOS_MAX_CHUNK
    ]
    if not adapt_chunks:
        return {}

    per_seed: Dict[str, Any] = {}
    wf_rets_map: Dict[int, np.ndarray] = {}
    c0_rets_map: Dict[int, np.ndarray] = {}
    bm_rets_ref: Optional[np.ndarray] = None

    for s in seeds:
        c0_path = checkpoint_paths.get(f"chunk0_s{s}")
        if c0_path is None or not Path(c0_path).exists():
            continue

        pl0 = torch.load(c0_path, map_location=device, weights_only=False)
        agent0 = AbsoluteZeroAgent(obs_dim=obs_dim, action_dim=action_dim).to(device)
        agent0.load_state_dict(pl0["model_state_dict"])
        agent0.eval()
        c0_scaler = pl0.get("scaler_state")

        c0_blotters: List[List[Dict[str, Any]]] = []
        wf_blotters: List[List[Dict[str, Any]]] = []

        for chunk in adapt_chunks:
            cid = int(chunk["chunk_id"])
            d_start = pd.Timestamp(chunk["deploy_start"])
            d_end = (
                pd.Timestamp(chunk["deploy_end"])
                if chunk["deploy_end"] is not None
                else trading_calendar.max()
            )
            d_end = min(d_end, dev_end_ts)
            cal_deploy = trading_calendar[
                (trading_calendar >= d_start) & (trading_calendar <= d_end)
            ]
            if len(cal_deploy) == 0:
                continue

            eval_env = make_eval_env(
                feature_cube=feature_cube,
                simple_ret_matrix=simple_ret_matrix,
                calendar=cal_deploy,
                macro_df=macro_df,
                config=config,
                scaler_state=c0_scaler,
                seed=s,
                beta_matrix=beta_matrix,
            )
            res_c0 = AgentEvaluator.evaluate(
                agent0, eval_env, device=device, detailed_log=True
            )
            c0_blotters.append(res_c0["blotter"])
            if cid < len(seed_chunk_blotters.get(s, [])):
                wf_blotters.append(seed_chunk_blotters[s][cid])

        if not c0_blotters or len(wf_blotters) != len(c0_blotters):
            continue

        df_c0 = _filter_dev_oos_blotter(
            stitch_continuous_blotters(c0_blotters), dev_oos_end=dev_oos_end
        )
        df_wf = _filter_dev_oos_blotter(
            stitch_continuous_blotters(wf_blotters), dev_oos_end=dev_oos_end
        )
        if df_c0.empty or len(df_c0) != len(df_wf):
            continue

        m_c0 = compute_institutional_metrics(df_c0)
        m_wf = compute_institutional_metrics(df_wf)
        act_drifts = []
        if "raw_actions" in df_wf.columns and "raw_actions" in df_c0.columns:
            a_wf = np.stack(df_wf["raw_actions"].to_list(), axis=0)
            a_c0 = np.stack(df_c0["raw_actions"].to_list(), axis=0)
            act_drifts = [
                1.0 - _cosine_similarity(a_wf[i], a_c0[i]) for i in range(len(a_wf))
            ]

        jacc_vals = []
        if "tickers" in df_wf.columns and "tickers" in df_c0.columns:
            for ta, tb in zip(df_wf["tickers"].tolist(), df_c0["tickers"].tolist()):
                sa = set(ta) if ta is not None else set()
                sb = set(tb) if tb is not None else set()
                union = sa | sb
                jacc_vals.append(len(sa & sb) / len(union) if union else 1.0)

        c0_net = df_c0["net_daily_simple_ret"].to_numpy(dtype=float)
        wf_net = df_wf["net_daily_simple_ret"].to_numpy(dtype=float)
        if bm_rets_ref is None:
            bm_rets_ref = df_c0["bm_daily_simple_ret"].to_numpy(dtype=float)

        c0_rets_map[s] = c0_net
        wf_rets_map[s] = wf_net
        per_seed[str(s)] = {
            "ir_wf": float(m_wf["information_ratio"]),
            "ir_c0": float(m_c0["information_ratio"]),
            "delta_ir_adapt": float(
                m_wf["information_ratio"] - m_c0["information_ratio"]
            ),
            "act_cos_drift": float(np.mean(act_drifts)) if act_drifts else 0.0,
            "jaccard_c0_vs_wf": float(np.mean(jacc_vals)) if jacc_vals else 1.0,
            "c0_net_rets": [float(x) for x in c0_net],
            "wf_net_rets": [float(x) for x in wf_net],
            "bm_net_rets": (
                [float(x) for x in bm_rets_ref] if bm_rets_ref is not None else []
            ),
        }

    if not per_seed or bm_rets_ref is None:
        return {}

    wf_stack = np.stack(list(wf_rets_map.values()), axis=0)
    c0_stack = np.stack(list(c0_rets_map.values()), axis=0)
    blend_wf_df = pd.DataFrame(
        {
            "net_daily_simple_ret": np.mean(wf_stack, axis=0),
            "bm_daily_simple_ret": bm_rets_ref,
        }
    )
    blend_wf_df["agent_equity"] = np.cumprod(1.0 + blend_wf_df["net_daily_simple_ret"])
    blend_wf_df["bm_equity"] = np.cumprod(1.0 + blend_wf_df["bm_daily_simple_ret"])

    blend_c0_df = pd.DataFrame(
        {
            "net_daily_simple_ret": np.mean(c0_stack, axis=0),
            "bm_daily_simple_ret": bm_rets_ref,
        }
    )
    blend_c0_df["agent_equity"] = np.cumprod(1.0 + blend_c0_df["net_daily_simple_ret"])
    blend_c0_df["bm_equity"] = np.cumprod(1.0 + blend_c0_df["bm_daily_simple_ret"])

    bm_wf = compute_institutional_metrics(blend_wf_df)
    bm_c0 = compute_institutional_metrics(blend_c0_df)

    return {
        "sessions": int(len(bm_rets_ref)),
        "blend_ir_wf": float(bm_wf["information_ratio"]),
        "blend_ir_c0": float(bm_c0["information_ratio"]),
        "blend_delta_ir_adapt": float(
            bm_wf["information_ratio"] - bm_c0["information_ratio"]
        ),
        "mean_seed_delta_ir_adapt": float(
            np.mean([v["delta_ir_adapt"] for v in per_seed.values()])
        ),
        "mean_act_cos_drift": float(
            np.mean([v["act_cos_drift"] for v in per_seed.values()])
        ),
        "mean_jaccard_c0_vs_wf": float(
            np.mean([v["jaccard_c0_vs_wf"] for v in per_seed.values()])
        ),
        "per_seed": per_seed,
    }


def compute_learning_health_summary(
    seed_blotters: Dict[int, pd.DataFrame],
    checkpoint_paths: Dict[str, Path],
    seeds: List[int],
    chunk_deploy_metrics: Optional[Dict[str, Dict[str, float]]] = None,
    frozen_c0_data: Optional[Dict[str, Any]] = None,
    dev_oos_end: str = DEV_OOS_END_DATE,
) -> Dict[str, Any]:
    """Computes the 5-Metric Quant-GRPO Learning & Adaptability Scorecard strictly on Dev-OOS."""
    dev_blotters = {
        s: _filter_dev_oos_blotter(df, dev_oos_end=dev_oos_end)
        for s, df in seed_blotters.items()
    }

    # 1. State-Conditioned Action Sensitivity: std_t(A_t)
    seed_action_stds: List[Dict[str, float]] = []
    for s in seeds:
        df_s = dev_blotters.get(s)
        if df_s is None or df_s.empty or "raw_actions" not in df_s.columns:
            continue
        a_mat = np.stack(df_s["raw_actions"].to_list(), axis=0)
        std_dims = np.std(a_mat, axis=0)
        seed_action_stds.append(
            {
                "mean": float(np.mean(std_dims)),
                "min": float(np.min(std_dims)),
                "max": float(np.max(std_dims)),
            }
        )

    action_sensitivity = (
        {
            "std_t_mean": float(np.mean([x["mean"] for x in seed_action_stds])),
            "std_t_min": float(np.min([x["min"] for x in seed_action_stds])),
            "std_t_max": float(np.max([x["max"] for x in seed_action_stds])),
        }
        if seed_action_stds
        else {}
    )

    # 2. Behavioral Diversity: Pairwise ActiveRetCorr & Jaccard on Dev-OOS
    pair_corrs: List[float] = []
    pair_jaccs: List[float] = []
    sorted_seeds = sorted(seeds)
    for i in range(len(sorted_seeds)):
        for j in range(i + 1, len(sorted_seeds)):
            s1, s2 = sorted_seeds[i], sorted_seeds[j]
            d1, d2 = dev_blotters.get(s1), dev_blotters.get(s2)
            if d1 is None or d2 is None or d1.empty or len(d1) != len(d2):
                continue
            ar1 = d1["net_daily_simple_ret"].to_numpy(dtype=float) - d1[
                "bm_daily_simple_ret"
            ].to_numpy(dtype=float)
            ar2 = d2["net_daily_simple_ret"].to_numpy(dtype=float) - d2[
                "bm_daily_simple_ret"
            ].to_numpy(dtype=float)
            if np.std(ar1) > 1e-12 and np.std(ar2) > 1e-12:
                pair_corrs.append(float(np.corrcoef(ar1, ar2)[0, 1]))
            if "tickers" in d1.columns and "tickers" in d2.columns:
                j_vals = []
                for ta, tb in zip(d1["tickers"].tolist(), d2["tickers"].tolist()):
                    sa = set(ta) if ta is not None else set()
                    sb = set(tb) if tb is not None else set()
                    union = sa | sb
                    j_vals.append(len(sa & sb) / len(union) if union else 1.0)
                if j_vals:
                    pair_jaccs.append(float(np.mean(j_vals)))

    behavioral_diversity = {
        "num_pairs": len(pair_corrs),
        "pairwise_active_ret_corr": float(np.mean(pair_corrs)) if pair_corrs else None,
        "pairwise_jaccard": float(np.mean(pair_jaccs)) if pair_jaccs else None,
    }

    # 3. Exploration Health, Param Drift, and Val-to-Deploy Calibration across Dev-OOS chunks (0..2)
    unpinned_counts = 0
    total_logstd_dims = 0
    logstd_mins: List[float] = []
    logstd_maxs: List[float] = []
    tourn_stds: List[float] = []
    param_drifts: List[float] = []
    abs_beta_gaps: List[float] = []
    val_irs: List[float] = []
    deploy_irs: List[float] = []

    dev_chunk_ids = sorted(
        {
            int(k.split("_")[0].replace("chunk", ""))
            for k in checkpoint_paths
            if k.startswith("chunk")
            and int(k.split("_")[0].replace("chunk", "")) <= DEV_OOS_MAX_CHUNK
        }
    )

    c0_vecs: Dict[int, np.ndarray] = {}
    last_dev_cid = max(dev_chunk_ids) if dev_chunk_ids else 0
    last_vecs: Dict[int, np.ndarray] = {}

    for cid in dev_chunk_ids:
        for s in seeds:
            key = f"chunk{cid}_s{s}"
            p = checkpoint_paths.get(key)
            if p is None or not Path(p).exists():
                continue
            payload = torch.load(p, map_location="cpu", weights_only=False)
            sd = payload.get("model_state_dict", {})
            if "actor_logstd" in sd:
                ls = sd["actor_logstd"].detach().cpu().numpy().ravel()
                unpinned_counts += int(np.sum((ls > -1.999) & (ls < -0.201)))
                total_logstd_dims += int(ls.size)
                logstd_mins.append(float(np.min(ls)))
                logstd_maxs.append(float(np.max(ls)))

            hist = payload.get("history", {})
            t_list = hist.get("tournament_return_std", [])
            if t_list:
                ep_num = int(payload.get("epoch", len(t_list)))
                idx = max(0, min(ep_num - 1, len(t_list) - 1))
                tourn_stds.append(float(t_list[idx]))

            vec = _flatten_actor_mean(sd)
            if vec.size > 0:
                if cid == 0:
                    c0_vecs[s] = vec
                if cid == last_dev_cid:
                    last_vecs[s] = vec

            if chunk_deploy_metrics and key in chunk_deploy_metrics:
                val_b = payload.get("val_beta")
                val_ir = payload.get("val_ir")
                dep_b = chunk_deploy_metrics[key].get("beta")
                dep_ir = chunk_deploy_metrics[key].get("information_ratio")
                if val_b is not None and dep_b is not None and np.isfinite(val_b):
                    abs_beta_gaps.append(abs(float(dep_b) - float(val_b)))
                if (
                    val_ir is not None
                    and dep_ir is not None
                    and np.isfinite(val_ir)
                    and np.isfinite(dep_ir)
                ):
                    val_irs.append(float(val_ir))
                    deploy_irs.append(float(dep_ir))

    for s in seeds:
        if s in c0_vecs and s in last_vecs and last_dev_cid > 0:
            param_drifts.append(1.0 - _cosine_similarity(c0_vecs[s], last_vecs[s]))

    exploration_health = {
        "unpinned_logstd_pct": (
            float(100.0 * unpinned_counts / total_logstd_dims)
            if total_logstd_dims > 0
            else None
        ),
        "logstd_min": float(min(logstd_mins)) if logstd_mins else None,
        "logstd_max": float(max(logstd_maxs)) if logstd_maxs else None,
        "tournament_return_std_mean": (
            float(np.mean(tourn_stds)) if tourn_stds else None
        ),
    }

    mean_val_ir = float(np.mean(val_irs)) if val_irs else None
    mean_dep_ir = float(np.mean(deploy_irs)) if deploy_irs else None
    ir_ratio = (
        float(mean_dep_ir / mean_val_ir)
        if mean_val_ir is not None
        and mean_dep_ir is not None
        and abs(mean_val_ir) > 1e-8
        else None
    )

    val_to_deploy_calibration = {
        "mean_abs_beta_gap": float(np.mean(abs_beta_gaps)) if abs_beta_gaps else None,
        "mean_val_ir": mean_val_ir,
        "mean_deploy_ir": mean_dep_ir,
        "ir_deploy_over_val": ir_ratio,
    }

    return {
        "dev_oos_cutoff": dev_oos_end,
        "param_cos_drift_c0_to_latest_dev": (
            float(np.mean(param_drifts)) if param_drifts else None
        ),
        "action_sensitivity": action_sensitivity,
        "exploration_health": exploration_health,
        "val_to_deploy_calibration": val_to_deploy_calibration,
        "behavioral_diversity": behavioral_diversity,
        "frozen_c0_counterfactual": frozen_c0_data or {},
    }


def save_run_manifest(
    generation: int,
    seeds: List[int],
    config: TradingConfig,
    chunk_specs: List[Dict[str, Any]],
    scorecard: Dict[str, Any],
    blend_metrics: Dict[str, Any],
    seed_metrics: Dict[int, Dict[str, float]],
    div_ratio: float,
    verdict: str,
    feature_cube: pd.DataFrame,
    macro_df: pd.DataFrame,
    trading_calendar: pd.DatetimeIndex,
    cache_file: Path,
    out_blend_blotter: Path,
    canonical_blend_blotter: Path,
    seed_blotter_paths: Dict[int, Path],
    checkpoint_paths: Dict[str, Path],
    checkpoint_dir: Path,
    canonical_dir: Path,
    sub_batch: Optional[str] = None,
    max_chunk: Optional[int] = None,
    is_full_horizon: bool = True,
    learning_health: Optional[Dict[str, Any]] = None,
) -> Path:
    """Serializes comprehensive run metadata manifest with Quant-GRPO schema."""
    effective_max_chunk = (
        int(max_chunk)
        if max_chunk is not None
        else max(int(c["chunk_id"]) for c in chunk_specs)
    )
    manifest_data = {
        "generation": generation,
        "sub_batch": sub_batch,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": verdict,
        "seeds": seeds,
        "dev_oos_firewall": {
            "max_chunk": effective_max_chunk,
            "is_full_horizon": bool(is_full_horizon),
            "lockbox_sealed": not bool(is_full_horizon),
        },
        "environment": {
            "python_version": sys.version,
            "platform": sys.platform,
            "cpu_type": get_cpu_type(),
            "cpu_model": get_cpu_model(),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": "cuda:0" if torch.cuda.is_available() else "cpu",
            "device_name": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            ),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "torch_num_threads": torch.get_num_threads(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "N/A"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS", "N/A"),
        },
        "data_lineage": {
            "val_mode": "purged_oos_multiregime",
            "val_fitness_mode": str(
                getattr(config, "val_fitness_mode", "beta_neutral")
            ),
            "cache_file": cache_file.name,
            "cache_file_size_bytes": (
                cache_file.stat().st_size if cache_file.exists() else None
            ),
            "cache_file_mtime_utc": (
                datetime.fromtimestamp(
                    cache_file.stat().st_mtime, tz=timezone.utc
                ).isoformat()
                if cache_file.exists()
                else None
            ),
            "cache_config": {
                "lookback": CacheConfig.LOOKBACK,
                "start_date": CacheConfig.START_DATE,
                "end_date": CacheConfig.END_DATE,
            },
            "obs_dim": int(3 * feature_cube.shape[1] + len(macro_df.columns)),
            "action_dim": int(feature_cube.shape[1] + 4),
            "universe_size": int(feature_cube.shape[1]),
            "calendar_start": (
                str(trading_calendar.min().date())
                if len(trading_calendar) > 0
                else None
            ),
            "calendar_end": (
                str(trading_calendar.max().date())
                if len(trading_calendar) > 0
                else None
            ),
            "total_trading_sessions": int(len(trading_calendar)),
        },
        "chunk_specs": chunk_specs,
        "trading_config": config.to_dict(),
        "institutional_scorecard": scorecard,
        "blend_metrics": blend_metrics,
        "constituent_metrics": {str(k): v for k, v in seed_metrics.items()},
        "diversification_ratio": div_ratio,
        "learning_health": learning_health or {},
        "artifacts": {
            "blend_blotter": str(out_blend_blotter),
            "canonical_blend_blotter": str(canonical_blend_blotter),
            "constituent_blotters": {
                str(k): str(v) for k, v in seed_blotter_paths.items()
            },
            "checkpoints": {k: str(v) for k, v in checkpoint_paths.items()},
        },
    }

    manifest_path = checkpoint_dir / "run_metadata.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2, default=str)

    if canonical_dir.exists() and sub_batch is None and is_full_horizon:
        canonical_manifest = canonical_dir / f"run_metadata_gen{generation}.json"
        shutil.copyfile(manifest_path, canonical_manifest)

    return manifest_path


def run_walk_forward_pipeline(
    generation: int = 40,
    seeds: Optional[List[int]] = None,
    sub_batch: Optional[str] = None,
    force_retrain: bool = False,
    config: Optional[TradingConfig] = None,
    chunk_specs: Optional[List[Dict[str, Any]]] = None,
    max_chunk: Optional[int] = DEV_OOS_MAX_CHUNK,
) -> Dict[str, Any]:
    """
    Executes expanding walk-forward training across assigned seeds with sub-batch isolation
    and Dev-OOS chunk firewall (default max_chunk=2 keeps Chunks 3-4 sealed).
    """
    if sub_batch is not None:
        sub_batch = sub_batch.strip().lower()
        if sub_batch not in ("a", "b"):
            raise ValueError(f"Invalid sub_batch '{sub_batch}'. Expected 'a' or 'b'.")

    if seeds is None:
        if sub_batch == "a":
            seeds = [42, 101, 777]
        elif sub_batch == "b":
            seeds = [26, 115, 655]
        else:
            seeds = [42, 101, 777, 26, 115, 655]

    config = config or TradingConfig()
    all_chunk_specs = chunk_specs or copy.deepcopy(CHUNK_SPECS)
    full_max_chunk_id = max(int(c["chunk_id"]) for c in all_chunk_specs)
    if max_chunk is not None:
        chunk_specs = [
            c for c in all_chunk_specs if int(c["chunk_id"]) <= int(max_chunk)
        ]
    else:
        chunk_specs = all_chunk_specs
    if not chunk_specs:
        raise ValueError(f"No chunks selected for max_chunk={max_chunk}.")
    effective_max_chunk = max(int(c["chunk_id"]) for c in chunk_specs)
    is_full_horizon = effective_max_chunk >= full_max_chunk_id

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seeds[0])
    cpu_vendor = get_cpu_type()
    cpu_name = get_cpu_model()
    sub_tag = f" [Sub-batch {sub_batch.upper()}]" if sub_batch else ""
    fw_tag = (
        f"DEV-OOS FIREWALL (Chunks 0..{effective_max_chunk}, Lockbox Sealed)"
        if not is_full_horizon
        else f"FULL HORIZON (Chunks 0..{effective_max_chunk})"
    )
    print(
        f"🚀 Initializing Gen {generation}{sub_tag} Walk-Forward Quant-GRPO Engine "
        f"(Seeds: {seeds}) on {device} | {fw_tag}"
    )
    print(f"🖥️ Execution Hardware: CPU Vendor: {cpu_vendor} | Model: {cpu_name}")

    data = load_processed_data()
    df_ohlcv = data.df_ohlcv
    macro_df = data.macro_df
    df_close = df_ohlcv["Adj Close"].unstack(level=0).sort_index()
    master_cal = get_master_trading_calendar(df_ohlcv, config.calendar_ticker)

    cache_file = LOCAL_DATA_DIR / CacheConfig.get_filename()
    feature_cube = pd.read_parquet(cache_file)
    valid_dates = set(feature_cube.index.get_level_values("Date").unique())
    trading_calendar = master_cal[master_cal.isin(valid_dates)]

    simple_ret_matrix = df_close.pct_change(1, fill_method=None).shift(-1)
    simple_ret_matrix["CASH"] = 0.0

    # Precompute rolling historical beta matrix
    beta_matrix = QuantUtils.build_rolling_beta_matrix(
        df_close=df_close,
        benchmark=config.benchmark,
        window=config.beta_window,
        min_beta=config.beta_clip_min,
        max_beta=config.beta_clip_max,
    )

    if sub_batch is not None:
        checkpoint_dir = (
            OUTPUT_DIR
            / "model_checkpoints"
            / f"walk_forward_gen{generation}_sub_{sub_batch}"
        )
    else:
        checkpoint_dir = (
            OUTPUT_DIR / "model_checkpoints" / f"walk_forward_gen{generation}"
        )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    prior_checkpoints: Dict[int, Optional[Path]] = {s: None for s in seeds}
    seed_chunk_blotters: Dict[int, List[List[Dict[str, Any]]]] = {s: [] for s in seeds}
    saved_checkpoints: Dict[str, Path] = {}
    chunk_deploy_metrics: Dict[str, Dict[str, float]] = {}

    obs_dim = 3 * feature_cube.shape[1] + len(macro_df.columns)
    action_dim = feature_cube.shape[1] + 4

    for chunk in chunk_specs:
        cid = chunk["chunk_id"]
        cname = chunk["name"]
        t_start = pd.Timestamp(chunk["train_start"])
        t_end = pd.Timestamp(chunk["train_end"])
        d_start = pd.Timestamp(chunk["deploy_start"])

        if chunk["deploy_end"] is not None:
            d_end = pd.Timestamp(chunk["deploy_end"])
            deploy_tag = d_end.strftime("%Y-%m-%d")
        else:
            d_end = trading_calendar.max()
            deploy_tag = f"{d_end.strftime('%Y-%m-%d')} (DYNAMIC LATEST)"

        cal_train_full = trading_calendar[
            (trading_calendar >= t_start) & (trading_calendar <= t_end)
        ]
        hp = config.holding_period
        if len(cal_train_full) <= hp:
            raise ValueError(
                f"Chunk {cid} training calendar too short ({len(cal_train_full)}d) for holding_period={hp}."
            )
        cal_train = cal_train_full[:-hp]
        cal_deploy = trading_calendar[
            (trading_calendar >= d_start) & (trading_calendar <= d_end)
        ]

        if len(cal_deploy) == 0:
            print(
                f"⚠️ [Chunk {cid}] Deployment window is empty in current data. Skipping."
            )
            continue

        hist_cutoff_idx: Optional[int] = None
        if chunk["hist_cutoff_date"] is not None:
            cutoff_ts = pd.Timestamp(chunk["hist_cutoff_date"])
            hist_matches = np.where(cal_train <= cutoff_ts)[0]
            if len(hist_matches) > 0:
                hist_cutoff_idx = int(hist_matches[-1])

        num_steps_cfg = int(getattr(config, "num_steps", 128))
        train_segments, val_calendars, val_ranges = build_purged_oos_val_split(
            cal_train=cal_train,
            chunk_specs=all_chunk_specs,
            current_chunk_id=int(cid),
            holding_period=config.holding_period,
            episode_steps=num_steps_cfg,
        )
        assert_chunk_split_invariants(
            cal_train=cal_train,
            train_segments=train_segments,
            val_calendars=val_calendars,
            val_ranges=val_ranges,
            holding_period=config.holding_period,
            cal_deploy=cal_deploy,
            master_calendar=trading_calendar,
        )
        c0_keep = int(getattr(config, "val_recency_c0_blocks", 4))
        if int(cid) >= 1 and len(val_calendars) > 4 and 0 <= c0_keep < 4:
            eval_val_calendars = val_calendars[4 - c0_keep : 4] + val_calendars[4:]
        else:
            eval_val_calendars = val_calendars
        oos_val_days = sum(max(0, len(cb) - 2) for cb in eval_val_calendars)

        print(f"\n{'='*75}")
        print(
            f"🔄 EXECUTING CHUNK {cid}: {cname} | TrainCal: {len(cal_train)}d ({len(train_segments)} segs) | "
            f"Purged OOS Val: {len(eval_val_calendars)}/{len(val_calendars)} blocks (~{oos_val_days}d) | "
            f"Deploy: {chunk['deploy_start']} -> {deploy_tag} ({len(cal_deploy)}d) | "
            f"Stratified: {chunk.get('stratified_sampling', False)}"
        )
        print(f"{'='*75}")

        for seed in seeds:
            print(f"   ⚙️ Seed {seed}: Processing Chunk {cid}...")
            ckpt_path, scaler_state = train_single_seed_chunk(
                seed=seed,
                chunk_spec=chunk,
                config=config,
                feature_cube=feature_cube,
                simple_ret_matrix=simple_ret_matrix,
                macro_df=macro_df,
                cal_train=cal_train,
                cal_val=eval_val_calendars,
                hist_cutoff_idx=hist_cutoff_idx,
                prior_checkpoint_path=prior_checkpoints[seed],
                device=device,
                checkpoint_dir=checkpoint_dir,
                generation=generation,
                force_retrain=force_retrain,
                beta_matrix=beta_matrix,
                valid_segments=train_segments,
            )
            prior_checkpoints[seed] = ckpt_path
            saved_checkpoints[f"chunk{cid}_s{seed}"] = ckpt_path

            agent_s = AbsoluteZeroAgent(obs_dim=obs_dim, action_dim=action_dim).to(
                device
            )
            payload = torch.load(ckpt_path, map_location=device, weights_only=False)
            agent_s.load_state_dict(payload["model_state_dict"])
            agent_s.eval()

            gym_deploy_seed = make_eval_env(
                feature_cube=feature_cube,
                simple_ret_matrix=simple_ret_matrix,
                calendar=cal_deploy,
                macro_df=macro_df,
                config=config,
                scaler_state=scaler_state,
                seed=seed,
                beta_matrix=beta_matrix,
            )
            eval_seed_res = AgentEvaluator.evaluate(
                agent_s, gym_deploy_seed, device=device, detailed_log=True
            )
            seed_chunk_blotters[seed].append(eval_seed_res["blotter"])
            chunk_deploy_metrics[f"chunk{cid}_s{seed}"] = {
                "beta": float(eval_seed_res["beta"]),
                "information_ratio": float(eval_seed_res["information_ratio"]),
            }

            print(
                f"      [Chunk {cid}|s{seed} Deploy] Sharpe: {eval_seed_res['sharpe_ratio']:.3f} | "
                f"Excess: {eval_seed_res['excess_return']*100:+.2f}% | IR: {eval_seed_res['information_ratio']:.3f}"
            )

    print("\n" + "=" * 75)
    print(f"🧵 STITCHING CONTINUOUS BLOTTERS{sub_tag} (GEN {generation})")
    print("=" * 75)

    seed_continuous_blotters: Dict[int, pd.DataFrame] = {}
    seed_metrics: Dict[int, Dict[str, float]] = {}
    seed_blotter_paths: Dict[int, Path] = {}

    for s in seeds:
        df_s = stitch_continuous_blotters(seed_chunk_blotters[s])
        seed_continuous_blotters[s] = df_s
        seed_metrics[s] = compute_institutional_metrics(df_s)

        out_seed_blotter = (
            OUTPUT_DIR / f"blotter_continuous_s{s}_gen{generation}.parquet"
        )
        df_s.to_parquet(out_seed_blotter, index=False)
        seed_blotter_paths[s] = out_seed_blotter
        print(f"💾 Saved constituent continuous blotter: {out_seed_blotter.name}")

    df_blend_continuous = synthesize_ex_post_blend(seed_continuous_blotters)
    blend_metrics = compute_institutional_metrics(df_blend_continuous)

    canonical_dir = OUTPUT_DIR / "canonical_anchors"
    canonical_dir.mkdir(parents=True, exist_ok=True)

    if sub_batch is not None:
        out_blend_blotter = (
            checkpoint_dir
            / f"blotter_continuous_sub_{sub_batch}_blend_gen{generation}.parquet"
        )
        df_blend_continuous.to_parquet(out_blend_blotter, index=False)
        canonical_blend_blotter = out_blend_blotter
        print(
            f"💾 Saved sub-batch {sub_batch.upper()} local blend blotter: {out_blend_blotter.name}"
        )
    else:
        out_blend_blotter = (
            OUTPUT_DIR / f"blotter_continuous_ex_post_blend_gen{generation}.parquet"
        )
        df_blend_continuous.to_parquet(out_blend_blotter, index=False)
        print(f"💾 Saved ex-post blended continuous blotter: {out_blend_blotter.name}")

        if is_full_horizon:
            canonical_blend_blotter = (
                canonical_dir
                / f"blotter_continuous_ex_post_blend_gen{generation}.parquet"
            )
            df_blend_continuous.to_parquet(canonical_blend_blotter, index=False)
            print(f"💾 Synchronized canonical anchor: {canonical_blend_blotter.name}")
        else:
            canonical_blend_blotter = out_blend_blotter
            print(
                f"🔒 Dev-OOS Firewall active (max_chunk={effective_max_chunk}): "
                "Skipping canonical_anchors overwrite."
            )

    frozen_c0_data = evaluate_frozen_c0_counterfactual(
        seeds=seeds,
        checkpoint_paths=saved_checkpoints,
        seed_chunk_blotters=seed_chunk_blotters,
        chunk_specs=chunk_specs,
        trading_calendar=trading_calendar,
        feature_cube=feature_cube,
        simple_ret_matrix=simple_ret_matrix,
        macro_df=macro_df,
        config=config,
        beta_matrix=beta_matrix,
        obs_dim=obs_dim,
        action_dim=action_dim,
        device=device,
    )
    learning_health = compute_learning_health_summary(
        seed_blotters=seed_continuous_blotters,
        checkpoint_paths=saved_checkpoints,
        seeds=seeds,
        chunk_deploy_metrics=chunk_deploy_metrics,
        frozen_c0_data=frozen_c0_data,
    )

    eval_bundle = compute_institutional_scorecard(
        df_blend=df_blend_continuous,
        seed_blotters=seed_continuous_blotters,
        seeds=seeds,
    )
    seed_sharpe_std = eval_bundle["seed_sharpe_std"]
    div_ratio = eval_bundle["diversification_ratio"]
    scorecard = eval_bundle["scorecard"]
    verdict = eval_bundle["verdict"]
    gate_consistency = scorecard["gate_multi_seed_consistency"]["pass"]
    gate_ir = scorecard["gate_information_ratio"]["pass"]
    gate_mdd = scorecard["gate_drawdown_defense"]["pass"]
    gate_beta = scorecard["gate_beta_discipline"]["pass"]
    gate_div = scorecard["gate_ensemble_synergy"]["pass"]

    manifest_path = save_run_manifest(
        generation=generation,
        seeds=seeds,
        config=config,
        chunk_specs=chunk_specs,
        scorecard=scorecard,
        blend_metrics=blend_metrics,
        seed_metrics=seed_metrics,
        div_ratio=div_ratio,
        verdict=verdict,
        feature_cube=feature_cube,
        macro_df=macro_df,
        trading_calendar=trading_calendar,
        cache_file=cache_file,
        out_blend_blotter=out_blend_blotter,
        canonical_blend_blotter=canonical_blend_blotter,
        seed_blotter_paths=seed_blotter_paths,
        checkpoint_paths=saved_checkpoints,
        checkpoint_dir=checkpoint_dir,
        canonical_dir=canonical_dir,
        sub_batch=sub_batch,
        max_chunk=effective_max_chunk,
        is_full_horizon=is_full_horizon,
        learning_health=learning_health,
    )
    print(f"💾 Saved run manifest: {manifest_path.name}")

    print("\n" + "#" * 75)
    print(f"📊 GENERATION {generation}{sub_tag} QUANT-GRPO VERDICT: {verdict}")
    print("#" * 75)
    print(
        f"  • Multi-Seed Consistency (std) : {seed_sharpe_std:.3f} [Target: <= 0.150] -> {'✅ PASS' if gate_consistency else '❌ FAIL'}"
    )
    print(
        f"  • Blended Information Ratio    : {blend_metrics['information_ratio']:.3f} [Target: >= 0.500] -> {'✅ PASS' if gate_ir else '❌ FAIL'}"
    )
    print(
        f"  • Max Drawdown Defense         : {blend_metrics['max_drawdown']*100:+.2f}% [Target: >= -25.0%] -> {'✅ PASS' if gate_mdd else '❌ FAIL'}"
    )
    print(
        f"  • Market Beta Discipline       : {blend_metrics['beta']:.3f} [Target: 0.90 - 1.25] -> {'✅ PASS' if gate_beta else '❌ FAIL'}"
    )
    print(
        f"  • Diversification Synergy      : {div_ratio:.4f} [Target: >= 1.050] -> {'✅ PASS' if gate_div else '❌ FAIL'}"
    )
    print(f"  • Total Deployment Sessions    : {blend_metrics['sessions']} days")
    print("#" * 75)

    if sub_batch is not None:
        print(
            f"\n💡 Sub-batch {sub_batch.upper()} finished. Once both Sub-batch A and B finish, execute:"
        )
        print(f"   python -m rl_discovery.consolidation --generations {generation}")

    return {
        "verdict": verdict,
        "generation": generation,
        "sub_batch": sub_batch,
        "max_chunk": effective_max_chunk,
        "is_full_horizon": is_full_horizon,
        "scorecard": scorecard,
        "blend_metrics": blend_metrics,
        "seed_metrics": seed_metrics,
        "diversification_ratio": div_ratio,
        "learning_health": learning_health,
        "blend_blotter_path": str(out_blend_blotter),
        "manifest_path": str(manifest_path),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Walk-Forward Multi-Seed Ex-Post Blend Engine Orchestrator"
    )
    parser.add_argument(
        "--generation",
        type=int,
        default=40,
        help="Generation number identifier (default: 40)",
    )
    parser.add_argument(
        "--sub-batch",
        type=str,
        default=None,
        choices=["a", "b", "A", "B"],
        help="Sub-batch partition identifier for parallel Colab execution ('a' or 'b')",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Constituent random seeds (defaults: [42, 101, 777] for sub-a, [26, 115, 655] for sub-b, or all 6 if omitted)",
    )
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Force retrain models even if cached checkpoints exist",
    )
    parser.add_argument(
        "--max-chunk",
        type=int,
        default=DEV_OOS_MAX_CHUNK,
        help="Maximum walk-forward chunk ID to execute (default: 2 keeps Lockbox Chunks 3-4 sealed)",
    )
    parser.add_argument(
        "--min-active-tilt",
        type=float,
        default=None,
        help="Optional override for config.min_active_tilt (e.g. 0.20)",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default=None,
        help="Optional override for config.benchmark (e.g. SPY, QQQ)",
    )
    parser.add_argument(
        "--beta-penalty-lambda",
        type=float,
        default=None,
        help="Optional override for config.beta_penalty_lambda (default: 0.0030)",
    )
    parser.add_argument(
        "--beta-penalty-power",
        type=float,
        default=None,
        help="Optional override for config.beta_penalty_power (1.0=linear, 2.0=quadratic)",
    )
    parser.add_argument(
        "--factor-beta-ortho-mode",
        type=str,
        default=None,
        choices=["none", "linear", "log"],
        help="Optional override for config.factor_beta_ortho_mode (default: log)",
    )
    parser.add_argument(
        "--val-fitness-mode",
        type=str,
        default=None,
        choices=["beta_neutral", "raw"],
        help="Optional override for config.val_fitness_mode (default: beta_neutral)",
    )
    parser.add_argument(
        "--val-recency-c0-blocks",
        type=int,
        default=None,
        help="Optional override for config.val_recency_c0_blocks (0..4; default: 1)",
    )
    parser.add_argument(
        "--mini-batch-size",
        type=int,
        default=None,
        help="Optional override for config.mini_batch_size (default: 256)",
    )
    parser.add_argument(
        "--rank-max-offset-percentile",
        type=float,
        default=None,
        help="Optional override for config.rank_max_offset_percentile (default: 0.0)",
    )

    args = parser.parse_args()

    sub_b = args.sub_batch.lower() if args.sub_batch else None
    run_cfg = TradingConfig()
    if args.min_active_tilt is not None:
        run_cfg.min_active_tilt = float(args.min_active_tilt)
    if args.benchmark is not None:
        run_cfg.benchmark = str(args.benchmark)
    if args.beta_penalty_lambda is not None:
        run_cfg.beta_penalty_lambda = float(args.beta_penalty_lambda)
    if args.beta_penalty_power is not None:
        run_cfg.beta_penalty_power = float(args.beta_penalty_power)
    if args.factor_beta_ortho_mode is not None:
        run_cfg.factor_beta_ortho_mode = str(args.factor_beta_ortho_mode)
    if args.val_fitness_mode is not None:
        run_cfg.val_fitness_mode = str(args.val_fitness_mode)
    if args.val_recency_c0_blocks is not None:
        run_cfg.val_recency_c0_blocks = int(args.val_recency_c0_blocks)
    if args.mini_batch_size is not None:
        run_cfg.mini_batch_size = int(args.mini_batch_size)
    if args.rank_max_offset_percentile is not None:
        run_cfg.rank_max_offset_percentile = float(args.rank_max_offset_percentile)

    start_t = time.time()
    res = run_walk_forward_pipeline(
        generation=args.generation,
        seeds=args.seeds,
        sub_batch=sub_b,
        force_retrain=args.force_retrain,
        config=run_cfg,
        max_chunk=args.max_chunk,
    )
    print(
        f"\n⏱️ Execution completed in {time.strftime('%H:%M:%S', time.gmtime(time.time() - start_t))}"
    )
