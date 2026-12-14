from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch

from core.quant import QuantUtils
from core.settings import TradingConfig
from rl_discovery.adapter import make_eval_env
from rl_discovery.agent import AbsoluteZeroAgent


class AgentEvaluator:
    """
    Deterministic OOS Evaluator with Mark-to-Market (MTM) FIFO Accounting.
    """

    @staticmethod
    def evaluate(
        agent,
        env,
        device: torch.device = torch.device("cpu"),
        detailed_log: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        agent.eval()
        obs, info = env.reset()

        net_simple_returns_list: List[float] = []
        bm_simple_returns_list: List[float] = []
        equity_curve: List[float] = [1.0]
        bm_equity_curve: List[float] = [1.0]
        alpha_equity_curve: List[float] = [1.0]
        dates: List[Any] = [info.get("date", pd.Timestamp.min)]

        trade_blotter: List[Dict[str, Any]] = []
        done = False

        with torch.no_grad():
            while not done:
                obs_tensor = (
                    torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
                )

                # NEW (Strict parity with agent policy distribution mean):
                # NEW (Strict parity with agent policy distribution mean):
                action = agent.get_deterministic_action(obs_tensor).cpu().numpy()[0]
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)

                net_daily_simple_ret = float(info["net_daily_simple_ret"])
                bm_daily_simple_ret = float(info["bm_daily_simple_ret"])
                alpha_daily_simple_ret = float(info["alpha_daily_simple_ret"])
                penalized_alpha_daily_simple_ret = float(
                    info["penalized_alpha_daily_simple_ret"]
                )

                # Strict Geometric Wealth Ratio Compounding
                new_agent_equity, new_bm_equity, new_alpha_equity = (
                    QuantUtils.step_compounding_curves(
                        prev_portfolio_equity=equity_curve[-1],
                        prev_benchmark_equity=bm_equity_curve[-1],
                        net_daily_ret=net_daily_simple_ret,
                        bm_daily_ret=bm_daily_simple_ret,
                    )
                )

                date_val = info.get("date")
                date_str = (
                    date_val.strftime("%Y-%m-%d")
                    if hasattr(date_val, "strftime")
                    else str(date_val) if date_val is not None else None
                )
                buy_date_val = info.get("buy_date")
                buy_date_str = (
                    buy_date_val.strftime("%Y-%m-%d")
                    if hasattr(buy_date_val, "strftime")
                    else str(buy_date_val) if buy_date_val is not None else None
                )
                sell_date_val = info.get("sell_date")
                sell_date_str = (
                    sell_date_val.strftime("%Y-%m-%d")
                    if hasattr(sell_date_val, "strftime")
                    else str(sell_date_val) if sell_date_val is not None else None
                )

                if detailed_log:
                    trade_blotter.append(
                        {
                            "date": date_str,
                            "decision_date": date_str,
                            "buy_date": buy_date_str,
                            "sell_date": sell_date_str,
                            "universe_size": info.get("universe_size"),
                            "max_score": info.get("max_score"),
                            "min_score": info.get("min_score"),
                            "observation": obs.copy().tolist(),
                            "raw_actions": action.copy().tolist(),
                            "offset": info.get("offset"),
                            "width": info.get("width"),
                            "top_3": info.get("top_3"),
                            "tickers": info.get("tickers"),
                            "weight_active": info.get("weight_active"),
                            "weight_benchmark": info.get("weight_benchmark"),
                            "weight_cash": info.get("weight_cash"),
                            "equity_exposure": info.get("equity_exposure"),
                            "active_tilt": info.get("active_tilt"),
                            "basket_beta": info.get("basket_beta", 1.0),
                            "candidate_beta": info.get("candidate_beta", 1.0),
                            "w_active_max": info.get("w_active_max", 1.0),
                            "predicted_reward": 0.0,
                            "rl_reward_received": float(reward),
                            "gross_stock_daily_simple_ret": info.get(
                                "gross_stock_daily_simple_ret"
                            ),
                            "bm_daily_simple_ret": bm_daily_simple_ret,
                            "cash_daily_simple_ret": info.get(
                                "cash_daily_simple_ret", 0.0
                            ),
                            "slippage_daily_simple_loss": info.get(
                                "slippage_daily_simple_loss", 0.0
                            ),
                            "gross_daily_simple_ret": info.get(
                                "gross_daily_simple_ret"
                            ),
                            "net_daily_simple_ret": net_daily_simple_ret,
                            "alpha_daily_simple_ret": alpha_daily_simple_ret,
                            "penalized_alpha_daily_simple_ret": penalized_alpha_daily_simple_ret,
                            "agent_equity": new_agent_equity,
                            "bm_equity": new_bm_equity,
                            "alpha_equity": new_alpha_equity,
                        }
                    )

                net_simple_returns_list.append(net_daily_simple_ret)
                bm_simple_returns_list.append(bm_daily_simple_ret)

                equity_curve.append(new_agent_equity)
                bm_equity_curve.append(new_bm_equity)
                alpha_equity_curve.append(new_alpha_equity)

                dates.append(info.get("date", pd.Timestamp.min))
                obs = next_obs

        agent.train()

        port_arr = np.asarray(net_simple_returns_list, dtype=np.float64)
        bm_arr = np.asarray(bm_simple_returns_list, dtype=np.float64)
        eq_arr = np.asarray(equity_curve, dtype=np.float64)
        bm_eq_arr = np.asarray(bm_equity_curve, dtype=np.float64)

        total_return = float(eq_arr[-1] - 1.0) if eq_arr.size > 0 else 0.0
        bm_total_return = float(bm_eq_arr[-1] - 1.0) if bm_eq_arr.size > 0 else 0.0
        excess_return = float(total_return - bm_total_return)

        # 1. Raw Portfolio Sharpe Ratio
        mean_ret = float(np.mean(port_arr)) if port_arr.size > 0 else 0.0
        std_dev = float(np.std(port_arr, ddof=1)) if port_arr.size > 1 else 0.0
        sharpe = float((mean_ret / std_dev) * np.sqrt(252.0)) if std_dev > 1e-8 else 0.0

        # 2. Information Ratio (Alpha Spread Sharpe)
        active_spread = port_arr - bm_arr
        active_mean = float(np.mean(active_spread)) if active_spread.size > 0 else 0.0
        active_std = (
            float(np.std(active_spread, ddof=1)) if active_spread.size > 1 else 0.0
        )
        info_ratio = (
            float((active_mean / active_std) * np.sqrt(252.0))
            if active_std > 1e-8
            else 0.0
        )

        # 3. Sortino Ratio (on Alpha Spread)
        downside_alpha = active_spread[active_spread < 0.0]
        downside_alpha_std = (
            float(np.std(downside_alpha, ddof=1)) if downside_alpha.size > 1 else 0.0
        )
        sortino = (
            float((active_mean / downside_alpha_std) * np.sqrt(252.0))
            if downside_alpha_std > 1e-8
            else (info_ratio if info_ratio > 0.0 else 0.0)
        )

        # 4. Maximum Drawdown
        running_max = np.maximum.accumulate(eq_arr)
        drawdowns = (eq_arr - running_max) / np.maximum(running_max, 1e-8)
        max_drawdown = float(np.min(drawdowns)) if drawdowns.size > 0 else 0.0

        # 5. Beta to Benchmark
        bm_var = float(np.var(bm_arr, ddof=1)) if bm_arr.size > 1 else 0.0
        if bm_var > 1e-8 and port_arr.size > 1:
            cov_mat = np.cov(port_arr, bm_arr)
            beta = float(cov_mat[0, 1] / bm_var)
        else:
            beta = 1.0

        # 6. Composite Fitness Metric (Generation 12 Invariant)
        # Pure benchmark-relative active alpha fitness
        composite_fitness = QuantUtils.compute_composite_fitness(
            excess_return=excess_return,
            information_ratio=info_ratio,
        )

        results: Dict[str, Any] = {
            "total_return": total_return,
            "bm_total_return": bm_total_return,
            "excess_return": excess_return,
            "sharpe_ratio": float(sharpe),
            "sortino_ratio": float(sortino),
            "max_drawdown": max_drawdown,
            "information_ratio": float(info_ratio),
            "composite_fitness": composite_fitness,
            "fitness": composite_fitness,
            "beta": float(beta),
            "equity_curve": equity_curve,
            "bm_equity_curve": bm_equity_curve,
            "alpha_equity_curve": alpha_equity_curve,
            "dates": dates,
            "steps": len(net_simple_returns_list),
        }

        if detailed_log:
            results["blotter"] = trade_blotter
            results["metadata"] = metadata or {}

        return results


def assert_chunk_split_invariants(
    cal_train: pd.DatetimeIndex,
    train_segments: List[Tuple[int, int]],
    val_calendars: List[pd.DatetimeIndex],
    val_ranges: List[Tuple[int, int]],
    holding_period: int,
    cal_deploy: Optional[pd.DatetimeIndex] = None,
    master_calendar: Optional[pd.DatetimeIndex] = None,
) -> None:
    """
    Runtime anti-leakage guard enforcing strict pairwise disjointness and
    >= (holding_period + 1) embargo across train, val, and deploy calendars.
    """
    embargo = int(holding_period) + 1
    if len(val_calendars) != len(val_ranges):
        raise AssertionError(
            f"val_calendars ({len(val_calendars)}) and val_ranges ({len(val_ranges)}) length mismatch."
        )

    sorted_vals = sorted(val_ranges, key=lambda x: x[0])
    for idx in range(1, len(sorted_vals)):
        prev_s, prev_e = sorted_vals[idx - 1]
        curr_s, curr_e = sorted_vals[idx]
        if prev_e >= curr_s:
            raise AssertionError(
                f"Overlapping validation ranges: [{prev_s}, {prev_e}] and [{curr_s}, {curr_e}]."
            )

    for vs, ve in val_ranges:
        for ts, te in train_segments:
            if not ((te + embargo <= vs) or (ts >= ve + embargo)):
                raise AssertionError(
                    f"Purge invariant violated: train [{ts}, {te}] overlaps val [{vs}, {ve}] "
                    f"with embargo={embargo}."
                )

    train_dates = {
        cal_train[i] for ts, te in train_segments for i in range(int(ts), int(te) + 1)
    }
    val_dates = {d for vc in val_calendars for d in vc}
    if not train_dates.isdisjoint(val_dates):
        raise AssertionError("Train segment dates overlap validation block dates.")

    if cal_deploy is not None and len(cal_deploy) > 0:
        deploy_dates = set(cal_deploy)
        if not set(cal_train).isdisjoint(deploy_dates):
            raise AssertionError("Training calendar overlaps deployment calendar.")
        if len(cal_train) > 0 and cal_train.max() >= cal_deploy.min():
            raise AssertionError(
                f"Training calendar max {cal_train.max()} >= deploy start {cal_deploy.min()}."
            )
        if not val_dates.isdisjoint(deploy_dates):
            raise AssertionError("Validation dates overlap deployment calendar.")
        if val_dates:
            max_val_date = max(val_dates)
            if max_val_date >= cal_deploy.min():
                raise AssertionError(
                    f"Validation max date {max_val_date} >= deploy start {cal_deploy.min()}."
                )
            if master_calendar is not None:
                val_pos = int(master_calendar.searchsorted(max_val_date, side="left"))
                dep_pos = int(master_calendar.searchsorted(cal_deploy[0], side="left"))
                if (
                    val_pos >= len(master_calendar)
                    or master_calendar[val_pos] != max_val_date
                    or dep_pos >= len(master_calendar)
                    or master_calendar[dep_pos] != cal_deploy[0]
                ):
                    raise AssertionError(
                        "Validation/deploy boundary dates missing from master_calendar."
                    )
                if (dep_pos - val_pos) < embargo:
                    raise AssertionError(
                        f"Val-to-deploy embargo violated: gap={dep_pos - val_pos} < {embargo}."
                    )
        if master_calendar is not None and len(cal_train) > 0:
            train_max = cal_train.max()
            train_pos = int(master_calendar.searchsorted(train_max, side="left"))
            dep_pos = int(master_calendar.searchsorted(cal_deploy[0], side="left"))
            if (dep_pos - train_pos) <= int(holding_period):
                raise AssertionError(
                    f"Train forward-horizon leakage: last train pos {train_pos} + H={holding_period} "
                    f"reaches/crosses deploy start pos {dep_pos}."
                )


def build_purged_oos_val_split(
    cal_train: pd.DatetimeIndex,
    chunk_specs: List[Dict[str, Any]],
    current_chunk_id: int,
    holding_period: int,
    episode_steps: int,
    c0_val_blocks: int = 4,
    c0_block_len: int = 54,
    expand_block_len: int = 50,
) -> Tuple[List[Tuple[int, int]], List[pd.DatetimeIndex], List[Tuple[int, int]]]:
    """
    Constructs strictly out-of-sample, (H+1)-day purged multi-regime validation blocks
    while keeping `cal_train` contiguous for VectorizedGroupSleeveOracle indexing and
    preserving the most recent ~8-9 months before deploy_start inside training segments.
    """
    n_total = len(cal_train)
    embargo = int(holding_period) + 1
    c0_end_ts = pd.Timestamp(chunk_specs[0]["train_end"])
    c0_len_full = int(cal_train.searchsorted(c0_end_ts, side="right"))
    c0_len = (
        max(0, c0_len_full - int(holding_period)) if current_chunk_id > 0 else n_total
    )

    val_ranges: List[Tuple[int, int]] = []
    margin = max(int(episode_steps) + embargo + 10, 180)
    tail_keep = max(int(episode_steps) + 2 * embargo + 10, 180)
    usable_span = c0_len - tail_keep - margin
    if usable_span < c0_val_blocks * c0_block_len:
        raise ValueError(
            f"Chunk 0 calendar too short ({c0_len}d) for {c0_val_blocks} purged OOS val blocks."
        )

    cell = usable_span // c0_val_blocks
    for b in range(c0_val_blocks):
        v_start = margin + b * cell
        v_end = v_start + c0_block_len - 1
        val_ranges.append((v_start, v_end))

    for k in range(1, current_chunk_id + 1):
        cutoff_raw = chunk_specs[k].get("hist_cutoff_date")
        if cutoff_raw is None:
            continue
        cutoff_ts = pd.Timestamp(cutoff_raw)
        new_start = int(cal_train.searchsorted(cutoff_ts, side="right"))
        if k < current_chunk_id:
            next_end_ts = pd.Timestamp(chunk_specs[k]["train_end"])
            next_boundary = int(cal_train.searchsorted(next_end_ts, side="right"))
        else:
            next_boundary = n_total - int(holding_period) - 1

        v_start = new_start + embargo
        v_end = v_start + expand_block_len - 1
        if next_boundary - (v_end + embargo + 1) >= int(episode_steps):
            val_ranges.append((v_start, v_end))

    val_ranges = sorted(val_ranges, key=lambda x: x[0])

    train_segments: List[Tuple[int, int]] = []
    cursor = 0
    for vs, ve in val_ranges:
        seg_end = vs - embargo - 1
        if seg_end >= cursor:
            train_segments.append((cursor, seg_end))
        cursor = ve + embargo + 1
    if cursor <= n_total - 1:
        train_segments.append((cursor, n_total - 1))

    val_calendars = [cal_train[vs : ve + 1] for vs, ve in val_ranges]
    assert_chunk_split_invariants(
        cal_train=cal_train,
        train_segments=train_segments,
        val_calendars=val_calendars,
        val_ranges=val_ranges,
        holding_period=holding_period,
    )
    return train_segments, val_calendars, val_ranges


def evaluate_purged_val_blocks(
    agent: AbsoluteZeroAgent,
    feature_cube: pd.DataFrame,
    simple_ret_matrix: pd.DataFrame,
    macro_df: pd.DataFrame,
    config: TradingConfig,
    scaler_state: Any,
    val_calendars: List[pd.DatetimeIndex],
    seed: int,
    beta_matrix: Optional[pd.DataFrame],
    device: torch.device,
) -> Dict[str, float]:
    """Evaluates each contiguous OOS validation block independently (is_training=False) and aggregates daily returns."""
    port_rets_parts: List[np.ndarray] = []
    bm_rets_parts: List[np.ndarray] = []

    for cal_block in val_calendars:
        if len(cal_block) < 4:
            continue
        gym_val_b = make_eval_env(
            feature_cube=feature_cube,
            simple_ret_matrix=simple_ret_matrix,
            calendar=cal_block,
            macro_df=macro_df,
            config=config,
            scaler_state=scaler_state,
            seed=seed,
            beta_matrix=beta_matrix,
        )
        res_b = AgentEvaluator.evaluate(agent, gym_val_b, device=device)
        eq_b = np.asarray(res_b["equity_curve"], dtype=np.float64)
        bm_eq_b = np.asarray(res_b["bm_equity_curve"], dtype=np.float64)
        if eq_b.size > 1 and bm_eq_b.size > 1:
            port_rets_parts.append(np.diff(eq_b) / np.maximum(eq_b[:-1], 1e-8))
            bm_rets_parts.append(np.diff(bm_eq_b) / np.maximum(bm_eq_b[:-1], 1e-8))

    if not port_rets_parts:
        return {
            "sharpe_ratio": 0.0,
            "excess_return": -1.0,
            "information_ratio": -1.0,
            "val_beta": 1.0,
            "res_excess_return": -1.0,
            "res_information_ratio": -1.0,
            "val_fitness": -20.0,
            "oos_days": 0,
        }

    port_arr = np.concatenate(port_rets_parts)
    bm_arr = np.concatenate(bm_rets_parts)

    total_ret = float(np.prod(1.0 + port_arr) - 1.0)
    bm_total_ret = float(np.prod(1.0 + bm_arr) - 1.0)
    excess_return = float(total_ret - bm_total_ret)

    mean_p = float(np.mean(port_arr))
    std_p = float(np.std(port_arr, ddof=1)) if port_arr.size > 1 else 0.0
    sharpe = float((mean_p / std_p) * np.sqrt(252.0)) if std_p > 1e-8 else 0.0

    spread = port_arr - bm_arr
    mean_s = float(np.mean(spread))
    std_s = float(np.std(spread, ddof=1)) if spread.size > 1 else 0.0
    info_ratio = float((mean_s / std_s) * np.sqrt(252.0)) if std_s > 1e-8 else 0.0

    bm_var = float(np.var(bm_arr, ddof=1)) if bm_arr.size > 1 else 0.0
    if bm_var > 1e-8 and port_arr.size > 1:
        cov_mat = np.cov(port_arr, bm_arr)
        val_beta = float(cov_mat[0, 1] / bm_var)
    else:
        val_beta = 1.0

    beta_penalty = QuantUtils.calculate_beta_corridor_penalty(
        beta=val_beta,
        corridor_low=float(getattr(config, "beta_corridor_low", 0.90)),
        corridor_high=float(getattr(config, "beta_corridor_high", 1.25)),
        penalty_lambda=float(getattr(config, "beta_penalty_lambda", 0.0005)),
        penalty_power=float(getattr(config, "beta_penalty_power", 1.0)),
    )

    # Feasible Gross <= 1.0 hedged valuation: deleverage beta > 1.0 by 1/val_beta (no free short-BM leverage)
    hedge_scale = max(1.0, val_beta)
    raw_res_alpha = (port_arr - val_beta * bm_arr) / hedge_scale
    res_alpha = raw_res_alpha - beta_penalty

    res_excess_return = float(np.prod(1.0 + res_alpha) - 1.0)
    mean_res = float(np.mean(res_alpha))
    std_res = float(np.std(res_alpha, ddof=1)) if res_alpha.size > 1 else 0.0
    res_info_ratio = (
        float((mean_res / std_res) * np.sqrt(252.0)) if std_res > 1e-8 else 0.0
    )

    fitness_mode = (
        str(getattr(config, "val_fitness_mode", "beta_neutral")).strip().lower()
    )
    if fitness_mode == "raw":
        val_fitness = QuantUtils.compute_composite_fitness(
            excess_return=excess_return,
            information_ratio=info_ratio,
        )
    elif fitness_mode == "beta_neutral":
        val_fitness = QuantUtils.compute_composite_fitness(
            excess_return=res_excess_return,
            information_ratio=res_info_ratio,
        )
    else:
        raise ValueError(
            f"Unsupported val_fitness_mode '{fitness_mode}'. Expected 'beta_neutral' or 'raw'."
        )

    return {
        "sharpe_ratio": sharpe,
        "excess_return": excess_return,
        "information_ratio": info_ratio,
        "val_beta": val_beta,
        "val_beta_penalty": float(beta_penalty * port_arr.size),
        "res_excess_return": res_excess_return,
        "res_information_ratio": res_info_ratio,
        "val_fitness": float(val_fitness),
        "oos_days": int(port_arr.size),
    }
