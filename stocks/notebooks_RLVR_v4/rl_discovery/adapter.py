"""
Observation adapters, scalers, Gym wrappers, and Stratified Vectorized Environment Factories
for continuous-action Quant-GRPO (Group Relative Policy Optimization).
"""

from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import gymnasium as gym
import numpy as np
import pandas as pd

from core.settings import TradingConfig
from rl_discovery.environment import DiscoveryEnv


class ObservationScaler:
    """
    Welford online running mean and M2 tracker with inverse hyperbolic sine scaling,
    supporting exact parallel Chan's variance merging across vectorized workers via
    unsynchronized epoch deltas (preventing warm-start prior double-counting).
    """

    def __init__(self, shape: Tuple[int, ...] = (46,), clip_max: float = 5.0):
        self.mean = np.zeros(shape, dtype=np.float32)
        self.var = np.ones(shape, dtype=np.float32)
        self.count = 1e-4
        self._delta_mean = np.zeros(shape, dtype=np.float64)
        self._delta_var = np.zeros(shape, dtype=np.float64)
        self._delta_count = 0.0

    def reset_deltas(self) -> None:
        self._delta_mean = np.zeros(self.mean.shape, dtype=np.float64)
        self._delta_var = np.zeros(self.var.shape, dtype=np.float64)
        self._delta_count = 0.0

    def get_state(self) -> Dict[str, Any]:
        return {
            "mean": self.mean.copy(),
            "var": self.var.copy(),
            "count": float(self.count),
        }

    def transform(self, x: np.ndarray, update: bool = True) -> np.ndarray:
        if update:
            self.count += 1
            delta = x - self.mean
            self.mean += delta / self.count
            delta2 = x - self.mean
            self.var += delta * delta2

            x64 = np.asarray(x, dtype=np.float64)
            self._delta_count += 1.0
            d1 = x64 - self._delta_mean
            self._delta_mean += d1 / self._delta_count
            d2 = x64 - self._delta_mean
            self._delta_var += d1 * d2

        variance = self.var / self.count
        std = np.sqrt(variance) + 1e-8
        scaled_x = (x - self.mean) / std
        return np.arcsinh(scaled_x)

    def load_state(
        self,
        other_scaler: Optional[Union[Dict[str, Any], "ObservationScaler"]] = None,
    ) -> None:
        if other_scaler is None:
            return
        if isinstance(other_scaler, dict):
            if "mean" not in other_scaler or "var" not in other_scaler:
                return
            self.mean = np.asarray(other_scaler["mean"], dtype=np.float32).copy()
            self.var = np.asarray(other_scaler["var"], dtype=np.float32).copy()
            self.count = float(other_scaler.get("count", 1e-4))
        else:
            self.mean = other_scaler.mean.copy()
            self.var = other_scaler.var.copy()
            self.count = float(other_scaler.count)
        self.reset_deltas()

    @staticmethod
    def merge_worker_scalers(
        base_state: Optional[Union[Dict[str, Any], "ObservationScaler"]],
        worker_scalers: List["ObservationScaler"],
    ) -> Dict[str, Any]:
        """Merges worker epoch deltas onto base_state via exact float64 Chan's formula."""
        if not worker_scalers:
            raise ValueError("worker_scalers cannot be empty.")

        if base_state is None:
            shape = worker_scalers[0].mean.shape
            m_mean = np.zeros(shape, dtype=np.float64)
            m_var = np.ones(shape, dtype=np.float64)
            m_count = 1e-4
        elif isinstance(base_state, dict):
            m_mean = np.asarray(base_state["mean"], dtype=np.float64).copy()
            m_var = np.asarray(base_state["var"], dtype=np.float64).copy()
            m_count = float(base_state.get("count", 1e-4))
        else:
            m_mean = np.asarray(base_state.mean, dtype=np.float64).copy()
            m_var = np.asarray(base_state.var, dtype=np.float64).copy()
            m_count = float(base_state.count)

        for ws in worker_scalers:
            nb = float(ws._delta_count)
            if nb <= 0.0:
                continue
            na = m_count
            total_n = na + nb
            delta = ws._delta_mean - m_mean
            m_mean = m_mean + delta * (nb / total_n)
            m_var = m_var + ws._delta_var + (delta * delta) * ((na * nb) / total_n)
            m_count = total_n

        return {
            "mean": m_mean.astype(np.float32),
            "var": m_var.astype(np.float32),
            "count": float(m_count),
        }


class ObservationAdapter:
    """
    Translates DataFrames and Series into RL-safe PyTorch-compatible tensors.
    """

    @staticmethod
    def process(
        ensemble: pd.DataFrame,
        macro_row: pd.Series,
        expected_strats: int,
        bm_row: Optional[Union[pd.Series, np.ndarray]] = None,
    ) -> np.ndarray:
        # 1. Micro/Strategy Cross-Sectional Stats
        if not ensemble.empty and ensemble.shape[1] == expected_strats:
            strat_mean = ensemble.mean(axis=0).fillna(0.0).to_numpy()
            strat_std = ensemble.std(axis=0, ddof=0).fillna(0.0).to_numpy()
        else:
            strat_mean = np.zeros(expected_strats, dtype=np.float32)
            strat_std = np.zeros(expected_strats, dtype=np.float32)

        # 2. Benchmark Strategy Vector Alignment
        if bm_row is not None:
            if isinstance(bm_row, pd.Series):
                bm_vals = bm_row.fillna(0.0).to_numpy()
            else:
                bm_vals = np.asarray(bm_row)
            if len(bm_vals) != expected_strats:
                bm_vals = np.zeros(expected_strats, dtype=np.float32)
        else:
            bm_vals = np.zeros(expected_strats, dtype=np.float32)

        # 3. Macro Context
        macro_vals = macro_row.fillna(0.0).to_numpy()

        # 4. Assemble and Cast (Mean [N], Std [N], Benchmark [N], Macro [M])
        obs = np.concatenate(
            [
                np.asarray(strat_mean, dtype=np.float32),
                np.asarray(strat_std, dtype=np.float32),
                np.asarray(bm_vals, dtype=np.float32),
                np.asarray(macro_vals, dtype=np.float32),
            ]
        ).astype(np.float32)

        return np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)


class RLVRGymEnv(gym.Env):
    """
    Gym wrapper for DiscoveryEnv with integrated state scaling, telemetry isolation,
    and hermetic sub-environment PRNG seed retention.
    """

    def __init__(
        self,
        discovery_env: DiscoveryEnv,
        macro_df: pd.DataFrame,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.env = discovery_env
        self.macro_df = macro_df
        self.worker_seed = seed

        self.num_features = self.env.cube.shape[1]
        self.num_macro = len(self.macro_df.columns)
        self.obs_dim = 3 * self.num_features + self.num_macro

        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.num_features + 4,), dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

        if seed is not None:
            self.action_space.seed(seed)
            self.observation_space.seed(seed)
            # Initialize Gymnasium PRNG immediately to block /dev/urandom fallback leaks
            super().reset(seed=seed)

        self.scaler = ObservationScaler(shape=(self.obs_dim,))
        self.is_training = True

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict[str, Any]]:
        # Preserve determinism across unseeded resets while avoiding repetitive start loops
        target_seed = seed
        if (
            target_seed is None
            and getattr(self, "_np_random", None) is None
            and self.worker_seed is not None
        ):
            target_seed = self.worker_seed

        super().reset(seed=target_seed)
        obs_dict = self.env.reset(seed=target_seed)
        raw_obs = self._build_obs(obs_dict)
        scaled_obs = self.scaler.transform(raw_obs, update=self.is_training)
        info = {"date": obs_dict.get("date", pd.Timestamp.min)}
        return scaled_obs, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        obs_dict, reward, terminated, truncated, info = self.env.step(action)
        raw_obs = self._build_obs(obs_dict)
        scaled_obs = self.scaler.transform(raw_obs, update=self.is_training)
        return scaled_obs, float(reward), terminated, truncated, info

    def _build_obs(self, obs_dict: Dict[str, Any]) -> np.ndarray:
        ensemble = obs_dict["ensemble"]

        if "macro_row" in obs_dict:
            macro_row = obs_dict["macro_row"]
        else:
            date = obs_dict["date"]
            if date in self.macro_df.index:
                macro_row = self.macro_df.loc[date]
            else:
                macro_row = pd.Series(0.0, index=self.macro_df.columns)

        bm_row = obs_dict.get("bm_row", None)

        return ObservationAdapter.process(
            ensemble=ensemble,
            macro_row=macro_row,
            expected_strats=self.num_features,
            bm_row=bm_row,
        )


def make_stratified_train_envs(
    feature_cube: pd.DataFrame,
    simple_ret_matrix: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    macro_df: pd.DataFrame,
    config: TradingConfig,
    num_envs: Optional[int] = None,
    episode_steps: Optional[int] = None,
    hist_cutoff_idx: Optional[int] = None,
    initial_scaler_state: Optional[Union[Dict[str, Any], ObservationScaler]] = None,
    seed: Optional[int] = None,
    beta_matrix: Optional[pd.DataFrame] = None,
    valid_segments: Optional[List[Tuple[int, int]]] = None,
) -> gym.vector.SyncVectorEnv:
    """
    Constructs a vectorized SyncVectorEnv enforcing Generation 17 Stratified Replay bounds
    with strict rank-isolated worker seeding (seed + rank * 1000).
    """
    active_num_envs = num_envs if num_envs is not None else int(config.num_envs)
    active_episode_steps = (
        episode_steps
        if episode_steps is not None
        else int(getattr(config, "num_steps", getattr(config, "episode_steps", 128)))
    )

    if hist_cutoff_idx is not None:
        if active_num_envs < 2 or active_num_envs % 2 != 0:
            raise ValueError(
                f"num_envs must be an even integer >= 2 for stratified sampling, got {active_num_envs}."
            )
        if hist_cutoff_idx <= 0 or hist_cutoff_idx >= len(calendar):
            raise ValueError(
                f"hist_cutoff_idx={hist_cutoff_idx} is out of bounds for calendar of length {len(calendar)}."
            )

    half_envs = active_num_envs // 2

    def make_env_thunk(rank: int) -> Callable[[], RLVRGymEnv]:
        def thunk() -> RLVRGymEnv:
            if hist_cutoff_idx is not None:
                bounds = (
                    (0, hist_cutoff_idx)
                    if rank < half_envs
                    else (hist_cutoff_idx, len(calendar) - 1)
                )
            else:
                bounds = None

            worker_seed = (seed + rank * 1000) if seed is not None else None

            discovery_env = DiscoveryEnv(
                feature_cube=feature_cube,
                simple_ret_matrix=simple_ret_matrix,
                calendar=calendar,
                macro_df=macro_df,
                config=config,
                randomize_start=True,
                episode_steps=active_episode_steps,
                start_idx_bounds=bounds,
                valid_segments=valid_segments,
                seed=worker_seed,
                beta_matrix=beta_matrix,
            )
            gym_env = RLVRGymEnv(discovery_env, macro_df, seed=worker_seed)
            gym_env.is_training = True
            if initial_scaler_state is not None:
                gym_env.scaler.load_state(initial_scaler_state)
            return gym_env

        return thunk

    return gym.vector.SyncVectorEnv([make_env_thunk(i) for i in range(active_num_envs)])


def make_eval_env(
    feature_cube: pd.DataFrame,
    simple_ret_matrix: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    macro_df: pd.DataFrame,
    config: TradingConfig,
    scaler_state: Optional[Union[Dict[str, Any], ObservationScaler]] = None,
    seed: Optional[int] = None,
    beta_matrix: Optional[pd.DataFrame] = None,
) -> RLVRGymEnv:
    """
    Constructs a deterministic validation / test RLVRGymEnv enforcing:
    1. episode_steps = 0 (unbounded, calendar-terminating execution).
    2. is_training = False (strictly freezes observation scaler to eliminate distributional leakage).
    """
    discovery_env = DiscoveryEnv(
        feature_cube=feature_cube,
        simple_ret_matrix=simple_ret_matrix,
        calendar=calendar,
        macro_df=macro_df,
        config=config,
        randomize_start=False,
        episode_steps=0,
        seed=seed,
        beta_matrix=beta_matrix,
    )
    gym_env = RLVRGymEnv(discovery_env, macro_df, seed=seed)
    gym_env.is_training = False
    if scaler_state is not None:
        gym_env.scaler.load_state(scaler_state)
    return gym_env


def sync_vector_env_scalers(
    vec_env: gym.vector.SyncVectorEnv,
    base_state: Optional[Union[Dict[str, Any], ObservationScaler]] = None,
) -> Dict[str, Any]:
    """Merges ObservationScaler epoch deltas across all SyncVectorEnv workers and broadcasts back."""
    worker_scalers: List[ObservationScaler] = []
    for env_wrapper in vec_env.envs:
        scaler = getattr(
            env_wrapper,
            "scaler",
            getattr(getattr(env_wrapper, "unwrapped", env_wrapper), "scaler", None),
        )
        if scaler is not None:
            worker_scalers.append(scaler)

    merged_state = ObservationScaler.merge_worker_scalers(base_state, worker_scalers)
    for scaler in worker_scalers:
        scaler.load_state(merged_state)
    return merged_state
