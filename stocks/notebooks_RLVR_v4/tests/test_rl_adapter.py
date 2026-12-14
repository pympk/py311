import pytest
import numpy as np
import pandas as pd
from rl_discovery.adapter import ObservationAdapter, RLVRGymEnv
from typing import Any, List, cast


def test_observation_adapter_integrity():
    """Verifies that Pandas structures flatten into exact 46D float32 Tensors safely."""
    # Mock 12-column Strategy Ensemble (3 Tickers)
    strat_cols = [f"Strat_{i}" for i in range(12)]
    ensemble = pd.DataFrame(np.random.randn(3, 12), columns=strat_cols)
    ensemble.iloc[0, 0] = np.nan  # Inject NaN to test safety

    # Mock 12-column Benchmark Feature Row
    bm_row = pd.Series(np.random.randn(12), index=strat_cols)

    # Mock 10-column Macro DataFrame row
    macro_cols = [
        "Mkt_Ret",
        "Mkt_Ret_Z",
        "Macro_Trend",
        "Macro_Trend_Z",
        "Yield_Curve_10Y2Y_Z",
        "Macro_Trend_Vel_Z",
        "Macro_Trend_Mom",
        "Macro_Vix_Z",
        "Macro_Vix_Ratio",
        "Mkt_Vol_63d_Z",
    ]
    macro_row = pd.Series(np.random.randn(10), index=macro_cols)

    # Process using standardized bm_row
    obs = ObservationAdapter.process(
        ensemble, macro_row, expected_strats=12, bm_row=bm_row
    )

    # Assertions (12 Mean + 12 Std + 12 Benchmark + 10 Macro = 46)
    assert obs.shape == (46,), f"Shape Mismatch: Expected (46,), got {obs.shape}"
    assert obs.dtype == np.float32, f"Type Mismatch: Expected float32, got {obs.dtype}"
    assert not np.isnan(
        obs
    ).any(), "Adapter leaked a NaN into the neural network input!"


class MockDiscoveryEnv:
    """Stubs out DiscoveryEnv with Gymnasium 5-tuple step protocol."""

    def __init__(self):
        self.cube = pd.DataFrame(np.zeros((1, 12)))

    def reset(self, seed=None, **kwargs):
        return {
            "date": pd.Timestamp("2024-01-01"),
            "ensemble": pd.DataFrame(np.random.randn(2, 12)),
            "macro_row": pd.Series(np.zeros(10)),
            "bm_row": pd.Series(np.zeros(12)),
        }

    def step(self, action):
        terminated = False
        truncated = False
        info = {
            "date": pd.Timestamp("2024-01-02"),
            "net_daily_simple_ret": 0.05,
            "bm_daily_simple_ret": 0.0,
            "alpha_daily_simple_ret": 0.05,
            "penalized_alpha_daily_simple_ret": 0.05,
        }
        obs = {
            "date": pd.Timestamp("2024-01-02"),
            "ensemble": pd.DataFrame(np.random.randn(2, 12)),
            "macro_row": pd.Series(np.zeros(10)),
            "bm_row": pd.Series(np.zeros(12)),
        }
        return obs, 0.05, terminated, truncated, info


def test_gym_wrapper_compliance():
    """Verifies the Env complies with Gymnasium specs and handles spaces correctly."""
    mock_macro = pd.DataFrame(
        np.random.randn(2, 10), index=pd.to_datetime(["2024-01-01", "2024-01-02"])
    )

    env = RLVRGymEnv(cast(Any, MockDiscoveryEnv()), mock_macro)

    obs, info = env.reset()
    assert env.observation_space.contains(
        obs
    ), "Reset obs does not fit Observation Space"

    action = env.action_space.sample()

    next_obs, reward, terminated, truncated, step_info = env.step(action)
    assert env.observation_space.contains(
        next_obs
    ), "Step obs does not fit Observation Space"
    assert isinstance(reward, float), "Reward must be a float"
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(step_info, dict)


def test_parallel_chan_scaler_merge_and_sync_across_workers():
    """
    Independent Mathematical Invariant (P1-004):
    Merging 8 workers across 2 epochs with a warm-start prior:
    1. Matches exact independent np.mean/np.var over the combined stream.
    2. Never double-counts the warm-start prior count.
    3. Resets per-worker deltas and broadcasts identical state back to all workers.
    """
    import gymnasium as gym
    from rl_discovery.adapter import ObservationScaler, sync_vector_env_scalers

    rng = np.random.default_rng(77)
    dim = 6
    prior_obs = rng.normal(2.0, 1.5, size=(100, dim))
    prior_scaler = ObservationScaler(shape=(dim,))
    for row in prior_obs:
        prior_scaler.transform(row, update=True)
    base_state = prior_scaler.get_state()

    class _DummyScalerEnv(gym.Env):
        def __init__(self, init_state):
            super().__init__()
            self.observation_space = gym.spaces.Box(
                -np.inf, np.inf, shape=(dim,), dtype=np.float32
            )
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
            self.scaler = ObservationScaler(shape=(dim,))
            self.scaler.load_state(init_state)

        def reset(self, seed=None, options=None):
            return np.zeros(dim, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(dim, dtype=np.float32), 0.0, False, False, {}

    vec_env = gym.vector.SyncVectorEnv(
        [lambda: _DummyScalerEnv(base_state) for _ in range(8)]
    )
    dummy_envs = cast(List[_DummyScalerEnv], vec_env.envs)
    all_new_obs = []
    synced = base_state
    for _epoch in range(2):
        for rank, env in enumerate(dummy_envs):
            batch = rng.normal(-3.0 if rank < 4 else 5.0, 2.0, size=(15, dim))
            all_new_obs.append(batch)
            for row in batch:
                env.scaler.transform(row, update=True)
        synced = sync_vector_env_scalers(vec_env, synced)

    full_stream = np.vstack([prior_obs] + all_new_obs)
    assert synced["count"] == pytest.approx(100.0 + 2 * 8 * 15 + 1e-4, abs=1e-6)
    assert np.allclose(synced["mean"], np.mean(full_stream, axis=0), atol=1e-4)
    merged_var = synced["var"] / synced["count"]
    expected_var = (
        1.0 + np.sum((full_stream - np.mean(full_stream, axis=0)) ** 2, axis=0)
    ) / (len(full_stream) + 1e-4)
    assert np.allclose(merged_var, expected_var, atol=1e-4)

    for env in dummy_envs:
        assert env.scaler._delta_count == 0.0
        assert np.array_equal(env.scaler.mean, synced["mean"])
        assert np.array_equal(env.scaler.var, synced["var"])
    vec_env.close()
