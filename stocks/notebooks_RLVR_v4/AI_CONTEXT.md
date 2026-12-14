# AI_CONTEXT.md: Production System State & Quantitative Ledger (v4 Quant GRPO)

## 1. Quantitative Architecture & Domain Model

- **Model Framing:** Overlapping Mark-to-Market (MTM) Multi-Sleeve Portfolio via Group Relative Policy Optimization (Quant-GRPO).
- **Critic Decoupling Contract:** Neural critic $V_\phi(s)$, parametric value heads, value loss functions, critic optimizers, and GAE temporal discounting ($\gamma, \lambda$) are permanently excised. Actor policy $\pi_\theta(a \mid s)$ is optimized exclusively via non-parametric group tournaments on decision date $T$ across forward holding horizon $H$.
- **Staggered Sleeves:** Capital is divided into $H$ equal portions (Weight per sleeve = $1/H$, where $H = \text{config.holding\_period}$).
- **Intra-Sleeve Weighting:** Assets within each active sleeve are strictly equally weighted ($1/K_t$). List ordering is irrelevant; evaluate baskets via set equality or Jaccard similarity.
- **Execution Convention (T+1 Close):** Eliminates lookahead bias.
  - Day $T$ (Close): Feature observation up to $T$. Policy outputs continuous action distribution $\pi_\theta(\cdot \mid s_T)$ and samples $G \ge 8$ candidate tournament actions.
  - Day $T \to T+1$: Pending order state. Zero PnL exposure.
  - Day $T+1$ (Close): Sleeve executes at $P_{T+1}$ (`buy_date`). Sleeve becomes active.
  - Day $T+1 \to T+H+1$: MTM active holding for $H$ consecutive market sessions.
  - Day $T+H+1$ (Close): Sleeve liquidates at $P_{T+H+1}$ (`sell_date`). Drops out of sleeve queue.
- **Vectorized Return Indexing (from row $T$ perspective):**
  - Holding Day 1 ($T+1 \to T+2$): `ret_1d.shift(-2)`
  - Holding Day $k$ ($T+k \to T+k+1$): `ret_1d.shift(-(k+1))`
  - Holding Day $H$ ($T+H \to T+H+1$): `ret_1d.shift(-(H+1))`
- **Exposure Mandates:** Gross Exposure = 1.0 (Zero cash hoarding, `max_cash_pct = 0.0`). Downside risk management is governed strictly via dynamic benchmark beta hedging (`min_active_tilt = 0.20`), not cash un-investment.
- **Allocation Semantics:**
  - `active_tilt`: Policy-level dynamic beta hedge parameter governing equity appetite ($\text{active\_tilt} \in [\text{min\_active\_tilt}, 1.0]$).
  - `weight_active`: Realized portfolio-level capital allocated to active baskets ($w_{\text{active}} = \text{equity\_exposure} \cdot \text{active\_tilt}$). On uninitialized sessions ($num\_active == 0$) or when no non-empty active sleeve is held (`not has_active_holdings`), the engine falls back safely to $w_{\text{active}} = 0.0$, $w_{\text{benchmark}} = \text{equity\_exposure}$ (`1.0` under zero-cash), $w_{\text{cash}} = 0.0$.
- **Dynamic Config Invariant:** NEVER hardcode `'SPY'` or holding periods in code, tests, or notebooks. Reference dynamic fields `config.benchmark` and `config.holding_period`.
- **System-Wide NaN Policy:** Prices (Open, High, Low, Close) MUST remain `NaN` if un-traded (Pre-IPO, Halted, Delisted). NEVER fill missing prices with `0.0`. Features may be zero-filled where appropriate.
- **Clean Equity Universe Mandate (Gen 47+ & Survivorship Audit Gen 58):** `df_ohlcv.parquet` (1,710 tickers) preserves `config.benchmark` and synthetic `CASH` for accounting and rolling beta calculation. `UniverseScreener` / `AlphaCache` (`alpha_cache_41d_2015.parquet`, 962 single-name equities, $K=12$ features, 2,950 dates `2015-01-02 -> 2026-09-25`) strictly exclude `CASH`, `config.benchmark`, `config.calendar_ticker`, and all Finviz/manifest-tagged ETFs, CEFs, ETNs, and physical commodity trusts (`exclude_non_equities = True`). **Caveat (Gen 58 Audit):** `1,709 / 1,710` tickers in `df_ohlcv` survive to `2026-09-25` (1 early-terminating ticker), indicating strong survivorship bias in the underlying OHLCV universe (`D0-001`).
- **Tournament Reward & Factor Ranking Formulation (Gen 52+ Active):**
  - Historical Stock Beta: $\hat{\beta}_{i, T} = \frac{\text{Cov}_{41}(r_i, r_{\text{bm}})}{\text{Var}_{41}(r_{\text{bm}})}$, clamped to $[0.20, 5.00]$ via `TradingConfig.beta_clip_max = 5.0` (Gen 48+; zero lookahead backward simple returns).
  - **Cross-Sectional Beta-Orthogonalized Scoring (`factor_beta_ortho_mode = "log"`, Gen 52+):** Each cross-sectional Z-scored factor $z_{\cdot, k}$ is residualized against standardized $\log(\hat{\beta}_{\cdot, T})$ on decision date $T$ via `QuantUtils.standardize_and_orthogonalize_factors`, then re-standardized and clipped to $[-4, 4]$ before ranking via $z^{\perp} w$.
  - Stock Basket Beta & Candidate Sleeve Beta:
    $$\bar{\beta}_{\text{basket}} = \frac{1}{K} \sum_{i \in \text{basket}} \hat{\beta}_{i, T}, \qquad \hat{\beta}_{T, g} = 1.0 + w_{\text{active}}(\bar{\beta}_{\text{basket}} - 1.0)$$
  - Linear-Hinge Basket-Beta Barrier Penalty (`QuantUtils.calculate_beta_corridor_penalty` -> `calculate_linear_hinge_penalty`, reverted to Gen 48 Control):
    $$\mathcal{P}(\bar{\beta}_{\text{basket}}) = \lambda_\beta \cdot \max(0, \bar{\beta}_{\text{basket}} - \beta_{\max}) + \lambda_\beta \cdot \max(0, \beta_{\min} - \bar{\beta}_{\text{basket}})$$
    *(Active `TradingConfig` defaults: `beta_penalty_power = 1.0`, $\lambda_\beta = 0.0005$, $\beta_{\min} = 0.90$, $\beta_{\max} = 1.25$, `rank_max_offset_percentile = 1.0`, `enable_structural_beta_budget = False`.)*
  - Realized Constrained Reward (neutralizes realized $\hat{\beta}_{T, g}$, penalizes $\bar{\beta}_{\text{basket}}$):
    $$R_{T, g} = \frac{1}{H} \sum_{h=1}^H \left( r_{T, g, h}^{\text{net}} - \hat{\beta}_{T, g} \cdot r_{T, \text{bm}, h} \right) - \mathcal{P}(\bar{\beta}_{\text{basket}})$$
    *(Cumulative `reward_metric` modes scale penalty by $H$.)*
  - Non-parametric group tournament statistics:
    $$\mu_G = \frac{1}{G} \sum_{g=1}^G R_{T, g}, \quad \sigma_G = \sqrt{\frac{1}{G} \sum_{g=1}^G (R_{T, g} - \mu_G)^2 + 10^{-8}}$$
    $$A_{T, g} = \begin{cases} \frac{R_{T, g} - \mu_G}{\sigma_G} & \text{if } \sigma_G > 10^{-8} \\ 0.0 & \text{otherwise} \end{cases}$$
  - Statistical Invariants: $\sum_{g=1}^G A_{T, g} \equiv 0$ (Zero-sum advantage). Advantage standard deviation $\text{std}(A) \approx 1.0$.

---

## 2. Production Module & Sub-Batch Runner Architecture

1. **`core/paths.py`:** Dynamic `__file__`-relative root resolution (`NOTEBOOKS_RLVR_ROOT = Path(__file__).resolve().parents[1]`); zero hardcoded folder version strings.
2. **`core/quant.py` (Quantitative Math Kernels):**
   - **`QuantUtils.build_rolling_beta_matrix`:** Backward simple-return rolling covariance/variance engine against `config.benchmark` over `beta_window` (41d). Default clamp $[0.20, 2.50]$; `run_walk_forward.py` binds `config.beta_clip_max` (`5.0` in Gen 48+). Guarantees zero future price leakage.
   - **`QuantUtils.calculate_beta_corridor_penalty`:** Single source of truth dispatching `calculate_linear_hinge_penalty` ($L_1$) or `calculate_quadratic_hinge_penalty` ($L_2$) for both `core/oracle.py` and `rl_discovery/validator.py` (`P1-001` closed).
   - **`QuantUtils.standardize_and_orthogonalize_factors`:** Cross-sectional Z-score + optional `linear`/`log` beta residualization (`z_clip = 4.0`).
3. **`data_pipeline/screener.py` & `data_pipeline/cache.py`:**
   - **`build_excluded_non_equity_tickers` / `load_excluded_tickers`:** Materializes `LOCAL_DATA_DIR / "excluded_non_equity_tickers.txt"` from `GLOBAL_DATA_DIR/*_df_finviz_stocks_etfs.parquet` (`Exchange Traded Fund`, `Closed-End Fund - Debt`) + `EXTRA_NON_EQUITY_TICKERS` + `CASH`, `config.benchmark`, `config.calendar_ticker`.
   - **`UniverseScreener.filter_universe`:** Excludes `self.excluded_tickers` prior to liquidity quantile gating.
   - **`CheckpointAlphaCache.build`:** `alpha_cache_41d_2015.parquet` ($K=12$ features: `Mom(12-1m)`, `Sharpe(TRP)`, `Mom(21d)`, `IR(63d)`, `-RSI`, `-dd_21`, `TrendQuality(63d)`, `-SemiDev_63`, `-ATRP`, `Mom(63d)`, `Mom(126d)`, `Residual Low-Vol(63d)`).
4. **`core/oracle.py` (Hermetic Group Sleeve Oracle):**
   - **`VectorizedGroupSleeveOracle`:** NumPy matrix evaluation of $G$ candidate action vectors across forward holding period $H$. Fails hard with `KeyError` if `beta_matrix` is attached and decision date $T$ is missing. Neutralizes realized `cand_beta` for Jensen's Residual Alpha, penalizes `basket_beta` via `QuantUtils.calculate_beta_corridor_penalty`, and substitutes `bm_rets_arr` cleanly via finite-count masking when all sleeve tickers are `NaN`.
5. **`core/accounting.py` (MTM Accounting Engine):**
   - **`MTMPortfolioEngine`:** Stateful FIFO sleeve tracking over holding horizon $H$. Gated on `has_active_holdings = any(len(s) > 0 for s in self.active_sleeves)` (`w_active = 0.0`, `w_benchmark = equity_exposure` on Day 0 / empty sleeves). Active sleeve evaluation passes `fallback_ret=bm_daily_simple_ret` to match `VectorizedGroupSleeveOracle` on all-NaN sleeves while preserving `calculate_sleeve_simple_ret([], ...) == 0.0` default.
6. **`rl_discovery/agent.py` (Continuous Actor Trunk):**
   - **`AbsoluteZeroAgent`:** Actor-only policy network (`obs_dim = 46`, `action_dim = 16`). Zero critic parameters. Boundary-Accessible Rescaled Projection ($1.05 \cdot \tanh$ clamped to $[-1.0, 1.0]$). Exact Tobit Censored Gaussian Log-Likelihood (`eps = 1e-4`).
7. **`rl_discovery/adapter.py` (Observation Scaling & Stratified Vector Envs):**
   - **`ObservationScaler` & `sync_vector_env_scalers`:** Tracks unsynchronized per-epoch deltas (`_delta_mean`, `_delta_var`, `_delta_count`) alongside global Welford `(mean, var, count)`, merging all `num_envs` workers in `float64` via Chan's parallel formula (`ObservationScaler.merge_worker_scalers`) without double-counting warm-start priors and broadcasting back every epoch (`P1-004` closed).
8. **`rl_discovery/trainer.py` (Quant-GRPO Optimizer):**
   - **`GRPOTrainer`:** Clipped surrogate objective + per-action-dimension normalized `approx_kl` (`target_kl = 0.025`) and `ref_kl` (`dist_kl.kl_divergence(curr_dist, ref_dist).mean()`), eliminating the `16×` action-dimension scaling bias (`P1-003` closed).
9. **`rl_discovery/validator.py` (Validation & Split Invariant Engine):**
   - **`AgentEvaluator`:** Deterministic MTM OOS evaluator with frozen `ObservationScaler` (`is_training = False`).
   - **`build_purged_oos_val_split` & `evaluate_purged_val_blocks`:** Constructs `(H+1)`-day embargoed multi-regime OOS validation blocks (`4 × 54d` in Chunk 0 + `50d` per expanding chunk `1..4`) and aggregates block-level returns without scalar leakage. Under `val_fitness_mode = "beta_neutral"`, computes feasible `Gross <= 1.0` hedged return `(port_arr - val_beta * bm_arr) / max(1.0, val_beta)` minus daily `QuantUtils.calculate_beta_corridor_penalty` (`P1-001` closed), exposing `val_beta_penalty`.
   - **`assert_chunk_split_invariants`:** Runtime anti-leakage guard enforcing strict pairwise disjointness and `>= H + 1` embargo across `train`, `val`, and `deploy` calendars.
10. **`run_walk_forward.py` (Parallel Sub-Batch Runner):**
    - Supports parallel execution via `--sub-batch [a|b]`, `--max-chunk` (default `DEV_OOS_MAX_CHUNK = 2`, sealing Chunks `3–4` and guarding `canonical_anchors/`), `--beta-penalty-lambda`, `--factor-beta-ortho-mode`, `--val-fitness-mode`, `--mini-batch-size`, and `--rank-max-offset-percentile` overrides with isolated checkpoint namespaces (`walk_forward_gen{gen}_sub_a` seeds `42, 101, 777`; `_sub_b` seeds `26, 115, 655`).
    - Syncs all worker `ObservationScaler` deltas every epoch via `sync_vector_env_scalers` before purged validation and checkpointing (`P1-004` closed).
    - Computes and serializes Dev-OOS (`<= 2025-03-24`) `learning_health` (`evaluate_frozen_c0_counterfactual` + `compute_learning_health_summary`) into `run_metadata.json`.
    - Evaluates the fixed 5 institutional scorecard gates (`std <= 0.150`, `IR >= 0.500`, `Max DD >= -25.0%`, `Beta in [0.900, 1.250]`, `DivRatio >= 1.050`). Uses `CHUNK_SPECS[0]["min_epochs"] = 90` (Gen 53+), purged multi-regime OOS validation (Gen 54+), `mini_batch_size = 256`, and baseline `CHUNK_SPECS[1..4]` (`lr = 2.0e-5`, `kl_ref_coef = 0.05`) for the Gen 59 Reset Control (any Chunk `1–4` LR/KL tuning deferred to an isolated post-Gen 59 experiment).
11. **`rl_discovery/consolidation.py` & `02c_consolidate_gen_v4.ipynb` (Master Ensemble Consolidation):**
    - Authoritative CLI/module (`python -m rl_discovery.consolidation --generations 59 60`) with a 2-cell thin notebook wrapper (`02c_consolidate_gen_v4.ipynb`). Dynamically resolves `chunk_ids`, `dev_oos_firewall`, and merged sub-batch `frozen_c0_data` via `run_walk_forward.merge_frozen_c0_per_seed`, prioritizes fresh `_sub_a`/`_sub_b` checkpoints, skips `canonical_anchors/` overwrite when `not is_full_horizon`, aligns head-to-head comparisons to the exact overlapping calendar via `diagnostics.slice_and_rebase_blotter`, delegates gate scoring to `run_walk_forward.compute_institutional_scorecard`, and prints both the 5-Gate Institutional Scorecard and 5-Metric Learning-Health Scorecard.
12. **`rl_discovery/diagnostics.py` (Consolidated Quant-GRPO Diagnostic Cockpit):**
    - Single source of truth for Dev-OOS (`<= 2025-03-24`) generation audits, reusing `run_walk_forward` metrics/helpers and `_sub_a`/`_sub_b` checkpoint priority.
    - Exposes `report_generation(gens, baseline_gen, dev_oos_only=True)`, `report_learning_health(gen, baseline_gen, dev_oos_only=True)`, `plot_training_dynamics(gen, chunks)`, `report_behavior_and_risk(gen, include_ivol=False)`, and `run_counterfactual(gen, variants)` (`CounterfactualVariant`, `ZeroOffsetAgent`, safe `try/finally` `SelectionLogic.apply_action` patching, lazy `_MARKET_CACHE`).
    - Diagnostic probes in `_Diagnostic.ipynb` (single top cell with `%autoreload 2`) should call `rl_discovery.diagnostics` instead of duplicating loaders, metric loops, or plot boilerplate.

---

## 3. Active Verification Invariants & Determinism Protocols

1. **Strict Intra-Machine Thread Locking Protocol:**
   ```python
   os.environ["OMP_NUM_THREADS"] = "1"
   os.environ["MKL_NUM_THREADS"] = "1"
   os.environ["OPENBLAS_NUM_THREADS"] = "1"
   os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
   os.environ["NUMEXPR_NUM_THREADS"] = "1"
   os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
   torch.set_num_threads(1)
   ```
2. **Hardware & Runtime Parity Invariant:**
   - Bit-level determinism holds under identical CPU vendor/model, GPU/CPU device, and PyTorch build (`GenuineIntel`, `PyTorch 2.14.1+cpu`).
3. **Compound Wealth & Blending Invariants:**
   - Strict geometric compounding: $V(T) = \prod_{t=1}^T (1 + r_t^{\text{net}})$.
   - Wealth Ratio: $V_{\alpha}(T) = V_p(T) / V_{\text{bm}}(T)$.
4. **True Out-of-Sample Integrity Firewall (Gen 59+ Mandate):**
   - **Dev-OOS (`Chunks 0–2`: `2022-03-25 -> 2025-03-24`):** Enforced by default `--max-chunk 2`. All diagnostic probes, counterfactuals, and failure analyses filter strictly to `date <= 2025-03-24`.
   - **Sealed Lockbox (`Chunks 3–4`: `2025-03-25 -> 2026-09-25`+):** Blinded during research/probing; unsealed only in single-shot confirmatory runs (`--max-chunk 4`).

---

## 4. Test Suite Map & Status

| Test Suite | Status | Focus / Invariant Tested |
| :--- | :--- | :--- |
| `tests/test_alpha_cache.py` | **PASSING** | `AlphaCache` ensemble/vision, `UniverseScreener` ETF/`CASH`/benchmark exclusion, fail-hard missing manifest guard. |
| `tests/test_grpo_oracle.py` | **PASSING** | Exact parity with `MTMPortfolioEngine` (incl. `P2-002` all-NaN fallback parity), linear-hinge factor barrier, zero-sum advantage, `basket_beta` invariance. |
| `tests/test_jensen_alpha_independent.py` | **PASSING** | Rolling OLS beta parity, clamping, zero-lookahead tripwire, fail-hard `KeyError` on missing beta date, barrier tournament flip. |
| `tests/test_walk_forward.py` | **PASSING** | Buffer batch allocation, analytical KL divergence anchoring, stratified mini-batch replay, `P0-001` `--max-chunk 2` firewall, Dev-OOS Learning-Health filtering, `P1-001` corridor-penalty & no-free-leverage validation invariants. |
| `tests/test_rl_adapter.py` | **PASSING** | Observation adapter integrity, Gymnasium wrapper compliance, `P1-004` parallel Chan/Welford worker scaler merge parity & prior non-double-counting. |
| `tests/test_grpo_trainer.py` | **PASSING** | Critic-free GRPO updates, zero-gradient on zero advantages, target KL early stopping, `P1-003` per-dim KL dimension invariance, E2E oracle-trainer loop. |
| `tests/test_determinism.py` | **PASSING** | Chunk 0 isolated bit-level determinism probe (SHA-256 and IEEE 754 `atol = 0.0`). |
| `tests/test_accounting_provenance.py` | **PASSING** | Compounding curves, slippage deduction, net equity accounting. |
| `tests/test_scoring_provenance.py` | **PASSING** | Factor normalization ($Z \in [-4, 4]$) and `SelectionLogic.apply_action`. |
| `tests/test_verify_oos_returns.py` | **PASSING** | OOS blotter reconciliation; active tilt floor audit ($0.20$). |
| `tests/test_blotter_invariants.py` | **PASSING** | Gross exposure = 1.0, geometric alpha ratios, cash = 0.0. |
| `tests/test_core_satellite_engine.py`, `tests/test_rl_metrics.py` | **PASSING** | Step-0 `P2-001` assertion (`weight_active = 0.0, weight_benchmark = 1.0`) and engine allocation invariants. |
| `tests/test_system_invariants.py` | **PASSING** | Cross-split disjointness & `(H+1)` embargo across Chunks 0..4, `ObservationScaler` eval immutability, dead critic/PPO/`RLOracle`/`val_window` eradication, zero-lookahead `beta_matrix` & `T+1` forward-return parity. |
| `tests/test_diagnostics.py` | **PASSING** | `rl_discovery.diagnostics` sub-batch priority, Dev-OOS firewall & equity rebasing, exact date alignment & BM mismatch fail-hard, learning health/epoch plots, `SelectionLogic` hook `try/finally` restoration. |
| `tests/test_consolidation.py` | **PASSING** | `rl_discovery.consolidation` sub-batch checkpoint priority, Dev-OOS `canonical_anchors` firewall, cache/config parity fail-hard, aligned comparison. |

---

## 5. Empirical Ledger: Generation History

### Generation 40–53 (Historical Runs)
- **Gen 40–42:** Heterogeneous/Intel exploratory baselines (superseded by Gen 999).
- **Gen 43 ($\lambda_\beta=0.020$ on `cand_beta`):** Return `+66.00%`, IR `-0.426`, Beta `1.031`. **REFUTED** (benchmark hugging).
- **Gen 999 (Pre-clean ETF-included control, $\lambda_\beta=0.0$):** Return `+192.06%`, Sharpe `1.007`, IR `0.899`, MDD `-23.30%`, Beta `1.407`, $\sigma_{\text{Sharpe}}=0.151$.
- **Gen 44–46 (Old cache barrier sweeps):** `REFUTED` / `INCONCLUSIVE`.
- **Gen 47–51 (Clean 962-equity universe, `ortho="none"`):** Gen 48 (`beta_clip_max=5.0`, $\lambda_\beta=0.0005$) hit Sharpe `0.984`, IR `0.815`, MDD `-25.26%`, Beta `1.362` (3/5 gates). Gen 49 (`structural_beta_budget`), Gen 50 (`offset_pct=0.10`), Gen 51 (`power=2.0`) all **REFUTED**.
- **Gen 52–53 (`ortho="log"`):** Gen 52 (`val_window=252`) hit `σ_Sharpe=0.235`; Gen 53 (`val_window=756`) hit Sharpe `1.121`, IR `0.993`, MDD `-27.77%`, Beta `1.332` (**INCONCLUSIVE**, 2/5 gates).

### Generation 54 & Generation 55 (Purged Multi-Regime OOS `cal_val` — Retired Baseline)
- **Config:** `purged_oos_multiregime` (`4 × 54d` in C0 + `50d` per chunk `1..4`), `min_epochs=90`, `factor_beta_ortho_mode="log"`, `beta_clip_max=5.0`, `beta_penalty_lambda=0.0005`, `rank_max_offset_percentile=1.0`, `mini_batch_size=256`, `kl_ref_coef=0.05`.
- **Master Blend (Full 1,120d incl. Lockbox Chunks `3–4`):** Return **+122.35%** (`SPY +75.37%`, +46.99% Exc), Sharpe **0.849**, IR **0.511**, MDD **-24.42%**, Beta **1.233**, DivRatio **1.1178**, $\sigma_{\text{Sharpe}} = 0.144$ (`5/5` gates).
- **Aligned Dev-OOS (`Chunks 0–2`, `745d`: `2022-03-25 -> 2025-03-20`):** Return **+41.89%** (`SPY +29.68%`, +12.21% Exc), Sharpe **0.585**, IR **0.331** (`FAIL`), MDD **-24.42%**, Beta **1.273** (`FAIL`), DivRatio **1.1062**, $\sigma_{\text{Sharpe}} = 0.151$ (`FAIL`) $\to$ **`2/5` gates (`REFUTED` on Dev-OOS; `5/5` relied on Lockbox Chunks `3–4`)**. Per-chunk IR: `C0 +0.200`, `C1 +0.457` (`Beta 1.442`), `C2 +0.471`.
- **Phase 1 Dev-OOS Probe Findings:**
  1. `max |w_gen55 - w_gen54| = 0.000e+00` across `18/18` Dev checkpoints (`P1-001`: both chose identical high-`ValBeta` champions up to `1.471` in C0 and `1.629` in C1–C2 with `ValResE` up to `+110.87%`, whereas low-beta C0 `s26` `1.068` hit Frozen-C0 `IR = +0.961`).
  2. `actor_logstd` had **0/16 dims pinned** (`[-0.541, -0.464]` across `18/18` checkpoints), refuting `P1-002` wall saturation.
  3. Chunks `1–2` `ParamCosDrift(C0->C2) = 1.55e-5 .. 3.40e-5`, `ActCosDrift = 0.0038 .. 0.0099`, `RelL2(C0->C2) = 0.702%`.
  4. `ScalerCnt` (`8901, 10836, 9546`) confirmed only `1/8` workers (`rank 0`, pre-cutoff only) saved (`P1-004`).

### Generation 56–58 (Refuted Sweeps)
- **Gen 56 (`mini_batch_size=64`):** Return `+102.69%`, Sharpe `0.821`, IR `0.405`, MDD `-25.52%`, Beta `1.165`, $\sigma_{\text{Sharpe}}=0.179$. **REFUTED (2/5 gates).**
- **Gen 57 (`kl_ref_coef=0.01`):** Return `+118.18%`, Sharpe `0.830`, IR `0.482`, MDD `-24.42%`, Beta `1.240`, $\sigma_{\text{Sharpe}}=0.154$. **REFUTED (3/5 gates).**
- **Gen 58 (`rank_max_offset_percentile=0.0`):** Return `+100.38%`, Sharpe `0.566`, IR `0.327`, MDD `-50.27%`, Beta `1.769`, $\sigma_{\text{Sharpe}}=0.177$. **REFUTED (0/5 gates)** (crowding into distressed high-vol crash reversal `ActiveRetCorr=0.9171`, `Jaccard=0.5296`; exposed `D0-001` survivorship bias).

### Generation 59 (Dev-OOS Reset Control, `max_chunk=2`, `745d`: `2022-03-25 -> 2025-03-20`)
- **Config:** Wave B bug fixes (`P1-001` feasible `val_beta` + corridor penalty, `P1-003` per-dim KL normalization, `P1-004` 8-worker Chan scaler sync) with baseline `CHUNK_SPECS[1..4]` (`lr=2.0e-5`, `kl_ref_coef=0.05`). Lockbox (`Chunks 3–4`) sealed.
- **Aligned 745d Dev-OOS Result vs. Gen 55 Control:** Return **+39.06%** (`SPY +29.68%`, +9.38% Exc, `-2.84%`), Sharpe **0.578** (`-0.008`), IR **0.287** (`-0.044`, `FAIL`), MDD **-21.76%** (`+2.66%`, `PASS`), Beta **1.213** (`-0.060`, `PASS`), DivRatio **1.1022** (`PASS`), $\sigma_{\text{Sharpe}} = 0.174$ (`+0.023`, `FAIL`).
- **Verdict:** **`REFUTED` on 5/5 Institutional Gates (`3/5` gates); Validated Engineering Reset Control (`+1` gate over Gen 55 Dev-OOS `2/5`).**
- **Per-Chunk & Epoch-Trajectory Audit (`<= 2025-03-24`):**
  1. **Wave B Fixes Confirmed:** `ScalerCnt` `8×` (`90,816 -> 114,552`), `ValBeta` compressed (`1.47/1.63 -> 1.26/1.35`), C0 bear-market (`SPY -11.68%`) **`IR = +0.554`** (`+0.354` over Gen 55 `+0.200`, `MDD -21.76%`).
  2. **Chunk 0 Regime-Overfitting Inversion:** Training `avg_reward` climbs smoothly (`-0.0002 -> +0.0012` at Ep 90), yet `DeployIR` correlates **`-0.600`** with `ArgmaxFit`, `MeanFit_51_90`, and `Last5Fit` (`+0.714` with `Last5ValBeta`): `s655` overfit `2017–2021` val blocks (`Last5Fit=1.055`, lowest entropy `14.64`, `DeployIR=+0.044`) while `s777`/`s101` kept higher entropy (`14.68`/`14.76`) and won (`+0.663`/`+0.269`).
  3. **Chunks 1–2 Destructive Adaptation (`Frozen-C0 ΔIR_adapt = -0.121`):** Per-chunk IR fell (`C1 -0.110`, `C2 +0.225`); `Frozen-C0` (`+0.168`) beat `WF` (`+0.048`) on `4/6` seeds (`RelL2(C0->C2) = 0.555%`, `ParamCosDrift = 1.81e-5`, `Val-to-Deploy IR_r = 0.042`). Seeds that moved most (`s101 0.86%`, `s26 0.77%`, `s655 0.68%`) degraded worst (`-0.191`, `-0.079`, `-0.669`), while `s777` moved least (`0.20%`, `ep=1,1`) and held `+0.734`.
  4. **Root Cause in `validator.py` + `run_walk_forward.py`:** `build_purged_oos_val_split` scores Chunk 1 validation **`81%` on pre-2022 blocks (`216d` C0 vs `50d` C1)** while `rank >= 4` workers train `50%` on `2022+` data; the validator penalizes `2022+` adaptation (`s777`/`s42` peak at `ep=1..2` with `warmup=0`) and rewards `s655` (`ep=14`) for drifting back to `2017–2021` (`approx_kl <= 1.5e-4 -> 0`).

### Queued for Generation 60 (`val_recency_c0_blocks = 1`, Dev-OOS `--max-chunk 2`)
- **Isolated Hypothesis:** In `Chunks 1–4`, score purged validation using `val_recency_c0_blocks = 1` (latest `1` Chunk-0 anchor block `54d` + all post-C0 expansion blocks: `48%` post-2022 in C1, `65%` in C2) while keeping Chunk 0, `lr`, `kl_ref_coef`, and `mini_batch_size=256` identical to Gen 59.
- **Pre-Flight Gates vs. Gen 59 Dev-OOS:** `Frozen-C0 ΔIR_adapt > 0.0` (from `-0.121`), `Chunks 1–2` Blend `IR > +0.048`, `Val-to-Deploy IR_r > 0.042`, `Beta in [0.90, 1.25]`.

---

## 6. Quantitative Logic & Red-Flag Audit Checklist

1. **T+1 Execution & Forward-Return Alignment:** `simple_ret_matrix.loc[T]` MUST equal `(P_{T+1}/P_T) - 1`; `VectorizedGroupSleeveOracle` MUST evaluate `[T+1 .. T+H]`; `beta_matrix.loc[T]` MUST depend strictly on closes `<= T`.
2. **Purge & Embargo Disjointness:** Every chunk MUST pass `assert_chunk_split_invariants` (`train`, `val`, `deploy` pairwise disjoint; `>= H + 1` embargo; `train_max + H < deploy_start`).
3. **Dev-OOS vs. Lockbox Firewall:** Default `--max-chunk 2`; probes and counterfactuals MUST filter strictly to `date <= 2025-03-24`; `Chunks 3–4` remain sealed until single-shot confirmation.
4. **Scaler Immutability:** `ObservationScaler.mean/var/count` MUST remain frozen (`is_training=False`) in `evaluate_purged_val_blocks` and `make_eval_env`.
5. **Critic & Legacy PPO Eradication:** Zero `V(s)`, `get_value`, `GAE`, `RLOracle`, or dead config fields.
6. **Single-Hypothesis Isolation:** Maximum 1 isolated variable per generation; freeze runs and probe checkpoints/blotters on gate regressions.
7. **2-File Governance & Full Audit Trail (`BUG_LEDGER.md`):** Track verified defects by severity (`P0/P1/P2/D0`). Never erase closed/refuted rows. Any `OPEN`/`VERIFIED` `P0`/`P1` bug freezes new alpha runs until `CLOSED` with `pytest` coverage.
8. **Mandatory 5-Metric Learning & Adaptability Scorecard (Dev-OOS `<= 2025-03-24`):** Frozen-C0 `ΔIR_adapt` + `ParamCosDrift`, `std_t(A_t)`, `Unpinned actor_logstd %` + `tournament_return_std`, Val-to-Deploy `|ΔBeta|` + `IR_deploy / IR_val`, Pairwise `ActiveRetCorr` + `Jaccard`.
9. **4 Anomaly Tripwires:** Halt training and probe before proposing Gen $N+1$ on (a) cross-config identity, (b) boundary saturation, (c) plasticity collapse (`drift ≈ 0` or `ActiveRetCorr > 0.85`), or (d) Val-to-OOS inversion.
