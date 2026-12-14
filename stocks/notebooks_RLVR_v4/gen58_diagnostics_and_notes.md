# Gen 57 Diagnostics & Gen 58 Pre-Flight Notes

A structured summary of our Q&A covering the heteroskedasticity counterfactuals, the `DropTop` probe breakthrough, and the exact configuration edits for **Gen 58**.

---

## 1. Heteroskedasticity Counterfactual Analysis (Plain English)

### The Core Story
* **The Problem (Buying "Lottery-Ticket" Stocks):** When the AI ranks stocks using its 12 signals, the most extreme scores belong to wild, erratic stocks (e.g., crypto-related or meme stocks). While the AI neutralizes market sensitivity (**Beta**), it does not neutralize a stock's *individual* wildness (**IVOL**), leading to a hyper-volatile portfolio (`PortIVol` ~49%) and painful drawdowns.
* **Why the 3 Quick Fixes Failed:**
  * `beta_decile` *(Grouping by market sensitivity)*: Insufficient. Even low/mid-beta buckets still contain ~50% high-IVOL stocks (`PortIVol = 46.4%–49.0%`).
  * `beta_decile_ivol_deflate` *(Dividing scores by IVOL)*: Warped factor geometry, compressing negative high-IVOL scores above mediocre low-IVOL scores (`IR = -0.625 / -1.353`).
  * `ivol_decile` *(Grouping by individual wildness)*: Cured risk (`PortIVol = 33.9%–36.9%`, `Beta = 1.07–1.08`, `MDD = -20.68%`), **but broke un-retrained weights (`IR ~ 0`)** because 3 of the 12 signals (`ResLV63`, `NegATRP`, `NegSemi`) measure volatility directly (`r = -0.74` to `-0.85` with `logIVol`), turning them into within-decile noise.
* **The Big Question Before Gen 58:** Instead of distorting Z-score geometry across all stocks, keep `log(Beta)`-orthogonalized Z-scoring intact and test excluding the top 15%–35% highest-`IVol_63` stocks at `RealOff` vs. `Off=0`.

### Technical Glossary (Part 1)
* **Heteroskedasticity:** Unequal spread/variance across groups (calm utilities move ±1%/day vs. biotech/crypto moving ±15%/day).
* **Counterfactual / Frozen Checkpoint:** Testing a "what-if" rule on an already-trained model (`Gen 55`) without spending 4 hours retraining it.
* **Beta (`beta_41`):** Sensitivity to the overall stock market over 41 trading days (`1.0` = moves in lockstep with S&P 500).
* **IVOL / `IVol_63` (Idiosyncratic Volatility):** Company-specific price wildness independent of the market over 63 trading days (~3 months). `PortIVol` is portfolio-level IVOL.
* **Z-Score / Decile:** Z-score measures standard deviations from the mean (`0` = average); a decile splits stocks into 10 equal buckets.
* **Log(Beta)-Orthogonalized:** Linearly projecting features off `log(beta)` so stock rankings do not trivially load on market Beta.
* **IR (Information Ratio):** Skill-adjusted excess return (excess return divided by tracking error; `>= 0.55` is strong).
* **MDD (Maximum Drawdown):** Worst peak-to-trough percentage drop.
* **AlphaCache Features (`ResLV63`, `NegATRP`, `NegSemi`):** Precomputed low-volatility, narrow-range, and low-downside-risk signals.
* **`RealOff` vs. `Off=0` (Offset):** `Off=0` starts buying at rank `#1`; `RealOff` skips down to an interior starting rank (e.g., `#300`) to avoid the volatile top tail.

---

## 2. The `DropTop` Probe Breakthrough & Gen 58 Strategy

### Key Findings
1. **Banning wild stocks killed profits (`Pivot 2` Refuted):** Dropping the top 15%–35% `IVol_63` names collapsed Blend IR from `+0.587` down to `-0.838 .. -1.273`. Cross-sectional alpha *requires* high-dispersion stocks; low-volatility baskets structurally lag SPY after slippage.
2. **Buying from Rank `#1` (`Off=0`) works every single year (`Pivot 1` Confirmed):** Keeping all stocks (`DropTop00%IVol | Off=0`) on Gen 55 frozen weights beat the baseline across every alpha and stability metric:
   * **Blend Sharpe:** `0.849` $	o$ `0.862`
   * **Blend IR:** `+0.511` $	o$ `+0.587`
   * **Total Excess:** `+46.99%` $	o$ `+60.08%`
   * **DivRatio:** `1.1178` $	o$ `1.1699`
   * **Yearly Attribution:** Positive excess return and IR in **all 5 years (2022–2026)**, including 2024.
   * **0.5% Noise Stability (`Jaccard`):** Jumped from `0.761–0.886` $	o$ `0.973–0.986`.
3. **The Gen 58 Plan & Gen 59 Contingency:**
   * Isolate **one single structural variable** in Gen 58: lock `rank_max_offset_percentile = 0.0` (while restoring `kl_ref_coef = 0.05` from Gen 55).
   * If Gen 58 achieves high IR (`>= 0.55`) and stability (`std(Sharpe) <= 0.130`) but finishes with `Beta > 1.250`, **do not revert `Off=0`**—instead, tighten `active_tilt` in Gen 59 (`Beta = 1.0 + active_tilt * (basket_beta - 1.0)` scales risk linearly without altering stock selection).

### Technical Glossary (Part 2)
* **Yearly Attribution:** Performance breakdown by individual calendar year (2022–2026).
* **DivRatio / DivR (Diversification Ratio):** Measures portfolio diversification benefit (`1.1699` indicates strong multi-seed synergy).
* **Dispersion:** Cross-sectional spread of returns across individual equities.
* **Slippage Drag:** Real-world execution friction and transaction costs when trading.
* **Beta Drift:** Gradual upward creep in portfolio Beta across market regimes (e.g., 2025–2026).
* **"Beta Escape Hatch":** Sliding `offset` down to `#300–#450` to grab bland, lower-Beta stocks instead of optimizing `alpha_weights` at the top.
* **Jaccard Index (`Jaccard_0.5%Noise`):** Overlap ratio (`0` to `1`) of selected baskets after adding `0.5%` random noise (`0.978` = 97.8% identical picks).
* **Active Tilt (`w_active`):** Aggression multiplier on active bets vs. the benchmark index.
* **Jensen's Residual Alpha:** Excess return after subtracting Beta-driven market exposure.
* **Gauge Symmetry / Interior Rank-Boundary Fragility:** Equivalence of `(+w, 0)` and `(-w, N-W)` and high turnover caused by slicing inside the crowded Gaussian mode (`s ≈ 0`).
* **`kl_ref_coef`:** KL-divergence regularization weight anchoring policy updates to the reference policy.

---

## 3. Exact Gen 58 Configuration & Parameter Effects

### Change 1: `core/settings.py` (Line 402 in `TradingConfig`)
```python
# Before:
rank_max_offset_percentile: float = 1.0

# After:
rank_max_offset_percentile: float = 0.0
```
* **Selection Mechanics:** Selection **always starts at rank `#1` (`offset = 0`)**, and the number of stocks picked depends solely on `width` (`sorted_indices[0 : width]`).
* **Why `0.0` instead of `0.0001`:** In `max(0, int(962 * 0.0001) - width)`, `int(0.0962)` truncates to `0`, making `0.0001` identical to `0.0` at runtime while leaving `offset_ctrl` as a dead gradient parameter. Any larger nonzero value (e.g., `0.02` or `0.10`) re-opens the Beta escape hatch and rank-boundary turnover.

### Change 2: `run_walk_forward.py` (`CHUNK_SPECS[1..4]`, Lines 78, 93, 108, 123)
```python
# Before (Gen 57):
"kl_ref_coef": 0.01,

# After (Restored Gen 55 / Gen 58):
"kl_ref_coef": 0.05,
```
* **Effect:** Increases the KL penalty 5× in Chunks 1–4, curbing weight drift (`dW_rel`), improving cross-seed consistency (`std(Sharpe)`), and restoring the exact Gen 55 control baseline so `rank_max_offset_percentile = 0.0` is cleanly isolated.

### Ranking Orthogonalization Confirmation
* **Does Gen 58 still use `log(Beta)`-orthogonalized Z-scores?** **Yes.** `factor_beta_ortho_mode = "log"` remains completely unchanged; all 12 AlphaCache features are still standardized and projected off `log(beta_T)` before sorting.
