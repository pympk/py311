Continuing Quant-GRPO v4 Bug-Eradication & Learning-Health Hardening Reset from `AI_CONTEXT.md` and `BUG_LEDGER.md`.

### Current State
- **Phase 0 & Phase 1:** Completed on Gen 55 (`Chunks 0–2 <= 2025-03-24`). `P1-001`, `P1-003`, `P1-004` verified; `P1-002` wall-saturation refuted (`0/16` pinned; downgraded to `P2` hygiene).
- **Phase 2 (Wave A: `P0-001`, `P2-001`, `P2-002`, `P2-003`, Learning-Health Telemetry):** Code and test edits applied; `pytest` status: [PASTE `pytest -q` RESULT HERE, e.g. `278 passed`].

### Immediate Plan for This Session
1. **Close Wave A in `BUG_LEDGER.md`:** Transition `P0-001`, `P2-001`, `P2-002`, `P2-003` to `CLOSED` (retaining full resolution trail) once `pytest -q` is confirmed green.
2. **Execute Phase 3 (Wave B — Verified `P1` RL/Validator Fixes + `pytest` invariants):**
   - **`P1-001` (`rl_discovery/validator.py::evaluate_purged_val_blocks`):** Add continuous corridor hinge penalty (`[beta_corridor_low, beta_corridor_high]`) mirroring `core/oracle.py` (scaled appropriately to validation horizon) and eliminate infeasible ex-post OLS `val_beta` short-leverage credit under `Gross Exposure = 1.0`.
   - **`P1-004` (`rl_discovery/adapter.py` & `run_walk_forward.py`):** Implement parallel Chan/Welford `ObservationScaler` merge across all `num_envs` workers and broadcast unified scaler state back every epoch so post-cutoff (`rank >= 4`) statistics enter validation and deployment.
   - **`P1-003` (`rl_discovery/trainer.py` & `run_walk_forward.py`):** Fix `trainer.update_schedules(...)` call order (must precede `trainer.update(...)` so Epoch 1 uses scheduled `ent_coef`); normalize KL penalty / `target_kl` cleanly and recalibrate Chunk `1–4` `lr`/`kl_ref_coef` so `ParamCosDrift` and Frozen-C0 `ΔIR_adapt` become non-trivial.
   - **`P1-002` (`rl_discovery/agent.py`, `P2` Hygiene):** Optional smooth bounded `actor_logstd` parameterization + Tobit-consistent entropy check (consistent with `tests/test_rl_agent.py` & `tests/test_action_and_macro_parity.py`).
3. **Execute Phase 4 (Gen 59 Dev-OOS Reset Control):**
   - Run `run_walk_forward.py --generation 59 --max-chunk 2 --sub-batch a` and `--sub-batch b`, consolidate via `02c_consolidate_gen_v3.ipynb`, audit both 5 Portfolio Gates and 5 Learning-Health metrics on Dev-OOS (`<= 2025-03-24`), and update `AI_CONTEXT.md` before proposing Gen 60 alpha hypotheses.

Start by confirming `BUG_LEDGER.md` Wave A closures and designing the exact Wave B fixes for `P1-001`, `P1-004`, and `P1-003` against the uploaded files.