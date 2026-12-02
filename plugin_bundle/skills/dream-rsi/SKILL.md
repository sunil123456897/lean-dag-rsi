---
name: dream-rsi
description: Lean-DAG-RSI v9 Universal Idea Arena & legacy SLEEP-DAG-RSI v8 discovery engine for budgeted code, algorithm, ML, trading, and math optimization. Use when screening orthogonal ideas or iterating against a deterministic numeric evaluator: scaffolds a compact ~30-line ArenaSpec (L0/L1/L2), screens directions at ~47% lower compute via CRN Batch-Racing + exact 0%-FNR min/max Branch-and-Bound, adapts operators with a per-arm discounted Bandit (Zero-Harm), outputs a 3-Axis Decision Brief, and seals held-out evaluation behind BlindVaultGuard.
---

# Dream-RSI (`Lean-DAG-RSI v9` Universal Idea Arena + Legacy v8)

Scripts live at `~/.gemini/config/plugins/autonomous-research/skills/dream-rsi/scripts/` (`DREAM_SCRIPTS`).
Recorded trees and `_arena_brief.json` / `_skill_state.json` persist at `$DREAM_RSI_POOL` or `~/.gemini/antigravity/dream_rsi_pool`.

## 0. Mandatory Gate & Closing Proof

Before writing candidate code, state two facts explicitly:
1. **Metric & Evaluator:** Exact scalar measured per attempt, its units, aggregation (`mean`, `min`, `max`, `sharpe`), and `maximize=True|False`. If quality is subjective with no executable score, stop — this skill does not apply.
2. **Orthogonal Directions:** What distinct mechanisms separate the initial directions in `ArenaSpec.directions`.

**Closing proof (mandatory before claiming completion):** Run and paste verbatim:
```bash
python "$DREAM_SCRIPTS/dreamrsi.py" trees --task <your-task>
```
No recorded tree means the skill was not executed.

---

## 1. Recommended Workflow: `Arena v9` (3-Level Progressive Template)

### Step 1: Scaffold the Compact ~30-Line Arena Template
```bash
python "$DREAM_SCRIPTS/dreamrsi.py" arena --scaffold --dir <project_dir> --task <task_name>
```
Fill `ArenaSpec` progressively — start at **L0**, unlock **L1/L2** only when needed:
- **L0 (Required, ~10 lines):** wire `baseline`, `directions` (3–8 genuinely orthogonal ideas), `evaluate_slice(cand, idxs)` (returning one real float per bucket index, zero recompute across slices) and `n_buckets` (or `evaluate_full` for `n_buckets=1`), plus `aggregation` (`mean|min|max|sharpe`), `maximize`, and optional `bucket_labels` for readable diagnostics.
  - `Racer` runs rotated stratified **CRN Batch-Racing** (`~47%` compute saved at `~89%` Top-1 across 5 real domains), **Exact Branch-and-Bound** for unanchored `min`/`max` (`100%` Top-1, `0%-FNR`), and **Complementarity-Aware L0 Donor Preservation** (when L1 `crossover` is enabled on `mean`/`sharpe`, preserves Top-1 + strongest anti-garbage complementary donor).
- **L1 (Optional, +5 lines):** add `mutate(state, rng)` (or `param_bounds`) and optional `crossover(trace_u, trace_v)` / `restart(rng)`.
  - `OperatorBandit` (per-arm discounted Thompson Sampling over `mutate / crossover / explore`) routes EVERY operator — including `crossover` — through `Racer`, guaranteeing **Zero-Harm** (`0/30` proven losses across 6 baselines $\times$ 5 domains) while automatically concentrating budget on productive operators.
- **L2 (Optional, +3 lines):** add `blind_vault_eval` (`BlindVaultGuard`, `max_calls=1`, flags `OVERFIT_RISK` on OOS collapse; logs persistent `vault_audit` when `cache_dir` is active) and `exact_verify` (exact rational/integer check without trusting `float64`).
- **Battle-Ready Runtime (`v9.1`, `cache.py`):** pass `cache_dir` (and optional `cache_version`) to `Arena(...)` for single-writer SQLite WAL Replay-via-Cache resume, and `max_workers` / `executor="thread"|"process"` to `.run(...)` for bit-for-bit deterministic parallel bucket/batch evaluation.
- **Cross-Domain Memory Bank & Trap Graveyard (`v9.2`, opt-in `memory_bank.py`):** pass `memory_dir=default_pool_dir()` (or CLI `--memory`) for strictly read-only post-run lookup (`<=1` structural trap + `<=1` cross-domain mechanism matched by 7 deterministic symptoms, zero numeric impact on `Arena`). Manage verified cards across chats via `dreamrsi.py memory {seed|list|query|add|outcome}`; cards auto-quarantine after 3 consecutive transfer failures on distinct domains.

### Step 2: Run the Zero-LLM Arena & Read the 3-Axis Decision Brief + Diagnostic Bridge
Run `Arena(spec, seed=42, pool_dir=..., cache_dir=...).run(budget=24.0, max_workers=4)` and inspect `format_brief(report)` (strictly ASCII, Windows-safe):
1. **Axis 1 — Proven Quality:** real score, `delta_vs_baseline`, paired generalization **95% CI** (without FPC), and `2*sigma_noise` gate (`noise_probes >= 2` bypasses disk cache on stochastic evaluators).
2. **Axis 2 — Observed Growth Velocity:** `CLIMBING` vs `PLATEAU` (or `UNPROBED_L0` in L0-only screening) — never synthetic `cf_` extrapolation!
3. **Axis 3 — Complementarity Matrix & Diagnostic Bridge (`report["diagnostics"]`):** champion worst/regression buckets, exact donor-vs-champion bucket wins (`top_donors` with `bucket_labels`), and hard-first `dead_buckets` where no direction beat baseline.
- **Actionable Tags:** `WINNER`, `HIGH_POTENTIAL`, `COMPLEMENTARY`, `OVERFIT_RISK`, `NOISE_DEAD`, `CONTENDER`.

### Step 3: Next-Round LLM Synthesis (Outer Loop)
Read ONLY the compact 3-Axis Decision Brief (not raw logs):
- Drop `NOISE_DEAD` directions; investigate `OVERFIT_RISK` before trusting Dev gains.
- If a runner-up is `COMPLEMENTARY`, author a clean hybrid or routing predicate (or use `AstCodeSplicer` for pure Python functions).
- Re-run the Arena on Round `N+1` with sharpened directions; persist via `pool_dir` so `dreamrsi.py trees --task <task_name>` proves execution.

---

## 2. Legacy `v8` Tools (Use Only When Specifically Needed)

Legacy `TaskCartridge` / `SLEEP-DAG-RSI v8` tools remain intact for backward compatibility and specialized cases:
- **Pure-Python AST Splicing & `SKILL.state`:** `python "$DREAM_SCRIPTS/dreamrsi.py" scaffold --dir <dir> --task <name> --mode <code|ml|trading|math>` and `dreamrsi.py state|ideate --task <name>`.
- **Zero-Cheat Offline Tree Replay:** ALWAYS pass `strict_real_only=True` (with real `crossover_resolver` if testing crossover) to `engine.replay` / `select_policy`. Never use legacy `strict_real_only=False` (`cf_` / `projected_score`) for comparative benchmarking.
- **Dead-Bucket Prompt Scaffolding:** `BackwardSubGoalDecomposer` is useful for generating relaxed subproblem specs for LLM prompts, NOT as a numeric optimizer over direct continuous margins.
- **Epistatic Pruning & Spectral Lifting:** `prune_epistatic_gauss_newton`, `evaluate_flat_plateau`, and `SpectralFrameLifter` live in `spectral.py` (see API reference below).

---

## 3. Disclosed Domain References (Read on Demand Only)

Load the matching reference file **only** when your task enters that domain:
- **Extremal Geometry, Packing, Step Convolutions ($C_1, C_2, \Phi_3$) & Formal `Lean 4` Proofs:** [`references/extremal-math-kkt.md`](references/extremal-math-kkt.md)
- **Financial & Sequential Time-Series (`BTCUSDT`, OTC, Purged Walk-Forward):** [`references/timeseries-trading.md`](references/timeseries-trading.md)
- **Arena `v9` & Legacy `v8` API Signatures (`racing.py`, `arena.py`, `engine.py`, `cartridge.py`):** [`references/engine-v8-api.md`](references/engine-v8-api.md)
- **Online Neural Network Adaptation (`Wake -> NREM -> REM`):** activate companion skill **`neural-sleep`**.

## 4. Engine Self-Verification
After any modification to `scripts/`, run:
```bash
python "$DREAM_SCRIPTS/_selftest.py"   # Suites 1-25h, must print "RESULT: all checks passed"
```
