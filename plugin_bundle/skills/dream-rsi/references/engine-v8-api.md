# `engine.py` & `cartridge.py` (`SLEEP-DAG-RSI v8`) Quick API Reference

Disclosed technical reference for `dream-rsi`.

## 1. `cartridge.py` High-Level SDK
- `TaskCartridge(task_name, description, baseline_fn, verify_and_score, initial_branches, crossover_synthesizer=None, train_evaluator=None, base_source=None, entry_func=None, bucket_inputs=None, pointwise_slice_evaluator=None, blind_vault_evaluator=None, noise_probe_runs=1)`
- `BranchCandidate(id, branch, description, fn, parent_id="root", attempt=1, next_refinement=None, repair_candidate=None, tunable_params=None, tunable_bounds=None, param_names=None, param_factory=None, source_code=None, entry_func=None)`
- `AutoDreamRunner(cartridge, pool_dir=None).run() -> dict` (executes Rounds 1–4, persists tree + `_skill_state.json`, opens `BlindVaultGuard` at most once).
- `BlindVaultGuard(eval_fn, max_calls=1).evaluate_once(fn)` (raises `BlindVaultViolationError` on call #2).

## 2. `engine.py` Core v4–v8 Primitives
- **Selection & Replay:** `LeanDAGPortfolio(beta=0.6, gamma_dag=0.35, entropic_tau=4.0)`, `compute_max_tilted_objective(rewards, tau=4.0)`, `ideate_over_history(trees, problem)`.
- **Early Veto (`5%` Slice):** `WaldMicroSentinel(adv_frac=0.025, strat_frac=0.025, noise_regime="deterministic"|"stochastic").evaluate_gate(parent_node, child_node, parent_pointwise_scores, eval_slice_fn, is_crossover=False)`.
- **Dead-Bucket Stepping Stones:** `decompose_dead_buckets(trees, problem, ladder_fractions=(0.5, 0.25, 0.0))`.
- **Multi-Parent & AST Crossover:** `compute_hyper_crossover(tree, problem)`, `AstCodeSplicer().splice_parents(base_source, parent_sources, entry_func=..., bucket_inputs=..., parent_bucket_margins=...)`, `AstPolicySafetyGate.verify_source(code)`.
- **Parameter Pruning & Spectral Lifting:** `prune_tunable_params(...)`, `prune_epistatic_gauss_newton(eval_buckets_fn, theta_opt, bounds=...)`, `evaluate_flat_plateau(eval_fn, theta_opt, bounds=..., rel_jitter=0.05, n_directions=20)`, `SpectralFrameLifter().detect_and_lift(task_name, theta_anchor, g_mat, m_buckets, j_mat=...)` ($\mathcal{O}(M^2 d + M^3)$ dual Gram fast path when $M < d$).
- **Dual-Head Verification & Compact State:** `ActiveBoundarySynthesizer().synthesize_dual_head_verification(committee_fns, X_anchor, oracle_fn=...)`, `MutableSkillState(task).commit_cycle(tree, problem).to_dict()`.

## 3. Arena v9.2 Battle-Ready Core API (`racing.py` + `arena.py` + `cache.py` + `memory_bank.py`, stdlib + `numpy` only)
- **Dual-Mode Multi-Fidelity `Racer` (`racing.py`):**
  - `RaceConfig(n_buckets, aggregation="mean"|"min"|"max"|"sharpe", maximize=True, rungs=(), keep_final=1, keep_complementary=False, eta=2.0, alpha=0.05, tol=0.0, hard_ceiling=1e6, seed=0)`
  - `complementarity_metrics(u, v, config, anchor_is_u=False) -> dict` and `complementarity_score(leader, cand, indices, config) -> float` (anti-garbage `mean` downside ratio + unit-vol Markowitz `sharpe` blend/residual filter; `0.0` on exact extremal `min`/`max`)
  - `Racer(eval_slice, config).eval_full(candidate, cid="cand") -> EvalTrace`
  - `Racer.race_batch(candidates, incumbent=None, budget_left=None) -> RaceResult` (Mode A: rotated stratified CRN Successive Halving + zero-recompute cache + complementarity-aware L0 donor preservation + exact Branch-and-Bound unanchored L0 for extremal `min`/`max` + hard budget cap + optional duck-typed `eval_many` batch seam)
  - `Racer.screen_one(candidate, incumbent, budget_left=None) -> RaceResult` (Mode B: `K=1` multi-rung paired-CRN futility with exact FPC + geometric O'Brien-Fleming alpha split + `0%-FNR` exact extremal veto)
- **Disk Cache & Parallel Execution (`cache.py`):**
  - `canonical_candidate_hash(candidate) -> Optional[str]` (deterministic SHA-256 with exact container types, `dtype.hasobject` guard, cycle guard, and safe `None` bypass for callables/custom subclasses)
  - `BucketCache(cache_dir)` (single-writer SQLite WAL `arena_cache.sqlite3` with `task_key`-versioned `bucket_cache` + `task_name`-persistent `vault_audit` flagging `holdout_compromised` across versions/replays, and clean `PRAGMA wal_checkpoint(TRUNCATE)` close)
  - `EvalRuntime(eval_slice, task_name, n_buckets, cache_dir=None, cache_version="v1", max_workers=1, executor="thread"|"process")` (context manager with Windows `spawn`-safe `initializer`, leak-free `__enter__`, adaptive candidate/bucket sharding, `call_uncached`, and `ExecutorSerializationError` on unpicklable process-pool callables)
- **Cross-Domain Memory Bank & Structural Trap Graveyard (`v9.2`, `memory_bank.py`, stdlib only):**
  - `SYMPTOMS` (closed 7-symptom enum: `overfit_regime_shift`, `numerical_instability`, `noise_floor_stall`, `min_tie_plateau`, `regime_split`, `l1_plateau`, `blind_spot_dead_buckets`), `BUILTIN_CARDS` (`4` verified traps + `4` verified mechanisms), `detect_symptoms(report) -> List[str]`
  - `MechanismBank(memory_dir=None)` (`journal_mode=DELETE` SQLite `mechanism_bank.sqlite3`, true `?mode=ro` URI reads, zero disk writes before explicit `seed`/`add_card`/`record_transfer_outcome`):
    - `advise(report, limit=2) -> {"symptoms": [...], "hints": [...]}` (`<=1` trap + `<=1` mechanism, excludes self-domain echo, fail-safe on corrupt DB)
    - `query(symptoms, current_task="", limit=2) -> List[dict]`, `list_cards(include_quarantined=False)`, `seed() -> int`, `add_card(card) -> str`, `record_transfer_outcome(card_id, target_domain, worked, evidence) -> dict` (dedupes `failed_domains`, auto-quarantines at 3 consecutive failures on distinct domains)
  - **CLI:** `python dreamrsi.py memory {seed|list|query|add|outcome} [--memory-dir DIR]`
- **Universal Idea Arena (`arena.py`):**
  - `ArenaSpec(task_name, baseline, directions, evaluate_slice=None, n_buckets=1, evaluate_full=None, aggregation="mean", maximize=True, chronological=False, bucket_labels=None, mutate=None, param_bounds=None, crossover=None, restart=None, blind_vault_eval=None, exact_verify=None)`
  - `OperatorBandit(arms=("mutate", "crossover", "explore"), gamma=0.85, seed=0)` (per-arm discounting ONLY on pulled arm, discrete `+1.0` trials, scale-invariant efficiency normalization)
  - `Arena(spec, seed=0, pool_dir=None, cache_dir=None, cache_version="v1", memory_dir=None).run(budget=24.0, batch_size=4, noise_probes=1, max_workers=1, executor="thread") -> dict` (L0 screening -> L1 bandit+racing -> L2 `BlindVaultGuard` + `vault_audit` + `exact_verify` -> 3-Axis Decision Brief + `diagnostics` bridge + `cache_stats` + optional read-only `memory_hints` + `save_tree` + `_arena_brief.json`)
  - `format_brief(report) -> str` (strictly ASCII Windows-safe summary with `Diagnostics:`, `Cache:`, and optional `Cross-Domain Memory Hints` blocks)
  - **CLI:** `python dreamrsi.py arena --demo [--budget 16] [--workers 2] [--cache-dir DIR] [--memory [DIR]]` and `python dreamrsi.py arena --scaffold --dir DIR --task NAME [--force]`
