# Lean-DAG-RSI (`v9.2` Universal Idea Arena)

Compact **zero-LLM multi-fidelity idea arena** in Python (`stdlib + numpy` only) for screening, mutating, crossing over, diagnosing, and blind-vault-auditing competing hypotheses under a strict compute budget — paired with an opt-in cross-domain structural memory bank and exact-verified extremal math certificate packages.

> **Two distinct layers in this repository:**
> 1. **Universal Idea Arena `v9.2` ([`dream_rsi_scripts/racing.py`](dream_rsi_scripts/racing.py), [`dream_rsi_scripts/arena.py`](dream_rsi_scripts/arena.py), [`dream_rsi_scripts/cache.py`](dream_rsi_scripts/cache.py), [`dream_rsi_scripts/memory_bank.py`](dream_rsi_scripts/memory_bank.py)):** dependency-light search harness with zero LLM calls in the inner loop, zero synthetic/projected scores, diagnostic bridge, parallel evaluation, SQLite WAL resume, and opt-in cross-domain trap/mechanism memory.
> 2. **Specialized Math Solvers & Exact Verifiers ([`c89_certificate_package/`](c89_certificate_package/), [`heilbronn_pr_package/`](heilbronn_pr_package/), [`c1d_certificate_package/`](c1d_certificate_package/), [`lean4_certificates/`](lean4_certificates/)):** standalone GPU/KKT scripts and exact rational/CRT/Lean-4 verifiers built under the same "fast search + zero-`float64`-trust verifier" discipline.

---

## Externally Verified & Merged Results

| Problem / Repository | Status | Result & Verification |
|---|---|---|
| **`C_89` (Ramsey multiplicity of $K_4$)** — [`teorth/optimizationproblems#460`](https://github.com/teorth/optimizationproblems/pull/460) (consolidated from [`#380`](https://github.com/teorth/optimizationproblems/pull/380), key **`[Sta2026]`**) | **`MERGED` into `main`** (`2026-11-29`) | **$C_{89} \le 0.0301388757$** (best independently replayed bound on `main`, without `*`). Certified via multi-prime CRT ([`c89_certificate_package/verify_c89_exact.py`](c89_certificate_package/verify_c89_exact.py)) and independently exact-replayed by `JeetuSK0808` (`commit 2696be94`). |
| **Heilbronn triangle problem ($n = 13, 16$)** — [`tejstead/heilbronn-site#148`](https://github.com/tejstead/heilbronn-site/pull/148) | **`MERGED` into `main`** (`2026-11-21`) | 80-decimal KKT-Newton numerical refinements merged in `#148` (truncated from 500-digit & exact rational certificates in [`heilbronn_pr_package/verify_pr_package.py`](heilbronn_pr_package/verify_pr_package.py); Lean 4 certificates for $n = 13, 14$ in [`lean4_certificates/Cert_Heilbronn_13_14.lean`](lean4_certificates/Cert_Heilbronn_13_14.lean)). |

```bash
# C_89 exact multi-prime CRT verifier (base file c89_stepgraphon_D20.json.gz from JeetuSK0808/tao-constants-certificates, commit 3d9431a)
python c89_certificate_package/verify_c89_exact.py /path/to/c89_stepgraphon_D20.json.gz c89_certificate_package/c89_7680_delta_D20.npz

# Heilbronn n=13..17 exact 500-dps & rational verifier
python heilbronn_pr_package/verify_pr_package.py
```

Open to forks, independent replays, and PRs — see **[CONTRIBUTING.md](CONTRIBUTING.md)** for 4 open challenges and **[LICENSE](LICENSE)** (MIT).

---

## Quick Start (`Arena v9` in 10 Seconds)

```bash
# 1. Run built-in Arena v9.2 demo (parallel + ASCII Brief + Diagnostics + opt-in cross-domain hints)
python dream_rsi_scripts/dreamrsi.py arena --demo --budget 10 --workers 2 --memory

# 2. Scaffold a ~30-line ArenaSpec template for your own task (L0 / L1 / L2)
python dream_rsi_scripts/dreamrsi.py arena --scaffold --dir ./my_task --task my_solver

# 3. Seed & query the cross-domain MechanismBank & Structural Trap Graveyard
python dream_rsi_scripts/dreamrsi.py memory seed
python dream_rsi_scripts/dreamrsi.py memory query --symptoms regime_split --task my_solver

# 4. Run all 25 core verification suites (including v9.2 falsifier tests 25a-25h)
python dream_rsi_scripts/_selftest.py

# 5. Reproduce the 5-domain equal-compute benchmark (~18s on CPU)
python benchmarks/benchmark_arena_v9_5domains.py
```

### Minimal Python API (`L0` Screening -> `L1` Tournament -> `L2` Blind Vault)

```python
import numpy as np
from dream_rsi_scripts.arena import Arena, ArenaSpec, format_brief

spec = ArenaSpec(
    task_name="my_solver",
    baseline=np.zeros(4),
    directions={"d_fast": np.array([0.4, 0, 0, 0]), "d_reg": np.array([0, 0.4, 0.4, 0])},
    evaluate_slice=lambda cand, idxs: [score_bucket(cand, i) for i in idxs],
    n_buckets=80,
    aggregation="mean",                 # "mean" | "min" | "max" | "sharpe"
    bucket_labels=[f"case_{i}" for i in range(80)],  # Optional Diagnostic Bridge labels
    param_bounds=[(-2.0, 2.0)] * 4,     # L1 (optional): enables mutate + explore
    crossover=lambda u, v: 0.5 * (u.candidate + v.candidate),  # L1 (optional)
    blind_vault_eval=score_held_out,    # L2 (optional): BlindVaultGuard(max_calls=1)
    exact_verify=verify_exact_cert,     # L2 (optional): deterministic verifier
)
report = Arena(spec, seed=0, cache_dir="./.arena_cache").run(budget=24.0, max_workers=4)
print(format_brief(report))
```

---

## How `Arena v9.2` Works (`racing.py` + `arena.py` + `cache.py` + `memory_bank.py`)

- **Dual-Mode Multi-Fidelity `Racer`:** Mode A runs stratified CRN Batch-Racing for `mean`/`sharpe` with **Complementarity-Aware L0 Donor Preservation** (protecting Top-1 while rescuing anti-garbage regime specialists for crossover) and **Exact Branch-and-Bound** (`0%-FNR`, comparing against the `k`-th survivor bound) for extremal `min`/`max`; Mode B gates single mutations/crossovers via paired-CRN multi-rung futility with exact FPC and geometric O'Brien-Fleming alpha spending (`k1 = 20%` for `sharpe`).
- **Per-Arm Discounted `OperatorBandit`:** discounts (`gamma = 0.85`) *only* the pulled arm (`mutate`, `crossover`, `explore`) so wins on one arm never erase failure memory of a broken operator. Every operator passes through `Racer`.
- **Diagnostic Bridge (`Arena -> Human / Outer-Loop LLM`):** `report["diagnostics"]` and `format_brief` pinpoint champion worst/regression buckets, exact donor-vs-champion bucket wins (with optional `bucket_labels`), and hard-first `dead_buckets` where no direction beat baseline.
- **Parallel Runtime + Crash-Safe SQLite WAL Resume (`cache.py`):** bit-for-bit deterministic `ThreadPoolExecutor` / Windows `spawn`-safe `ProcessPoolExecutor` sharding, single-writer SQLite WAL Replay-via-Cache resume (with canonical candidate hashing, `cache_version` invalidation, and uncached stochastic `noise_probes`), plus persistent L2 `vault_audit` prior-open warnings.
- **Cross-Domain `MechanismBank` & Trap Graveyard (`memory_bank.py`, opt-in):** strictly read-only post-run lookup (`memory_dir` / `--memory`, zero impact on numeric search) mapping 7 deterministic structural symptoms to at most `1` verified trap (with fast falsifier) + `1` cross-domain mechanism (with `when_it_fails`), auto-quarantining cards after 3 consecutive transfer failures across distinct domains.

---

## Honest 5-Domain Benchmark (`B = 24.0`, `n = 20` Paired Seeds)

Full protocol, code, and raw JSON: **[benchmarks/BENCHMARK_ARENA_V9_5DOMAINS.md](benchmarks/BENCHMARK_ARENA_V9_5DOMAINS.md)** (`0` synthetic nodes, frozen hyperparameters after read-only skeptic audit, no test-seed tuning; see also the `v8` zero-cheat ablation in **[benchmarks/ABLATION_LEAN_DAG_VS_DREAM_RSI.md](benchmarks/ABLATION_LEAN_DAG_VS_DREAM_RSI.md)**).

- **Zero-Harm Invariant (all `6` controls x `5` domains = `30` pairs):** **`PASS`** (`0` proven losses anywhere).
- **L0 Direction Screening (`8` directions -> `1`):** **`PASS`** — **`46.72%` mean compute saved** (`4.263` vs `8.000`) at **`89.0%` mean Top-1** (`95.0%` Top-2; **`100.0%` Top-1** on `heilbronn_n11` and `ramsey_r44_n20`).
- **Online Equal-Compute Tournament (`B = 24.0`, Wilcoxon + 5-domain Holm `p_holm`):**

| Domain (`M`) | L0 Saved / Top-1 | Lens 1: `Arena_v9` vs `Port6` | Lens 2 (`NoXO`): `Arena_NoXO` vs `Port8` | Lens 3b (`Full`): `Arena_v9` vs `FXO8` |
| :--- | :---: | :---: | :---: | :---: |
| **`heilbronn_n11`** (`min`, `165`) | `43.11%` / **`100%`** | **`+7.398`** (`p_holm=0.00033`) | **`+7.580`** (`p_holm=0.00293`) | **`+9.313` (`+94.2%`, `20/0/0`, `p_holm=1e-5`)** |
| **`weibull_binpack`** (`mean`, `80`) | `46.22%` / `90%` | **`+0.224`** (`p_holm=0.0430`) | `-0.070` (`p_holm=0.898`) | `+0.203` (`p_raw=0.058`, `p_holm=0.175`) |
| **`ramsey_r44_n20`** (`mean`, `100`) | `48.75%` / **`100%`** | **`+1.700`** (`p_holm=0.0429`) | **`+2.325`** (`p_holm=0.0113`) | `+0.025` (`p_holm=0.996`, tie) |
| **`btcusdt_1h_wf`** (`sharpe`, `100`) | `46.78%` / `80%` | `+0.0167` (`p_holm=0.349`) | `+0.0328` (`17/0/3`, `p_holm=0.0515`) | `+0.0045` (`p_holm=0.996`, tie) |
| **`modular_routing`** (`mean`, `100`) | `48.75%` / `75%` | **`+4.360`** (`p_holm=1e-5`) | `-0.007` (`p_holm=0.818`) | **`+2.439` (`20/0/0`) + OOS `+2.944` (`p=2e-6`)** |

- **Transparent Caveat:** Strictly under Lens 3b (`Arena_v9` vs `Portfolio_8Root_FixedXO` with identical crossover and all 8 roots), `Arena_v9` scores **`2/5` Holm wins** (`equal_op_gate_pass = false` against a `>= 3/5` threshold) because fixed-cadence crossover already captures Ramsey's strong crossover signal at `B = 24`. Across equal-operator Lens 2 + Lens 3b combined, it wins in 3 distinct regimes with `0/30` losses.
- **Real `BTCUSDT 1h` Blind Vault Safety (`24,756` Binance bars, strict purged split `dev_last_label_ts < vault_first_open_ts`, `slice_parity_max_diff = 0.0`):** all 8 strategies went negative on untouched 2026-04..2026-10 bars (`-0.0810`..`-0.1397`, `Arena_v9` highest at `-0.0810`), and L2 `BlindVaultGuard` automatically flagged **`16/20` (`80%`)** Dev champions as **`OVERFIT_RISK`**.

---

## Repository Map

| Path | Role |
| :--- | :--- |
| [`dream_rsi_scripts/`](dream_rsi_scripts/) | **`Arena v9.2` core** (`racing.py`, `arena.py`, `cache.py`, `memory_bank.py`, `dreamrsi.py`), `v8` `SLEEP-DAG-RSI` engine, and `_selftest.py` (Suites `1–25h`) |
| [`benchmarks/`](benchmarks/) | 5-domain `v9.1` benchmark (`benchmark_arena_v9_5domains.py`, `.json`, `.md`), `v8` zero-cheat ablation, and `SLEEP-DAG-RSI` tests |
| [`c89_certificate_package/`](c89_certificate_package/) | Exact CRT certificate & verifier for $C_{89} \le 0.0301388757$ (`teorth/optimizationproblems#460`) |
| [`heilbronn_pr_package/`](heilbronn_pr_package/) | 500-digit `Decimal` & $10^{100}$ rational KKT certificates for Heilbronn $n = 13..17$ (`tejstead/heilbronn-site#148`) |
| [`c1d_certificate_package/`](c1d_certificate_package/) | Zero-dependency brute-force exact integer verifier for signed $C_{1d} \le 1.4569611398$ ($P = 6400$) |
| [`lean4_certificates/`](lean4_certificates/) | Formal `Lean 4` rational verification certificates (`zero Float`, `zero sorryAx`) |
| [`plugin_bundle/`](plugin_bundle/) & [`sync_plugin.py`](sync_plugin.py) | `autonomous-research` Antigravity plugin bundle (28 managed files) + atomic SHA-256 sync & verifier |
| [`docs/ARCHITECTURE_V1_V8.md`](docs/ARCHITECTURE_V1_V8.md) | Archived full technical reference for `Lean-DAG-RSI v1–v4` & `SLEEP-DAG-RSI v5–v8` |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) & [`LICENSE`](LICENSE) | Open challenges, verification rules, and MIT License |
