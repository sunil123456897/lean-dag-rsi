# Contributing to `lean-dag-rsi`

Forks, independent exact replays, verifier audits, and pull requests are welcome.
*(Форки, независимые перепроверки сертификатов и PR приветствуются — ниже правила приёмки и 4 открытые задачи.)*

---

## Core Rule: Verification First

This repository separates **search** (AI/GPU heuristics) from **verification** (deterministic exact checkers). Every PR that claims a new bound, certificate, or optimization improvement must meet four strict gates:

1. **Deterministic reproduction:** include the exact command and inputs needed to verify the result locally.
2. **Exact or rational verification:** float64 alone is never accepted as a certificate — use exact arithmetic (`fractions.Fraction`, multi-prime CRT, `500-dps Decimal`, or `Lean 4`) plus SHA-256 checksums for witness files.
3. **Zero weakened tests:** do not silence assertions, lower tolerance thresholds, or skip failing checks to make CI/verifiers green.
4. **Clean diffs:** keep binary checkpoints out of unrelated PRs and document hardware/runtime honestly.

---

## 4 Open Challenges (Good First Contributions)

1. **Extend `[Sta2026]` Continuous Sign-Split to Newer `C_89` Bases (or Independently Replay `*` Bounds)**
   - In [`teorth/optimizationproblems/constants/89a.md`](https://github.com/teorth/optimizationproblems/blob/main/constants/89a.md), three lower bounds (`[Pat2026]`, `[Asl2026]`, `[Ina2026]`) currently carry an asterisk `*` (no independent outside replay yet).
   - High-impact PRs: write a clean, independent exact replay script for any `*` bound, or apply the continuous balanced sign-split refinement (`221,460+` fractional amplitudes under `c_4(W^(2m)) - c_4(W^(m)) = Delta_3(d) + Delta_4(d)`) on top of a stronger base graphon.
2. **Accelerate `c89_certificate_package/verify_c89_exact.py` in Rust, C++, or CUDA**
   - Port the multi-prime CRT evaluator (`8` primes `< 5.6e6` + independent check prime `p = 5,592,227`) to Rust/C++/CUDA while reproducing `c89_certificate_package/CERTIFICATE_RESULT.txt` digit-for-digit.
3. **New `TaskCartridge` Targets for `teorth/optimizationproblems`**
   - Add self-contained search + exact-verifier cartridges for other open constants (autocorrelation bounds, discrete geometry, sphere packing, fast matrix multiplication).
4. **60-Second CPU Quickstart & Packaging**
   - Add a minimal `pyproject.toml` and a fast, zero-GPU CPU smoke demo for the core DAG search engine (`dream_rsi_scripts/`) so newcomers can run an end-to-end experiment in under a minute.

---

## Running Existing Verifiers

```bash
# 1. C_89 exact multi-prime CRT verifier (base file c89_stepgraphon_D20.json.gz from JeetuSK0808/tao-constants-certificates, commit 3d9431a)
python c89_certificate_package/verify_c89_exact.py /path/to/c89_stepgraphon_D20.json.gz c89_certificate_package/c89_7680_delta_D20.npz

# 2. Heilbronn n=13..17 exact 500-dps & rational verifier
python heilbronn_pr_package/verify_pr_package.py

# 3. Core engine verification suite
python verify_dream_rsi.py
```

---

## License

By contributing, you agree that your contributions will be licensed under the repository's [MIT License](LICENSE).
