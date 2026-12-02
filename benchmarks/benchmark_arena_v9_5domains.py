"""
Strict 5-Domain Zero-Cheat Universal Gate Benchmark for Lean-DAG-RSI v9 (`Arena_v9`).

Tests `Arena_v9` (CRN Dual-Mode Multi-Fidelity `Racer` + Per-Arm Discounted
`OperatorBandit` + Mandatory Racing Gate on Crossover) against:
  1. `WidestFirst` (Best-of-N breadth)
  2. `Portfolio_Baseline` (6-root online portfolio, no racing, no bandit)
  3. `SingleStage_Sentinel_v8` (legacy v8 single-shot 5% `WaldMicroSentinel`)

Across 5 orthogonal real domains (strict equal compute `B = 24.0` including
`1.0` baseline eval for ALL strategies, per-seed permuted preset order,
ZERO synthetic scores, ZERO LLM calls, `n = 20` paired seeds/domain):
  1. `heilbronn_n11`   — Continuous extremal `min` (M=165 triangles)
  2. `weibull_binpack` — Algorithmic `mean` (M=80 Weibull(3,45) instances)
  3. `ramsey_r44_n20`  — Discrete combinatorics `mean` (M=100 blocks, unclipped affine)
  4. `btcusdt_1h_wf`   — Real Binance BTCUSDT 1h chronological walk-forward (`sharpe`,
                         M=100 purged Dev windows + single-shot Blind Vault)
  5. `modular_routing` — Multi-regime piecewise routing (`mean`, M=100, zero-oracle
                         decision-stump crossover learned purely from observed x & cache)

Acceptance Gate (pre-registered):
  - Zero-Harm: 0 proven losses (`p_raw < 0.05` & `CI95_hi < 0`) across all 5 domains.
  - Universal Win: Holm-Bonferroni `p_holm < 0.05` & `CI95_lo > 0` on >= 3/5 domains
    (including at least 2 `mean`/noisy domains).
  - L0 Screening Gate: mean L0 compute savings >= 40% with >= 85% Top-1 accuracy.

Usage:
    python benchmarks/benchmark_arena_v9_5domains.py --smoke
    python benchmarks/benchmark_arena_v9_5domains.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "dream_rsi_scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from arena import Arena, ArenaSpec  # noqa: E402
from cartridge import BlindVaultGuard  # noqa: E402
from engine import Node, WaldMicroSentinel  # noqa: E402
from racing import EvalTrace, RaceConfig, Racer, aggregate_scores  # noqa: E402

try:
    from numba import njit
except Exception:  # pragma: no cover

    def njit(*args, **kwargs):  # type: ignore
        def _dec(fn):
            return fn

        return _dec


# =============================================================================
# Statistical Utilities (Paired Bootstrap 95% CI + Wilcoxon + Holm-Bonferroni)
# =============================================================================


def paired_stats(
    treatment: Sequence[float],
    control: Sequence[float],
    n_boot: int = 2000,
    seed: int = 20261202,
) -> Dict[str, Any]:
    a = np.asarray(treatment, dtype=np.float64)
    b = np.asarray(control, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1 and len(a) > 0
    diffs = a - b
    mean_a = float(np.mean(a))
    med_a = float(np.median(a))
    std_a = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
    mean_b = float(np.mean(b))
    mean_diff = float(np.mean(diffs))
    med_diff = float(np.median(diffs))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo = float(np.percentile(boot_means, 2.5))
    ci_hi = float(np.percentile(boot_means, 97.5))

    wins = int(np.sum(diffs > 1e-12))
    losses = int(np.sum(diffs < -1e-12))
    ties = int(len(diffs) - wins - losses)

    nonzero = diffs[np.abs(diffs) > 1e-12]
    if len(nonzero) == 0:
        p_val = 1.0
    elif len(nonzero) < 5:
        pos = int(np.sum(nonzero > 0))
        neg = int(np.sum(nonzero < 0))
        p_val = min(1.0, 2.0 * (0.5 ** len(nonzero))) if (pos == 0 or neg == 0) else 1.0
    else:
        try:
            clean_diffs = np.where(np.abs(diffs) <= 1e-12, 0.0, diffs)
            res = wilcoxon(clean_diffs, zero_method="wilcox", alternative="two-sided")
            p_val = float(res.pvalue)
            if not math.isfinite(p_val):
                p_val = 1.0
        except ValueError:
            p_val = 1.0

    verdict = "TIE/NOISE"
    if p_val < 0.05 and ci_lo > 0.0:
        verdict = "NOMINAL_WIN"
    elif p_val < 0.05 and ci_hi < 0.0:
        verdict = "PROVEN_LOSS"

    return {
        "n": int(len(diffs)),
        "mean": round(mean_a, 4),
        "median": round(med_a, 4),
        "std": round(std_a, 4),
        "control_mean": round(mean_b, 4),
        "delta_mean": round(mean_diff, 4),
        "delta_median": round(med_diff, 4),
        "ci95_lo": round(ci_lo, 4),
        "ci95_hi": round(ci_hi, 4),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "wilcoxon_p": round(p_val, 6),
        "verdict": verdict,
    }


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda kv: kv[1])
    adj = [1.0] * m
    run_max = 0.0
    for rank, (idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        run_max = max(run_max, val)
        adj[idx] = round(run_max, 6)
    return adj


def _det_rng(tag: str) -> np.random.Generator:
    h = hashlib.sha256(tag.encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


# =============================================================================
# Domain 1: Heilbronn Triangle (n=11, M=165 triangles, aggregation="min")
# =============================================================================

_H_TRI_SCALE = math.sqrt(4.0 / math.sqrt(3.0))
_H_VERTS = np.array(
    [
        [0.0, 0.0],
        [_H_TRI_SCALE, 0.0],
        [0.5 * _H_TRI_SCALE, 0.5 * math.sqrt(3.0) * _H_TRI_SCALE],
    ],
    dtype=np.float64,
)
_H_N = 11
_H_TRIS = np.array(list(combinations(range(_H_N), 3)), dtype=np.int32)
_D3_PERMS = [(0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2)]


def _project_bary(bary: np.ndarray) -> np.ndarray:
    u = np.sort(bary, axis=1)[:, ::-1]
    cssv = np.cumsum(u, axis=1) - 1.0
    ind = np.arange(1, 4, dtype=np.float64)[None, :]
    rho = np.sum(u - cssv / ind > 0.0, axis=1) - 1
    theta = cssv[np.arange(bary.shape[0]), rho] / (rho + 1.0)
    return np.maximum(bary - theta[:, None], 0.0)


def _heilbronn_areas(bary: np.ndarray, tri_idx: np.ndarray) -> np.ndarray:
    xy = bary @ _H_VERTS
    p0, p1, p2 = xy[tri_idx[:, 0]], xy[tri_idx[:, 1]], xy[tri_idx[:, 2]]
    return 0.5 * np.abs(
        (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
        - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    )


class HeilbronnDomain:
    name = "heilbronn_n11"
    n_buckets = len(_H_TRIS)
    aggregation = "min"
    maximize = True
    chronological = False

    def __init__(self, seed: int):
        self.seed = seed
        self._area_cache: Dict[bytes, np.ndarray] = {}
        rng = np.random.default_rng(seed)
        self.baseline = _project_bary(rng.dirichlet([1.2, 1.2, 1.2], size=_H_N))
        self.preset_perm = rng.permutation(8).tolist()
        self.directions = {
            f"dir_{i}": self._make_init(i, _det_rng(f"H|{seed}|init|{i}")) for i in range(8)
        }

    def eval_slice(self, state: np.ndarray, idxs: Sequence[int]) -> List[float]:
        sub = _H_TRIS[np.asarray(idxs, dtype=np.int32)]
        return [float(3000.0 * a) for a in _heilbronn_areas(state, sub)]

    def _parent_areas(self, state: np.ndarray) -> np.ndarray:
        key = state.tobytes()
        arr = self._area_cache.get(key)
        if arr is None:
            arr = _heilbronn_areas(state, _H_TRIS)
            self._area_cache[key] = arr
        return arr

    def _make_init(self, idx: int, rng: np.random.Generator) -> np.ndarray:
        mode = self.preset_perm[idx % 8] % 4
        if mode == 0:
            pts = np.array(
                [
                    [0.98, 0.01, 0.01], [0.01, 0.98, 0.01], [0.01, 0.01, 0.98],
                    [0.50, 0.49, 0.01], [0.49, 0.01, 0.50], [0.01, 0.50, 0.49],
                    [0.70, 0.15, 0.15], [0.15, 0.70, 0.15], [0.15, 0.15, 0.70],
                    [0.38, 0.32, 0.30], [0.28, 0.39, 0.33],
                ],
                dtype=np.float64,
            ) + rng.normal(0.0, 0.04, size=(_H_N, 3))
            return _project_bary(pts)
        if mode == 1:
            return _project_bary(rng.dirichlet([1.0, 1.0, 1.0], size=_H_N))
        if mode == 2:
            return _project_bary(rng.dirichlet([0.55, 0.55, 0.55], size=_H_N))
        return _project_bary(rng.dirichlet([1.8, 1.8, 1.8], size=_H_N))

    def mutate(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        cand = state.copy()
        areas = self._parent_areas(cand)
        worst_idx = np.argsort(areas)[:4]
        hot_pts = np.unique(_H_TRIS[worst_idx].ravel())
        step_sz = float(rng.uniform(0.015, 0.050))
        if rng.random() < 0.70:
            t = _H_TRIS[worst_idx[0]]
            xy = cand @ _H_VERTS
            pick = int(rng.integers(0, 3))
            v_i, v_a, v_b = int(t[pick]), int(t[(pick + 1) % 3]), int(t[(pick + 2) % 3])
            edge = xy[v_b] - xy[v_a]
            norm_e = max(1e-9, float(np.linalg.norm(edge)))
            perp = np.array([-edge[1] / norm_e, edge[0] / norm_e])
            sign = 1.0 if np.dot(xy[v_i] - xy[v_a], perp) >= 0.0 else -1.0
            mat = np.column_stack([_H_VERTS[0] - _H_VERTS[2], _H_VERTS[1] - _H_VERTS[2]])
            db01 = np.linalg.solve(mat, sign * perp * step_sz)
            cand[v_i] += np.array([db01[0], db01[1], -(db01[0] + db01[1])])
            for p_idx in hot_pts:
                if p_idx != v_i:
                    cand[p_idx] += rng.normal(0.0, step_sz * 0.20, size=3)
        else:
            k = int(rng.integers(2, 5))
            pts = rng.choice(_H_N, size=k, replace=False)
            cand[pts] += rng.normal(0.0, step_sz * 0.65, size=(k, 3))
        return _project_bary(cand)

    def restart(self, rng: np.random.Generator) -> np.ndarray:
        return self._make_init(int(rng.integers(0, 8)), rng)

    def crossover(self, u: EvalTrace, v: EvalTrace) -> np.ndarray:
        su, sv = u.candidate, v.candidate
        xy_u = su @ _H_VERTS
        best_cost, best_v = 1e30, sv
        for perm in _D3_PERMS:
            vp = sv[:, list(perm)]
            dmat = np.linalg.norm(xy_u[:, None, :] - (vp @ _H_VERTS)[None, :, :], axis=2)
            ri, ci = linear_sum_assignment(dmat)
            c = float(dmat[ri, ci].sum())
            if c < best_cost:
                best_cost, best_v = c, vp[ci]
        bu = np.array([u.cached[i] for i in range(self.n_buckets)], dtype=np.float64)
        weak_pts = set(int(p) for p in _H_TRIS[np.argsort(bu)[:6]].ravel())
        child = su.copy()
        for p in range(_H_N):
            w = 0.5 if p in weak_pts else 0.8
            child[p] = w * su[p] + (1.0 - w) * best_v[p]
        return _project_bary(child)


# =============================================================================
# Domain 2: Weibull Bin-Packing (M=80 instances, aggregation="mean")
# =============================================================================


@njit(cache=True)
def _eval_binpack_numba(
    items_mat: np.ndarray,
    l2_bounds: np.ndarray,
    subset_idx: np.ndarray,
    theta: np.ndarray,
    capacity: int,
) -> np.ndarray:
    m_sub = len(subset_idx)
    n_items = items_mat.shape[1]
    out_scores = np.empty(m_sub, dtype=np.float64)
    inv_c = 1.0 / float(capacity)
    t0, t1, t2, t3, t4, t5, t6, t7 = (
        theta[0], theta[1], theta[2], theta[3], theta[4], theta[5], theta[6], theta[7]
    )
    bins = np.empty(n_items, dtype=np.int32)
    for k in range(m_sub):
        inst = subset_idx[k]
        n_bins = 0
        for i in range(n_items):
            w = items_mat[inst, i]
            best_j = -1
            best_p = -1e30
            for j in range(n_bins):
                b = bins[j]
                if b >= w:
                    rem = b - w
                    rem_f = rem * inv_c
                    p = (
                        t0 * (-rem_f)
                        + (t1 if rem == 0 else 0.0)
                        + t2 * (-(rem_f * rem_f))
                        + (t3 if (rem > 0 and rem < 15) else 0.0)
                        + t4 * (-(b * inv_c))
                        + t5 * ((w * inv_c) * rem_f)
                        + t6 * (-math.log(1.0 + float(rem)))
                    )
                    if p > best_p:
                        best_p = p
                        best_j = j
            rem_new = capacity - w
            rem_new_f = rem_new * inv_c
            p_new = (
                t0 * (-rem_new_f)
                + (t1 if rem_new == 0 else 0.0)
                + t2 * (-(rem_new_f * rem_new_f))
                + (t3 if (rem_new > 0 and rem_new < 15) else 0.0)
                + t4 * (-1.0)
                + t5 * ((w * inv_c) * rem_new_f)
                + t6 * (-math.log(1.0 + float(rem_new)))
                + t7
            )
            if best_j == -1 or p_new > best_p:
                bins[n_bins] = capacity - w
                n_bins += 1
            else:
                bins[best_j] -= w
        l2 = l2_bounds[inst]
        exc = 100.0 * (float(n_bins) - l2) / l2
        out_scores[k] = 100.0 - 10.0 * exc
    return out_scores


class WeibullDomain:
    name = "weibull_binpack"
    n_buckets = 80
    n_items = 150
    capacity = 100
    aggregation = "mean"
    maximize = True
    chronological = False

    def __init__(self, seed: int):
        self.seed = seed
        rng = np.random.default_rng(seed)
        raw = rng.weibull(3.0, size=(self.n_buckets, self.n_items)) * 45.0
        self.items = np.clip(np.rint(raw), 1, self.capacity).astype(np.int32)
        self.l2 = np.ceil(self.items.sum(axis=1) / float(self.capacity)).astype(np.float64)
        self.baseline = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.5], dtype=np.float64)
        self.preset_perm = rng.permutation(8).tolist()
        self.directions = {
            f"dir_{i}": self._make_init(i, _det_rng(f"W|{seed}|init|{i}")) for i in range(8)
        }

    def eval_slice(self, state: np.ndarray, idxs: Sequence[int]) -> List[float]:
        sub = np.asarray(idxs, dtype=np.int32)
        sc = _eval_binpack_numba(self.items, self.l2, sub, np.asarray(state, dtype=np.float64), self.capacity)
        return [float(v) for v in sc]

    def _make_init(self, idx: int, rng: np.random.Generator) -> np.ndarray:
        presets = [
            np.array([1.2, 0.5, 0.0, -0.3, 0.0, 0.0, 0.2, -3.0]),
            np.array([0.3, 1.5, 0.5, -0.8, 0.1, 0.2, 0.4, -2.8]),
            np.array([0.8, 0.2, -0.6, 0.4, -0.2, 0.5, 0.1, -2.2]),
            np.array([0.5, 0.8, 0.2, -1.2, 0.3, -0.4, 0.9, -3.5]),
            np.array([-0.2, 0.1, 0.8, 0.5, 0.4, -0.5, 0.2, -1.5]),
            np.array([1.0, 0.0, 0.3, -0.5, -0.4, 0.6, 0.3, -2.5]),
            np.array([0.4, 2.0, 0.1, -0.2, 0.0, 0.8, 0.5, -3.2]),
            np.array([0.6, 0.3, 0.4, 0.0, 0.2, -0.2, 0.6, -2.0]),
        ]
        base = presets[self.preset_perm[idx % 8]].copy() + rng.normal(0.0, 0.35, size=8)
        base[7] = min(-0.5, base[7])
        return base

    def mutate(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        cand = np.asarray(state, dtype=np.float64).copy()
        scale = float(rng.uniform(0.15, 0.50))
        if rng.random() < 0.5:
            k = int(rng.integers(1, 4))
            dims = rng.choice(8, size=k, replace=False)
            cand[dims] += rng.normal(0.0, scale, size=k)
        else:
            cand += rng.normal(0.0, scale * 0.55, size=8)
        cand[7] = min(-0.2, cand[7])
        return cand

    def restart(self, rng: np.random.Generator) -> np.ndarray:
        return self._make_init(int(rng.integers(0, 8)), rng)

    def crossover(self, u: EvalTrace, v: EvalTrace) -> np.ndarray:
        common = sorted(set(u.cached.keys()) & set(v.cached.keys()))
        bu = np.array([u.cached[i] for i in common], dtype=np.float64)
        bv = np.array([v.cached[i] for i in common], dtype=np.float64)
        uw = float(np.sum(bu > bv + 1e-6))
        vw = float(np.sum(bv > bu + 1e-6))
        alpha = 0.25 + 0.50 * (uw / max(1.0, uw + vw))
        child = alpha * u.candidate + (1.0 - alpha) * v.candidate
        child[1] = max(child[1], 0.5 * (u.candidate[1] + v.candidate[1]))
        child[7] = min(-0.2, child[7])
        return child


# =============================================================================
# Domain 3: Ramsey R(4,4) N=20 (M=100 unclipped affine blocks, aggregation="mean")
# =============================================================================

_R_N = 20
_R_EDGES = list(combinations(range(_R_N), 2))
_R_E = len(_R_EDGES)
_R_EIDX = {e: i for i, e in enumerate(_R_EDGES)}
_R_QUADS = np.empty((4845, 6), dtype=np.int32)
for _qi, (_a, _b, _c, _d) in enumerate(combinations(range(_R_N), 4)):
    _R_QUADS[_qi] = [
        _R_EIDX[(_a, _b)], _R_EIDX[(_a, _c)], _R_EIDX[(_a, _d)],
        _R_EIDX[(_b, _c)], _R_EIDX[(_b, _d)], _R_EIDX[(_c, _d)],
    ]
_R_M = 100
_R_PERM = np.random.default_rng(442026).permutation(len(_R_QUADS))
_R_BLOCKS = [_R_PERM[b::_R_M] for b in range(_R_M)]


class RamseyDomain:
    name = "ramsey_r44_n20"
    n_buckets = _R_M
    aggregation = "mean"
    maximize = True
    chronological = False

    def __init__(self, seed: int):
        self.seed = seed
        self._ec_cache: Dict[bytes, np.ndarray] = {}
        rng = np.random.default_rng(seed)
        self.baseline = rng.integers(0, 2, size=_R_E, dtype=np.int8)
        self.preset_perm = rng.permutation(8).tolist()
        self.directions = {
            f"dir_{i}": self._make_init(i, _det_rng(f"R|{seed}|init|{i}")) for i in range(8)
        }

    def eval_slice(self, state: np.ndarray, idxs: Sequence[int]) -> List[float]:
        # Unclipped affine per-block score: mean over all 100 blocks == 100.0 - 0.5 * total_mono_k4
        out: List[float] = []
        for b in idxs:
            s = state[_R_QUADS[_R_BLOCKS[int(b)]]].sum(axis=1)
            cnt = int(np.sum((s == 0) | (s == 6)))
            out.append(100.0 - 50.0 * float(cnt))
        return out

    def _edge_conflicts(self, state: np.ndarray) -> np.ndarray:
        key = state.tobytes()
        ec = self._ec_cache.get(key)
        if ec is not None:
            return ec
        s = state[_R_QUADS].sum(axis=1)
        mono = (s == 0) | (s == 6)
        ec = np.zeros(_R_E, dtype=np.int32) if not np.any(mono) else np.bincount(_R_QUADS[mono].ravel(), minlength=_R_E)
        self._ec_cache[key] = ec
        return ec

    def _make_init(self, idx: int, rng: np.random.Generator) -> np.ndarray:
        mode = self.preset_perm[idx % 8] % 4
        if mode == 0:
            diff_set = set(rng.choice(range(1, 11), size=5, replace=False).tolist())
            st = np.zeros(_R_E, dtype=np.int8)
            for ei, (u, v) in enumerate(_R_EDGES):
                st[ei] = 1 if min((v - u) % _R_N, (u - v) % _R_N) in diff_set else 0
            st[rng.choice(_R_E, size=14, replace=False)] ^= 1
            return st
        if mode == 1:
            p = 19
            qr = {(x * x) % p for x in range(1, p)}
            shift = int(rng.integers(0, _R_N))
            st = np.zeros(_R_E, dtype=np.int8)
            for ei, (u, v) in enumerate(_R_EDGES):
                st[ei] = 1 if ((v - u) + shift) % p in qr else 0
            st[rng.choice(_R_E, size=16, replace=False)] ^= 1
            return st
        if mode == 2:
            return rng.integers(0, 2, size=_R_E, dtype=np.int8)
        prob = 0.45 if (idx % 2 == 0) else 0.55
        return (rng.random(_R_E) < prob).astype(np.int8)

    def mutate(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        cand = state.copy()
        ec = self._edge_conflicts(cand)
        hot = np.where(ec > 0)[0]
        if len(hot) == 0:
            return cand
        if rng.random() < 0.75:
            k = int(rng.integers(1, min(4, len(hot) + 1)))
            probs = ec[hot].astype(np.float64)
            probs /= probs.sum()
            cand[rng.choice(hot, size=k, replace=False, p=probs)] ^= 1
        else:
            cand[rng.choice(_R_E, size=int(rng.integers(2, 7)), replace=False)] ^= 1
        return cand

    def restart(self, rng: np.random.Generator) -> np.ndarray:
        return self._make_init(int(rng.integers(0, 8)), rng)

    def crossover(self, u: EvalTrace, v: EvalTrace) -> np.ndarray:
        ec_u = self._edge_conflicts(u.candidate)
        ec_v = self._edge_conflicts(v.candidate)
        child = u.candidate.copy()
        child[ec_v < ec_u] = v.candidate[ec_v < ec_u]
        return child


# =============================================================================
# Domain 4: Real BTCUSDT 1h Chronological Walk-Forward + Blind Vault (sharpe)
# =============================================================================

_BTC_CACHE: Optional[Dict[str, Any]] = None


def _load_btc_features() -> Dict[str, Any]:
    global _BTC_CACHE
    if _BTC_CACHE is not None:
        return _BTC_CACHE
    pq = os.path.join(REPO_ROOT, "btc_sleep_dag_rsi", "data", "btcusdt_1h.parquet")
    df = pd.read_parquet(pq).sort_values("open_time").reset_index(drop=True)
    close = df["close"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    vol = df["volume"].to_numpy(dtype=np.float64)
    ts = df["open_time"].to_numpy()

    n = len(close)
    h_bars = 12
    # Strictly causal features (depend ONLY on bars <= t)
    s_close = pd.Series(close)
    ema12 = s_close.ewm(span=12, adjust=False).mean().to_numpy()
    ema48 = s_close.ewm(span=48, adjust=False).mean().to_numpy()
    f_ema = (ema12 - ema48) / np.maximum(close, 1e-9) * 100.0

    delta = np.diff(close, prepend=close[0])
    gain = pd.Series(np.maximum(delta, 0.0)).ewm(span=14, adjust=False).mean().to_numpy()
    loss = pd.Series(np.maximum(-delta, 0.0)).ewm(span=14, adjust=False).mean().to_numpy()
    rs = gain / np.maximum(loss, 1e-9)
    f_rsi = (100.0 - 100.0 / (1.0 + rs) - 50.0) / 25.0

    ret6 = np.zeros(n, dtype=np.float64)
    ret6[6:] = (close[6:] / close[:-6] - 1.0) * 100.0
    ret24 = np.zeros(n, dtype=np.float64)
    ret24[24:] = (close[24:] / close[:-24] - 1.0) * 100.0

    assert np.all(np.isfinite(close)) and np.all(np.isfinite(high)) and np.all(np.isfinite(low)) and np.all(np.isfinite(vol)), "Non-finite BTCUSDT OHLCV detected!"
    rm24 = s_close.rolling(24, min_periods=24).mean().fillna(0.0).to_numpy()
    rs24 = s_close.rolling(24, min_periods=24).std(ddof=0).fillna(1.0).to_numpy()
    f_brk = np.clip((close - rm24) / np.maximum(rs24, 1e-9), -4.0, 4.0)

    tr = np.maximum(high - low, np.maximum(np.abs(high - np.roll(close, 1)), np.abs(low - np.roll(close, 1))))
    tr[0] = high[0] - low[0]
    atr14 = pd.Series(tr).rolling(14, min_periods=1).mean().to_numpy() / np.maximum(close, 1e-9)
    # Dev split strictly bars [60 .. 19760) -> 100 windows of 197 bars each
    dev_start = 60
    win_len = 197
    n_win = 100
    dev_end = dev_start + n_win * win_len  # 19760
    dev_med_atr = float(np.median(atr14[dev_start:dev_end]))
    f_atr = atr14 / max(dev_med_atr, 1e-9)

    v_ema24 = pd.Series(vol).ewm(span=24, adjust=False).mean().to_numpy()
    f_vol = np.clip(vol / np.maximum(v_ema24, 1e-9) - 1.0, -2.0, 4.0)

    fwd_ret = np.zeros(n, dtype=np.float64)
    fwd_ret[:-h_bars] = (close[h_bars:] / close[:-h_bars] - 1.0) * 100.0

    # Strict chronological Blind Vault after Dev + purge gap >= h_bars
    vault_start = dev_end + h_bars  # 19772
    vault_end = n - h_bars          # 24744
    dev_last_label_ts = ts[dev_end - 1]  # last labeled bar in Dev is dev_end - 1 - h_bars, label settles at dev_end - 1
    vault_first_open_ts = ts[vault_start]
    assert dev_last_label_ts < vault_first_open_ts, "Chronological purge violation!"

    # Pre-slice feature matrix (N, 6) and window index bounds [w_lo, w_hi) with purged tail h_bars
    feats = np.column_stack([f_ema, f_rsi, ret6, ret24, f_brk, f_vol]).astype(np.float64)
    w_starts = np.array([dev_start + w * win_len for w in range(n_win)], dtype=np.int32)
    w_ends = np.array([dev_start + (w + 1) * win_len - h_bars for w in range(n_win)], dtype=np.int32)

    # Vault also partitioned into 25 chronological windows for OOS Sharpe measurement
    v_nwin = 25
    v_wlen = (vault_end - vault_start) // v_nwin
    vw_starts = np.array([vault_start + w * v_wlen for w in range(v_nwin)], dtype=np.int32)
    vw_ends = np.array([vault_start + (w + 1) * v_wlen - h_bars for w in range(v_nwin)], dtype=np.int32)

    _BTC_CACHE = {
        "feats": feats,
        "f_atr": f_atr.astype(np.float64),
        "fwd_ret": fwd_ret.astype(np.float64),
        "w_starts": w_starts,
        "w_ends": w_ends,
        "vw_starts": vw_starts,
        "vw_ends": vw_ends,
        "h_bars": h_bars,
        "fee_pct": 0.06,  # 6.0 bps round-trip fee in percent units
        "dev_last_label_ts": str(dev_last_label_ts),
        "vault_first_open_ts": str(vault_first_open_ts),
    }
    return _BTC_CACHE


@njit(cache=True)
def _eval_btc_windows_numba(
    feats: np.ndarray,
    f_atr: np.ndarray,
    fwd_ret: np.ndarray,
    w_starts: np.ndarray,
    w_ends: np.ndarray,
    subset_idx: np.ndarray,
    theta: np.ndarray,
    h_bars: int,
    fee_pct: float,
) -> np.ndarray:
    m_sub = len(subset_idx)
    out = np.empty(m_sub, dtype=np.float64)
    w0, w1, w2, w3, w4, w5 = theta[0], theta[1], theta[2], theta[3], theta[4], theta[5]
    thresh = abs(theta[6]) + 0.15
    atr_min = theta[7]
    for k in range(m_sub):
        wi = subset_idx[k]
        lo = w_starts[wi]
        hi = w_ends[wi]
        pnl = 0.0
        trades = 0
        t = lo
        while t < hi:
            if f_atr[t] >= atr_min:
                sig = (
                    w0 * feats[t, 0]
                    + w1 * feats[t, 1]
                    + w2 * feats[t, 2]
                    + w3 * feats[t, 3]
                    + w4 * feats[t, 4]
                    + w5 * feats[t, 5]
                )
                if sig > thresh:
                    pnl += fwd_ret[t] - fee_pct
                    trades += 1
                    t += h_bars  # Strict non-overlapping cooldown >= h_bars
                    continue
                elif sig < -thresh:
                    pnl += -fwd_ret[t] - fee_pct
                    trades += 1
                    t += h_bars
                    continue
            t += 1
        # Anti-0-trade trap: mild inactivity penalty prevents dead strategies scoring Sharpe=0
        out[k] = pnl if trades >= 1 else -0.05
    return out


class BtcWalkForwardDomain:
    name = "btcusdt_1h_wf"
    n_buckets = 100
    aggregation = "sharpe"
    maximize = True
    chronological = True

    def __init__(self, seed: int):
        self.seed = seed
        self.data = _load_btc_features()
        rng = np.random.default_rng(seed)
        # Baseline: naive momentum
        self.baseline = np.array([0.8, 0.0, 0.2, 0.2, 0.0, 0.0, 0.6, 0.5], dtype=np.float64)
        self.preset_perm = rng.permutation(8).tolist()
        self.directions = {
            f"dir_{i}": self._make_init(i, _det_rng(f"BTC|{seed}|init|{i}")) for i in range(8)
        }

    def eval_slice(self, state: np.ndarray, idxs: Sequence[int]) -> List[float]:
        sub = np.asarray(idxs, dtype=np.int32)
        d = self.data
        res = _eval_btc_windows_numba(
            d["feats"], d["f_atr"], d["fwd_ret"], d["w_starts"], d["w_ends"],
            sub, np.asarray(state, dtype=np.float64), d["h_bars"], d["fee_pct"],
        )
        return [float(v) for v in res]

    def eval_blind_vault(self, state: np.ndarray) -> Dict[str, Any]:
        d = self.data
        sub = np.arange(len(d["vw_starts"]), dtype=np.int32)
        vals = _eval_btc_windows_numba(
            d["feats"], d["f_atr"], d["fwd_ret"], d["vw_starts"], d["vw_ends"],
            sub, np.asarray(state, dtype=np.float64), d["h_bars"], d["fee_pct"],
        )
        sh = float(np.mean(vals) / max(float(np.std(vals, ddof=1)), 1e-9))
        base_vals = _eval_btc_windows_numba(
            d["feats"], d["f_atr"], d["fwd_ret"], d["vw_starts"], d["vw_ends"],
            sub, self.baseline, d["h_bars"], d["fee_pct"],
        )
        base_sh = float(np.mean(base_vals) / max(float(np.std(base_vals, ddof=1)), 1e-9))
        return {
            "vault_sharpe": round(sh, 4),
            "baseline_vault_sharpe": round(base_sh, 4),
            "delta_vs_baseline": round(sh - base_sh, 4),
            "vault_mean_ret_pct": round(float(np.mean(vals)), 4),
        }

    def _make_init(self, idx: int, rng: np.random.Generator) -> np.ndarray:
        presets = [
            np.array([1.0, 0.0, 0.3, 0.2, 0.3, 0.1, 0.7, 0.6]),     # Trend follower
            np.array([-0.4, -1.2, -0.3, 0.0, -0.6, 0.2, 0.8, 0.5]), # Mean reversion
            np.array([0.2, -0.8, 0.0, 0.5, -0.4, 0.4, 0.9, 0.8]),   # Pullback in trend
            np.array([0.0, 0.0, 0.6, 0.4, 0.8, 0.5, 1.0, 0.9]),     # Breakout + volume
            np.array([-0.8, 0.6, -0.2, -0.4, 0.2, -0.3, 0.5, 0.4]), # Contrarian
            np.array([0.5, -0.5, 0.2, -0.2, 0.3, 0.3, 0.6, 0.7]),   # Hybrid balanced
            np.array([0.0, -1.5, -0.5, -0.2, -0.8, 0.0, 1.2, 0.3]), # Deep oversold fade
            np.array([1.2, 0.4, 0.5, 0.6, 0.5, 0.2, 1.1, 1.0]),     # High-vol momentum
        ]
        st = presets[self.preset_perm[idx % 8]].copy() + rng.normal(0.0, 0.30, size=8)
        st[6] = float(np.clip(st[6], 0.1, 3.0))
        st[7] = float(np.clip(st[7], 0.0, 2.0))
        return st

    def mutate(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        cand = np.asarray(state, dtype=np.float64).copy()
        k = int(rng.integers(1, 5))
        dims = rng.choice(8, size=k, replace=False)
        cand[dims] += rng.normal(0.0, float(rng.uniform(0.15, 0.45)), size=k)
        cand[6] = float(np.clip(cand[6], 0.1, 3.5))
        cand[7] = float(np.clip(cand[7], 0.0, 2.2))
        return cand

    def restart(self, rng: np.random.Generator) -> np.ndarray:
        return self._make_init(int(rng.integers(0, 8)), rng)

    def crossover(self, u: EvalTrace, v: EvalTrace) -> np.ndarray:
        child = 0.5 * (u.candidate + v.candidate)
        child[6] = float(np.clip(child[6], 0.1, 3.5))
        child[7] = float(np.clip(child[7], 0.0, 2.2))
        return child


# =============================================================================
# Domain 5: Modular Multi-Regime Routing (M=100, Zero-Oracle Stump Crossover)
# =============================================================================


class ModularRoutingDomain:
    name = "modular_routing"
    n_buckets = 100
    aggregation = "mean"
    maximize = True
    chronological = False

    def __init__(self, seed: int):
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.X = rng.normal(0.0, 1.0, size=(self.n_buckets, 4))
        # Nonlinear 2-regime ground truth on feature dim 0 (hidden from crossover!)
        split_thr = float(rng.uniform(-0.25, 0.25))
        y_hi = 2.2 * self.X[:, 1] - 1.6 * self.X[:, 2] + 0.7 * self.X[:, 3]
        y_lo = -1.9 * self.X[:, 1] + 1.8 * self.X[:, 2] - 0.6 * self.X[:, 3]
        self.y = np.where(self.X[:, 0] >= split_thr, y_hi, y_lo) + rng.normal(0.0, 0.15, size=self.n_buckets)
        # Untouched held-out OOS test set (N=500) to verify zero overfitting of decision-stump routing!
        self.X_test = rng.normal(0.0, 1.0, size=(500, 4))
        yt_hi = 2.2 * self.X_test[:, 1] - 1.6 * self.X_test[:, 2] + 0.7 * self.X_test[:, 3]
        yt_lo = -1.9 * self.X_test[:, 1] + 1.8 * self.X_test[:, 2] - 0.6 * self.X_test[:, 3]
        self.y_test = np.where(self.X_test[:, 0] >= split_thr, yt_hi, yt_lo) + rng.normal(0.0, 0.15, size=500)
        self.baseline = {"kind": "linear", "w": np.zeros(4, dtype=np.float64)}
        self.preset_perm = rng.permutation(8).tolist()
        self.directions = {
            f"dir_{i}": self._make_init(i, _det_rng(f"MOD|{seed}|init|{i}")) for i in range(8)
        }

    def _predict_sub(self, cand: Dict[str, Any], sub_x: np.ndarray) -> np.ndarray:
        if cand["kind"] == "linear":
            return sub_x @ cand["w"]
        mask = sub_x[:, int(cand["dim"])] >= float(cand["thresh"])
        return np.where(mask, self._predict_sub(cand["hi"], sub_x), self._predict_sub(cand["lo"], sub_x))

    def eval_oos(self, cand: Dict[str, Any]) -> float:
        pred = self._predict_sub(cand, self.X_test)
        return float(-np.mean((pred - self.y_test) ** 2))

    def eval_slice(self, cand: Dict[str, Any], idxs: Sequence[int]) -> List[float]:
        arr_i = np.asarray(idxs, dtype=np.int32)
        pred = self._predict_sub(cand, self.X[arr_i])
        err = (pred - self.y[arr_i]) ** 2
        return [float(-e) for e in err]

    def _make_init(self, idx: int, rng: np.random.Generator) -> Dict[str, Any]:
        presets = [
            np.array([0.0, 1.8, -1.2, 0.5]),   # Pos-regime specialist
            np.array([0.0, -1.5, 1.4, -0.4]),  # Neg-regime specialist
            np.array([0.2, 0.4, -0.3, 0.2]),   # Weak compromise
            np.array([-0.2, -0.4, 0.3, -0.2]), # Weak compromise 2
            np.array([0.0, 2.0, -1.0, 0.2]),   # Pos-regime variant
            np.array([0.0, -1.7, 1.2, -0.3]),  # Neg-regime variant
            np.array([0.5, 0.0, 0.0, 0.8]),    # Noise direction
            np.array([-0.5, 0.5, 0.5, -0.5]),  # Noise direction 2
        ]
        w = presets[self.preset_perm[idx % 8]].copy() + rng.normal(0.0, 0.35, size=4)
        return {"kind": "linear", "w": w}

    def mutate(self, cand: Dict[str, Any], rng: np.random.Generator) -> Dict[str, Any]:
        scale = float(rng.uniform(0.12, 0.40))
        if cand["kind"] == "linear":
            return {"kind": "linear", "w": cand["w"] + rng.normal(0.0, scale, size=4)}
        return {
            "kind": "routed",
            "dim": cand["dim"],
            "thresh": float(cand["thresh"] + rng.normal(0.0, 0.12)),
            "hi": self.mutate(cand["hi"], rng),
            "lo": self.mutate(cand["lo"], rng),
        }

    def restart(self, rng: np.random.Generator) -> Dict[str, Any]:
        return self._make_init(int(rng.integers(0, 8)), rng)

    def crossover(self, u: EvalTrace, v: EvalTrace) -> Dict[str, Any]:
        """
        ZERO-ORACLE decision-stump routing synthesis:
        learns `(dim, thresh)` strictly from observed `X[common]` and cached parent
        scores `u.cached` vs `v.cached` (never reads hidden ground truth!).
        Composes full parent predictors cleanly (supports linear or routed parents).
        """
        common = sorted(set(u.cached.keys()) & set(v.cached.keys()))
        uc = np.array([u.cached[i] for i in common], dtype=np.float64)
        vc = np.array([v.cached[i] for i in common], dtype=np.float64)
        xc = self.X[common]

        best_val = -1e30
        best_rule = (0, 0.0, u.candidate, v.candidate)
        for dim in range(4):
            qs = np.quantile(xc[:, dim], [0.2, 0.35, 0.5, 0.65, 0.8])
            for thr in qs:
                mask = xc[:, dim] >= thr
                s_uv = float(np.sum(np.where(mask, uc, vc)))
                if s_uv > best_val:
                    best_val = s_uv
                    best_rule = (dim, float(thr), u.candidate, v.candidate)
                s_vu = float(np.sum(np.where(mask, vc, uc)))
                if s_vu > best_val:
                    best_val = s_vu
                    best_rule = (dim, float(thr), v.candidate, u.candidate)
        return {
            "kind": "routed",
            "dim": best_rule[0],
            "thresh": best_rule[1],
            "hi": best_rule[2],
            "lo": best_rule[3],
        }


# =============================================================================
# Competitors (All share exact budget B=24.0 incl. 1.0 baseline eval & same ops)
# =============================================================================


def _full_eval(dom: Any, cand: Any) -> Tuple[float, List[float]]:
    vals = dom.eval_slice(cand, list(range(dom.n_buckets)))
    cfg = RaceConfig(n_buckets=dom.n_buckets, aggregation=dom.aggregation, maximize=dom.maximize)
    return aggregate_scores(vals, cfg), vals


def run_widest_first(dom: Any, seed: int, budget: float = 24.0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + 111)
    cost = 1.0
    best_sc, _ = _full_eval(dom, dom.baseline)
    best_cand = dom.baseline
    for _, cand in dom.directions.items():
        if cost + 1.0 > budget + 1e-9:
            break
        sc, _ = _full_eval(dom, cand)
        cost += 1.0
        if sc > best_sc:
            best_sc, best_cand = sc, cand
    while cost + 1.0 <= budget + 1e-9:
        cand = dom.restart(rng)
        sc, _ = _full_eval(dom, cand)
        cost += 1.0
        if sc > best_sc:
            best_sc, best_cand = sc, cand
    assert cost <= budget + 1e-9
    return {"best_score": best_sc, "best_cand": best_cand, "cost": round(cost, 4)}


def run_portfolio_baseline(
    dom: Any,
    seed: int,
    budget: float = 24.0,
    use_v8_sentinel: bool = False,
    use_fixed_xo: bool = False,
    n_init_roots: int = 6,
) -> Dict[str, Any]:
    """
    Fair online portfolio control (configurable 6-root or full 8-root opening,
    optional legacy v8 single-shot 5% Sentinel, optional fixed-cadence Crossover).
    Spends 1.0 on baseline + opens `n_init_roots` initial directions + deepens top active branches.
    """
    rng = np.random.default_rng(seed + 222)
    cost = 1.0
    base_sc, base_vals = _full_eval(dom, dom.baseline)
    best_sc, best_cand = base_sc, dom.baseline

    sentinel = (
        WaldMicroSentinel(
            adv_frac=0.025,
            strat_frac=0.025,
            gamma_lcb=1.96,
            tol_margin=0.0 if dom.aggregation == "min" else 0.05,
            noise_regime="stochastic" if dom.chronological else "deterministic",
        )
        if use_v8_sentinel
        else None
    )

    branches: List[Dict[str, Any]] = []
    dir_list = list(dom.directions.items())
    for b_idx in range(min(n_init_roots, len(dir_list))):
        if cost + 1.0 > budget + 1e-9:
            break
        cid, cand = dir_list[b_idx]
        sc, vals = _full_eval(dom, cand)
        cost += 1.0
        if sc > best_sc:
            best_sc, best_cand = sc, cand
        branches.append({"id": cid, "cand": cand, "score": sc, "vals": vals, "stag": 0.0})

    next_d = len(branches)
    turn = 0
    used_xo: set = set()
    full_evals = 1 + len(branches)
    last_xo_fe = -1

    while cost + 1.0 <= budget + 1e-9:
        # Optional naive fixed-cadence crossover control (same dom.crossover operator, no bandit/racing)
        if (
            use_fixed_xo
            and len(branches) >= 2
            and full_evals >= len(branches) + 2
            and (full_evals - len(branches)) % 3 == 0
            and full_evals != last_xo_fe
        ):
            last_xo_fe = full_evals
            sorted_br = sorted(branches, key=lambda b: b["score"], reverse=True)
            pair = None
            for i in range(len(sorted_br)):
                for j in range(i + 1, len(sorted_br)):
                    key = (min(sorted_br[i]["id"], sorted_br[j]["id"]), max(sorted_br[i]["id"], sorted_br[j]["id"]))
                    if key not in used_xo:
                        used_xo.add(key)
                        pair = (sorted_br[i], sorted_br[j])
                        break
                if pair is not None:
                    break
            if pair is not None:
                bu, bv = pair
                tu = EvalTrace(cid=bu["id"], candidate=bu["cand"], n_buckets=dom.n_buckets, cached={k: float(v) for k, v in enumerate(bu["vals"])}, score=bu["score"])
                tv = EvalTrace(cid=bv["id"], candidate=bv["cand"], n_buckets=dom.n_buckets, cached={k: float(v) for k, v in enumerate(bv["vals"])}, score=bv["score"])
                xo_cand = dom.crossover(tu, tv)
                sc, vals = _full_eval(dom, xo_cand)
                cost += 1.0
                full_evals += 1
                if sc > best_sc:
                    best_sc, best_cand = sc, xo_cand
                if sc > min(bu["score"], bv["score"]):
                    branches.append({"id": f"fxo_{full_evals}", "cand": xo_cand, "score": sc, "vals": vals, "stag": 0.0})
                continue

        active = [b for b in branches if b["stag"] < 6.0]
        if not active:
            if next_d < len(dir_list):
                cid, cand = dir_list[next_d]
                next_d += 1
            else:
                cid, cand = f"rst_{turn}", dom.restart(rng)
            sc, vals = _full_eval(dom, cand)
            cost += 1.0
            full_evals += 1
            if sc > best_sc:
                best_sc, best_cand = sc, cand
            branches.append({"id": cid, "cand": cand, "score": sc, "vals": vals, "stag": 0.0})
            continue

        active.sort(key=lambda b: b["score"], reverse=True)
        turn += 1
        br = active[0] if (turn % 3 != 0 or len(active) < 2) else active[1]
        cand = dom.mutate(br["cand"], rng)

        if sentinel is not None:
            p_node = Node(id=br["id"], parent_id="root", branch=0, attempt=1, score=br["score"], bucket_scores=br["vals"])
            c_node = Node(id=f"c_{turn}", parent_id=br["id"], branch=0, attempt=2, score=None)
            agg_v8 = "min" if dom.aggregation == "min" else "mean"
            gate = sentinel.evaluate_gate(
                parent_node=p_node,
                child_node=c_node,
                parent_pointwise_scores=br["vals"],
                eval_slice_fn=lambda idxs: dom.eval_slice(cand, idxs),
                aggregation=agg_v8,
            )
            if gate["aborted"]:
                sc_cost = float(gate["cost_spent"])
                cost += sc_cost
                br["stag"] += sc_cost
                continue

        sc, vals = _full_eval(dom, cand)
        cost += 1.0
        full_evals += 1
        if sc > br["score"] + 1e-9:
            br["cand"], br["score"], br["vals"], br["stag"] = cand, sc, vals, 0.0
            if sc > best_sc:
                best_sc, best_cand = sc, cand
        else:
            br["stag"] += 1.0

    assert cost <= budget + 1e-9
    return {"best_score": best_sc, "best_cand": best_cand, "cost": round(cost, 4)}


def run_arena_v9(dom: Any, seed: int, budget: float = 24.0, enable_crossover: bool = True) -> Dict[str, Any]:
    spec = ArenaSpec(
        task_name=f"{dom.name}_s{seed}",
        baseline=dom.baseline,
        directions=dom.directions,
        evaluate_slice=dom.eval_slice,
        n_buckets=dom.n_buckets,
        aggregation=dom.aggregation,
        maximize=dom.maximize,
        chronological=dom.chronological,
        mutate=dom.mutate,
        crossover=dom.crossover if enable_crossover else None,
        restart=dom.restart,
        blind_vault_eval=dom.eval_blind_vault if hasattr(dom, "eval_blind_vault") else None,
    )
    rep = Arena(spec, seed=seed + 333).run(budget=budget, batch_size=4, noise_probes=1)
    assert rep["cost_spent"] <= budget + 1e-6, f"Arena budget overrun: {rep['cost_spent']}"
    out: Dict[str, Any] = {
        "best_score": float(rep["champion_score"]),
        "best_cand": rep["champion_candidate"],
        "cost": float(rep["cost_spent"]),
        "bandit": rep["bandit"],
        "l2_audit": rep.get("l2_audit", {}),
        "winner_tag": rep["directions"][0]["tag"] if rep.get("directions") else "UNKNOWN",
    }
    return out


def run_l0_screening_check(dom: Any, seed: int) -> Dict[str, Any]:
    """Sub-benchmark 1: L0 CRN Batch-Racing (keep_final=1) vs Brute-Force 8.0 full evals."""
    full_scores = {cid: _full_eval(dom, cand)[0] for cid, cand in dom.directions.items()}
    sorted_true = sorted(full_scores.items(), key=lambda kv: kv[1], reverse=True)
    true_top1_id, true_top1_sc = sorted_true[0]
    true_top2_ids = {sorted_true[0][0], sorted_true[1][0]}

    cfg = RaceConfig(
        n_buckets=dom.n_buckets,
        aggregation=dom.aggregation,
        maximize=dom.maximize,
        keep_final=1,
        seed=seed + 777,
    )
    racer = Racer(dom.eval_slice, cfg)
    res = racer.race_batch(list(dom.directions.items()), incumbent=None)
    win_id = res.winner.cid if res.winner is not None else ""
    win_sc = full_scores.get(win_id, -1e9)
    savings_pct = 100.0 * (res.full_equiv_saved / float(len(dom.directions)))
    return {
        "cost": res.cost_spent,
        "savings_pct": savings_pct,
        "top1_hit": 1.0 if (win_id == true_top1_id or abs(win_sc - true_top1_sc) <= 1e-9) else 0.0,
        "top2_hit": 1.0 if win_id in true_top2_ids else 0.0,
    }


# =============================================================================
# Main 5-Domain Runner & Acceptance Gate Evaluator
# =============================================================================


def main() -> int:
    ap = argparse.ArgumentParser(description="Lean-DAG-RSI v9 Strict 5-Domain Universal Gate")
    ap.add_argument("--smoke", action="store_true", help="Fast 3-seed smoke tracer")
    ap.add_argument(
        "--out",
        default=os.path.join(REPO_ROOT, "benchmarks", "benchmark_arena_v9_5domains.json"),
    )
    args = ap.parse_args()

    t0 = time.perf_counter()
    n_seeds = 3 if args.smoke else 20
    budget = 24.0

    # Warm up Numba JIT & verify BTCUSDT bit-for-bit slice parity + chronological purge
    _w0 = WeibullDomain(1)
    _ = _w0.eval_slice(_w0.baseline, [0, 1])
    _b0 = BtcWalkForwardDomain(1)
    s_first = _b0.eval_slice(_b0.baseline, list(range(50)))
    s_second = _b0.eval_slice(_b0.baseline, list(range(50, 100)))
    s_all = _b0.eval_slice(_b0.baseline, list(range(100)))
    max_diff = float(np.max(np.abs(np.array(s_first + s_second) - np.array(s_all))))
    assert max_diff < 1e-12, f"BTCUSDT slice parity failed: {max_diff}"
    print(
        f"[INFO] Mode={'SMOKE' if args.smoke else 'FULL'} (n_seeds={n_seeds}, B={budget}) "
        f"| JIT+BTC parity OK (max_diff={max_diff:.1e}, dev_end={_b0.data['dev_last_label_ts']} < vault_start={_b0.data['vault_first_open_ts']})",
        flush=True,
    )

    domain_classes = [
        (HeilbronnDomain, 1000),
        (WeibullDomain, 2000),
        (RamseyDomain, 3000),
        (BtcWalkForwardDomain, 4000),
        (ModularRoutingDomain, 5000),
    ]

    report: Dict[str, Any] = {
        "mode": "smoke" if args.smoke else "full",
        "n_seeds": n_seeds,
        "budget": budget,
        "btc_split": {
            "dev_last_label_ts": _b0.data["dev_last_label_ts"],
            "vault_first_open_ts": _b0.data["vault_first_open_ts"],
            "slice_parity_max_diff": max_diff,
        },
        "domains": {},
    }

    p_vs_port: List[float] = []
    p_noxo_vs_port8: List[float] = []
    p_v9_vs_fxo6: List[float] = []
    p_v9_vs_fxo8: List[float] = []
    dom_order: List[str] = []

    for dcls, base_seed in domain_classes:
        td = time.perf_counter()
        l0_runs = []
        strat_keys = (
            "WidestFirst",
            "Portfolio_Baseline",
            "Portfolio_8Root",
            "Arena_v9_NoXO",
            "Portfolio_FixedXO",
            "Portfolio_8Root_FixedXO",
            "SingleStage_Sentinel_v8",
            "Arena_v9",
        )
        strat_scores: Dict[str, List[float]] = {k: [] for k in strat_keys}
        strat_costs: Dict[str, List[float]] = {k: [] for k in strat_keys}
        bandit_shares: Dict[str, List[float]] = {"mutate": [], "crossover": [], "explore": []}
        vault_scores: Dict[str, List[float]] = {k: [] for k in strat_keys}
        oos_scores: Dict[str, List[float]] = {k: [] for k in strat_keys}
        btc_overfit_flags = 0

        for i in range(n_seeds):
            s = base_seed + i
            dom = dcls(s)
            l0_runs.append(run_l0_screening_check(dom, s))

            res_map = {
                "WidestFirst": run_widest_first(dom, s, budget=budget),
                "Portfolio_Baseline": run_portfolio_baseline(dom, s, budget=budget, use_v8_sentinel=False, use_fixed_xo=False, n_init_roots=6),
                "Portfolio_8Root": run_portfolio_baseline(dom, s, budget=budget, use_v8_sentinel=False, use_fixed_xo=False, n_init_roots=8),
                "Arena_v9_NoXO": run_arena_v9(dom, s, budget=budget, enable_crossover=False),
                "Portfolio_FixedXO": run_portfolio_baseline(dom, s, budget=budget, use_v8_sentinel=False, use_fixed_xo=True, n_init_roots=6),
                "Portfolio_8Root_FixedXO": run_portfolio_baseline(dom, s, budget=budget, use_v8_sentinel=False, use_fixed_xo=True, n_init_roots=8),
                "SingleStage_Sentinel_v8": run_portfolio_baseline(dom, s, budget=budget, use_v8_sentinel=True, use_fixed_xo=False, n_init_roots=6),
                "Arena_v9": run_arena_v9(dom, s, budget=budget, enable_crossover=True),
            }

            for k, res in res_map.items():
                strat_scores[k].append(float(res["best_score"]))
                strat_costs[k].append(float(res["cost"]))
                if dcls is BtcWalkForwardDomain:
                    if k in ("Arena_v9", "Arena_v9_NoXO") and "blind_vault" in res.get("l2_audit", {}):
                        vault_scores[k].append(float(res["l2_audit"]["blind_vault"]["vault_sharpe"]))
                        if k == "Arena_v9" and res.get("winner_tag") == "OVERFIT_RISK":
                            btc_overfit_flags += 1
                    else:
                        guard = BlindVaultGuard(dom.eval_blind_vault, max_calls=1)
                        vrep = guard.evaluate_once(res["best_cand"])
                        vault_scores[k].append(float(vrep["vault_sharpe"]))
                if dcls is ModularRoutingDomain:
                    oos_scores[k].append(dom.eval_oos(res["best_cand"]))

            for arm in ("mutate", "crossover", "explore"):
                bandit_shares[arm].append(float(res_map["Arena_v9"]["bandit"][arm]["cost_share"]))

        port_arr = strat_scores["Portfolio_Baseline"]
        port8_arr = strat_scores["Portfolio_8Root"]
        fxo6_arr = strat_scores["Portfolio_FixedXO"]
        fxo8_arr = strat_scores["Portfolio_8Root_FixedXO"]
        s_v8_arr = strat_scores["SingleStage_Sentinel_v8"]
        w_arr = strat_scores["WidestFirst"]
        noxo_arr = strat_scores["Arena_v9_NoXO"]
        a_v9_arr = strat_scores["Arena_v9"]

        comp_vs_port = {
            k: paired_stats(strat_scores[k], port_arr, seed=base_seed + idx)
            for idx, k in enumerate(strat_keys)
        }
        for k in strat_keys:
            comp_vs_port[k]["mean_cost"] = round(float(np.mean(strat_costs[k])), 3)
            if dcls is BtcWalkForwardDomain:
                comp_vs_port[k]["blind_vault_mean_sharpe"] = round(float(np.mean(vault_scores[k])), 4)
                comp_vs_port[k]["blind_vault_median_sharpe"] = round(float(np.median(vault_scores[k])), 4)
            if dcls is ModularRoutingDomain:
                comp_vs_port[k]["oos_mean_score"] = round(float(np.mean(oos_scores[k])), 4)
                comp_vs_port[k]["oos_median_score"] = round(float(np.median(oos_scores[k])), 4)

        # Equal-operator & full Zero-Harm pairwise comparisons
        v9_vs_all_controls = {
            "WidestFirst": paired_stats(a_v9_arr, w_arr, seed=base_seed + 101),
            "Portfolio_Baseline": comp_vs_port["Arena_v9"],
            "Portfolio_8Root": paired_stats(a_v9_arr, port8_arr, seed=base_seed + 102),
            "Portfolio_FixedXO": paired_stats(a_v9_arr, fxo6_arr, seed=base_seed + 103),
            "Portfolio_8Root_FixedXO": paired_stats(a_v9_arr, fxo8_arr, seed=base_seed + 104),
            "SingleStage_Sentinel_v8": paired_stats(a_v9_arr, s_v8_arr, seed=base_seed + 105),
        }
        noxo_vs_port6 = paired_stats(noxo_arr, port_arr, seed=base_seed + 201)
        noxo_vs_port8 = paired_stats(noxo_arr, port8_arr, seed=base_seed + 202)
        oos_v9_vs_fxo8 = (
            paired_stats(oos_scores["Arena_v9"], oos_scores["Portfolio_8Root_FixedXO"], seed=base_seed + 301)
            if dcls is ModularRoutingDomain
            else None
        )

        l0_summary = {
            "mean_cost": round(float(np.mean([r["cost"] for r in l0_runs])), 3),
            "mean_savings_pct": round(float(np.mean([r["savings_pct"] for r in l0_runs])), 2),
            "top1_accuracy_pct": round(100.0 * float(np.mean([r["top1_hit"] for r in l0_runs])), 1),
            "top2_accuracy_pct": round(100.0 * float(np.mean([r["top2_hit"] for r in l0_runs])), 1),
        }
        bandit_mean = {
            arm: round(100.0 * float(np.mean(vals)), 1) for arm, vals in bandit_shares.items()
        }

        p_vs_port.append(comp_vs_port["Arena_v9"]["wilcoxon_p"])
        p_noxo_vs_port8.append(noxo_vs_port8["wilcoxon_p"])
        p_v9_vs_fxo6.append(v9_vs_all_controls["Portfolio_FixedXO"]["wilcoxon_p"])
        p_v9_vs_fxo8.append(v9_vs_all_controls["Portfolio_8Root_FixedXO"]["wilcoxon_p"])
        dom_order.append(dcls.name)

        dom_entry: Dict[str, Any] = {
            "aggregation": dcls.aggregation,
            "n_buckets": dcls.n_buckets,
            "l0_screening": l0_summary,
            "vs_Portfolio_Baseline": comp_vs_port,
            "Arena_v9_vs_all_controls": v9_vs_all_controls,
            "EqualOp_NoXO_vs_Port6": noxo_vs_port6,
            "EqualOp_NoXO_vs_Port8": noxo_vs_port8,
            "Arena_v9_bandit_shares_pct": bandit_mean,
            "elapsed_sec": round(time.perf_counter() - td, 2),
        }
        if dcls is BtcWalkForwardDomain:
            dom_entry["btc_arena_overfit_risk_flags"] = f"{btc_overfit_flags}/{n_seeds}"
        if oos_v9_vs_fxo8 is not None:
            dom_entry["ModularRouting_OOS_v9_vs_FXO8"] = oos_v9_vs_fxo8
        report["domains"][dcls.name] = dom_entry

        av9 = comp_vs_port["Arena_v9"]
        vfx8 = v9_vs_all_controls["Portfolio_8Root_FixedXO"]
        print(
            f"  [{dcls.name:16s}] ({time.perf_counter() - td:.2f}s) | "
            f"L0: save={l0_summary['mean_savings_pct']:.1f}% top1={l0_summary['top1_accuracy_pct']:.1f}% | "
            f"NoXO(v9={noxo_vs_port8['mean']:.3f} vs P8={noxo_vs_port8['control_mean']:.3f}, p={noxo_vs_port8['wilcoxon_p']:.4f}) | "
            f"Full(v9={av9['mean']:.3f} vs FXO8={vfx8['control_mean']:.3f}, d={vfx8['delta_mean']:+.3f}, p={vfx8['wilcoxon_p']:.4f}) "
            f"| shares={bandit_mean}",
            flush=True,
        )

    # Compute Holm-Bonferroni for ALL 3 clean lenses:
    #   Lens 1: Arena_v9 vs Portfolio_Baseline (original pre-registered lens)
    #   Lens 2 (Equal-Op, NO XO): Arena_v9_NoXO vs Portfolio_8Root (pure Racing + Bandit!)
    #   Lens 3 (Equal-Op, WITH XO): Arena_v9 vs Portfolio_8Root_FixedXO & Portfolio_FixedXO
    def _tally_holm(p_list: List[float], stat_getter) -> Dict[str, Any]:
        hp = holm_bonferroni(p_list)
        hw, hmn = 0, 0
        for dname, h_val in zip(dom_order, hp):
            st = stat_getter(dname)
            st["holm_p"] = h_val
            if h_val < 0.05 and st["ci95_lo"] > 0.0:
                st["holm_verdict"] = "HOLM_PROVEN_WIN"
                hw += 1
                if report["domains"][dname]["aggregation"] in ("mean", "sharpe"):
                    hmn += 1
            else:
                st["holm_verdict"] = st["verdict"]
        return {"holm_wins": hw, "holm_mean_noisy_wins": hmn, "holm_p": dict(zip(dom_order, hp))}

    lens_port6 = _tally_holm(p_vs_port, lambda dn: report["domains"][dn]["vs_Portfolio_Baseline"]["Arena_v9"])
    lens_noxo8 = _tally_holm(p_noxo_vs_port8, lambda dn: report["domains"][dn]["EqualOp_NoXO_vs_Port8"])
    lens_fxo6 = _tally_holm(p_v9_vs_fxo6, lambda dn: report["domains"][dn]["Arena_v9_vs_all_controls"]["Portfolio_FixedXO"])
    lens_fxo8 = _tally_holm(p_v9_vs_fxo8, lambda dn: report["domains"][dn]["Arena_v9_vs_all_controls"]["Portfolio_8Root_FixedXO"])

    # Strict Zero-Harm across ALL 6 controls x 5 domains = 30 pairs!
    proven_losses_any = []
    for dn in dom_order:
        for ctrl_name, st in report["domains"][dn]["Arena_v9_vs_all_controls"].items():
            if st["verdict"] == "PROVEN_LOSS":
                proven_losses_any.append(f"{dn}|{ctrl_name}")

    mean_l0_save = round(
        float(np.mean([report["domains"][d]["l0_screening"]["mean_savings_pct"] for d in dom_order])), 2
    )
    mean_l0_top1 = round(
        float(np.mean([report["domains"][d]["l0_screening"]["top1_accuracy_pct"] for d in dom_order])), 2
    )
    equal_op_gate_pass = (
        len(proven_losses_any) == 0
        and lens_fxo8["holm_wins"] >= 3
        and lens_fxo8["holm_mean_noisy_wins"] >= 2
        and mean_l0_save >= 40.0
        and mean_l0_top1 >= 85.0
    )

    report["acceptance_gate"] = {
        "zero_harm_all_6_controls_pass": len(proven_losses_any) == 0,
        "proven_losses_any_control": proven_losses_any,
        "lens_vs_Portfolio_Baseline": lens_port6,
        "lens_EqualOp_NoXO_vs_Port8": lens_noxo8,
        "lens_EqualOp_Full_vs_FXO6": lens_fxo6,
        "lens_EqualOp_Full_vs_FXO8": lens_fxo8,
        "mean_l0_savings_pct": mean_l0_save,
        "mean_l0_top1_accuracy_pct": mean_l0_top1,
        "equal_op_gate_pass": equal_op_gate_pass,
    }
    report["elapsed_seconds"] = round(time.perf_counter() - t0, 2)

    print(
        f"\n=== 5-DOMAIN EQUAL-OPERATOR GATE SUMMARY ({report['elapsed_seconds']:.2f}s) ===\n"
        f"  Zero-Harm (ALL 6 controls x 5 domains): {'PASS' if not proven_losses_any else 'FAIL'} (losses={proven_losses_any})\n"
        f"  Lens 1 (Full vs Port6):       {lens_port6['holm_wins']}/5 (mean={lens_port6['holm_mean_noisy_wins']}) p={lens_port6['holm_p']}\n"
        f"  Lens 2 (EqualOp NoXO vs P8):  {lens_noxo8['holm_wins']}/5 (mean={lens_noxo8['holm_mean_noisy_wins']}) p={lens_noxo8['holm_p']}\n"
        f"  Lens 3a (EqualOp Full vs FXO6): {lens_fxo6['holm_wins']}/5 (mean={lens_fxo6['holm_mean_noisy_wins']}) p={lens_fxo6['holm_p']}\n"
        f"  Lens 3b (EqualOp Full vs FXO8): {lens_fxo8['holm_wins']}/5 (mean={lens_fxo8['holm_mean_noisy_wins']}) p={lens_fxo8['holm_p']}\n"
        f"  L0 Screening: save={mean_l0_save:.1f}% (>=40%) | top1={mean_l0_top1:.1f}% (>=85%)\n"
        f"  STRICT EQUAL-OP GATE (Lens 3b): {'PASS' if equal_op_gate_pass else 'FAIL'}",
        flush=True,
    )

    if not args.smoke:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report, fh, indent=2)
        print(f"[SAVED] {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
