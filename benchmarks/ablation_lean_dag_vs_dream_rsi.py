"""
Strict Zero-LLM, Zero-Cheat Empirical A/B Ablation:
    Lean-DAG-RSI vs Google Dream-RSI (DynamicPortfolio, OptimalPolicy),
    DeepestFirst (linear), and WidestFirst (best-of-N).

Methodological invariants (hard-enforced):
  1. ZERO synthetic scores: `strict_real_only=True` everywhere; every candidate
     and every crossover child is physically constructed and evaluated by the
     exact deterministic domain objective (`synthetic_nodes == 0.0` asserted).
  2. ZERO LLM calls: pure zero-LLM policy evaluation & equal-compute search.
  3. ZERO Train/Test leakage: Protocol A tunes hyperparameters strictly on the
     Train split (15 trees/domain) and evaluates frozen winners on the untouched
     Held-Out Test split (15 trees/domain).
  4. Equal compute accounting: Protocol A compares at fixed equal probe budgets
     B in {8, 12, 16, 24} plus unbounded monotone V; Protocol B compares live
     online search at strict equal budget B = 24.0 full-eval equivalents with
     exact fractional slice cost accounting for WaldMicroSentinel and off-ledger
     false-negative-rate (FNR) telemetry.
  5. Protocol C tests BackwardSubGoalDecomposer on real hard-threshold dead
     buckets against BOTH a blind binary control AND a direct continuous-margin
     control (testing whether the ladder adds value beyond continuous margins).

Usage:
    python benchmarks/ablation_lean_dag_vs_dream_rsi.py --smoke
    python benchmarks/ablation_lean_dag_vs_dream_rsi.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from itertools import combinations
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "dream_rsi_scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from engine import (  # noqa: E402
    BackwardSubGoalDecomposer,
    DeepestFirst,
    DiscoveryTree,
    DynamicPortfolio,
    LeanDAGPolicy,
    Node,
    OptimalPolicy,
    Problem,
    WaldMicroSentinel,
    WidestFirst,
    World,
    replay,
    select_policy,
)

try:
    from numba import njit
except Exception:  # pragma: no cover

    def njit(*args, **kwargs):  # type: ignore
        def _dec(fn):
            return fn

        return _dec


# =============================================================================
# Statistical Utilities (Bootstrap 95% CI + Two-Sided Wilcoxon Signed-Rank)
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
        # Exact two-sided sign/Wilcoxon lower bound for tiny n_nonzero (never fake p=0.317 for n=1)
        pos = int(np.sum(nonzero > 0))
        neg = int(np.sum(nonzero < 0))
        if pos == 0 or neg == 0:
            p_val = min(1.0, 2.0 * (0.5 ** len(nonzero)))
        else:
            p_val = 1.0
    else:
        try:
            res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
            p_val = float(res.pvalue)
            if not math.isfinite(p_val):
                p_val = 1.0
        except ValueError:
            p_val = 1.0

    verdict = "TIE/NOISE"
    if p_val < 0.05 and ci_lo > 0.0:
        verdict = "PROVEN_WIN"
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


def _det_rng(tag: str) -> np.random.Generator:
    h = hashlib.sha256(tag.encode("utf-8")).digest()
    seed_int = int.from_bytes(h[:8], "little")
    return np.random.default_rng(seed_int)


# =============================================================================
# Domain 1: FunSearch Online 1D Bin Packing (Weibull(3, 45), M=80 instances)
# =============================================================================


@njit(cache=True)
def _eval_binpack_subset_numba(
    items_mat: np.ndarray,
    l2_bounds: np.ndarray,
    subset_idx: np.ndarray,
    theta: np.ndarray,
    capacity: int,
) -> np.ndarray:
    m_sub = len(subset_idx)
    n_items = items_mat.shape[1]
    out_excess = np.empty(m_sub, dtype=np.float64)
    inv_c = 1.0 / float(capacity)

    t0 = theta[0]
    t1 = theta[1]
    t2 = theta[2]
    t3 = theta[3]
    t4 = theta[4]
    t5 = theta[5]
    t6 = theta[6]
    t7 = theta[7]

    bins = np.empty(n_items, dtype=np.int32)
    for k in range(m_sub):
        inst = subset_idx[k]
        n_bins = 0
        for i in range(n_items):
            w = items_mat[inst, i]
            best_j = -1
            best_p = -1e30
            # Score existing open bins that fit item w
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
            # Also evaluate opening a fresh bin (b == capacity)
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
        out_excess[k] = 100.0 * (float(n_bins) - l2) / l2
    return out_excess


class WeibullBinPackDomain:
    name = "weibull_binpack"
    m_buckets = 80
    n_items = 150
    capacity = 100
    sentinel_aggregation = "mean"

    def __init__(self, seed: int):
        self.seed = seed
        rng = np.random.default_rng(seed)
        # Weibull(shape=3, scale=45) clipped to [1, 100], matching FunSearch family
        raw = rng.weibull(3.0, size=(self.m_buckets, self.n_items)) * 45.0
        self.items = np.clip(np.rint(raw), 1, self.capacity).astype(np.int32)
        self.l2_bounds = np.ceil(self.items.sum(axis=1) / float(self.capacity)).astype(
            np.float64
        )
        self.all_idx = np.arange(self.m_buckets, dtype=np.int32)
        self.root_state = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.5], dtype=np.float64)
        root_eval = self.eval_full(self.root_state)
        self.root_excess = np.array(root_eval["excess"], dtype=np.float64)
        self.root_score = float(root_eval["score"])
        self.root_buckets = list(root_eval["bucket_scores"])
        self.preset_perm = rng.permutation(8).tolist()

    def eval_slice(self, state: np.ndarray, idxs: Sequence[int]) -> List[float]:
        sub = np.asarray(idxs, dtype=np.int32)
        exc = _eval_binpack_subset_numba(
            self.items, self.l2_bounds, sub, state.astype(np.float64), self.capacity
        )
        return [float(100.0 - 10.0 * e) for e in exc]

    def eval_full(self, state: np.ndarray) -> Dict[str, Any]:
        exc = _eval_binpack_subset_numba(
            self.items,
            self.l2_bounds,
            self.all_idx,
            state.astype(np.float64),
            self.capacity,
        )
        b_scores = [float(100.0 - 10.0 * e) for e in exc]
        score = float(np.mean(b_scores))
        if hasattr(self, "root_excess"):
            pm = [1 if float(exc[i]) < float(self.root_excess[i]) - 1e-9 else 0 for i in range(self.m_buckets)]
        else:
            pm = [0] * self.m_buckets
        return {
            "score": score,
            "bucket_scores": b_scores,
            "pass_mask": pm,
            "excess": exc,
        }

    def initial_branch_state(self, branch_idx: int, rng: np.random.Generator) -> np.ndarray:
        # 8 distinct heuristic initializations (some strong, some noisy/specialized)
        presets = [
            np.array([1.2, 0.5, 0.0, -0.3, 0.0, 0.0, 0.2, -3.0]),   # Tight Best-Fit
            np.array([0.3, 1.5, 0.5, -0.8, 0.1, 0.2, 0.4, -2.8]),   # Exact-fit + small-rem aversion
            np.array([0.8, 0.2, -0.6, 0.4, -0.2, 0.5, 0.1, -2.2]),  # Quadratic residual
            np.array([0.5, 0.8, 0.2, -1.2, 0.3, -0.4, 0.9, -3.5]),  # Log-residual + strict avoid tiny gap
            np.array([-0.2, 0.1, 0.8, 0.5, 0.4, -0.5, 0.2, -1.5]),  # Weak / wide spread
            np.array([1.0, 0.0, 0.3, -0.5, -0.4, 0.6, 0.3, -2.5]),  # Capacity-biased
            np.array([0.4, 2.0, 0.1, -0.2, 0.0, 0.8, 0.5, -3.2]),   # Exact-match specialist
            np.array([0.6, 0.3, 0.4, 0.0, 0.2, -0.2, 0.6, -2.0]),   # Balanced smooth
        ]
        idx_p = self.preset_perm[branch_idx % len(self.preset_perm)]
        base = presets[idx_p].copy()
        noise = rng.normal(0.0, 0.35, size=8)
        base += noise
        base[7] = min(-0.5, base[7])
        return base

    def mutate(self, state: np.ndarray, step: int, rng: np.random.Generator) -> np.ndarray:
        cand = state.copy()
        scale = 0.45 * (0.85 ** max(0, step - 1))
        # Sparse or dense Gaussian step
        if rng.random() < 0.5:
            k = int(rng.integers(1, 4))
            dims = rng.choice(8, size=k, replace=False)
            cand[dims] += rng.normal(0.0, scale, size=k)
        else:
            cand += rng.normal(0.0, scale * 0.6, size=8)
        cand[7] = min(-0.2, cand[7])
        return cand

    def crossover_state(
        self,
        state_u: np.ndarray,
        buckets_u: Sequence[float],
        state_v: np.ndarray,
        buckets_v: Sequence[float],
    ) -> np.ndarray:
        bu = np.asarray(buckets_u, dtype=np.float64)
        bv = np.asarray(buckets_v, dtype=np.float64)
        # Weight by complementary win count on instances where parents differ
        u_wins = float(np.sum(bu > bv + 1e-6))
        v_wins = float(np.sum(bv > bu + 1e-6))
        tot = max(1.0, u_wins + v_wins)
        alpha = 0.25 + 0.50 * (u_wins / tot)
        child = alpha * state_u + (1.0 - alpha) * state_v
        # Preserve sharp exact-fit bonus if either parent strongly uses it
        child[1] = max(child[1], 0.5 * (state_u[1] + state_v[1]))
        child[7] = min(-0.2, child[7])
        return child


# =============================================================================
# Domain 2: Heilbronn Triangle (n=11 points in unit-area equilateral triangle)
# =============================================================================

_H_TRI_SCALE = math.sqrt(4.0 / math.sqrt(3.0))  # side length for area = 1.0
_H_VERTS = np.array(
    [
        [0.0, 0.0],
        [_H_TRI_SCALE, 0.0],
        [0.5 * _H_TRI_SCALE, 0.5 * math.sqrt(3.0) * _H_TRI_SCALE],
    ],
    dtype=np.float64,
)
_H_N = 11
_H_TRIS = np.array(list(combinations(range(_H_N), 3)), dtype=np.int32)  # (165, 3)

# 6 symmetries of the equilateral triangle (permutations of barycentric coords)
_D3_PERMS = [
    (0, 1, 2),
    (1, 2, 0),
    (2, 0, 1),
    (0, 2, 1),
    (2, 1, 0),
    (1, 0, 2),
]


def _bary_to_xy(bary: np.ndarray) -> np.ndarray:
    return bary @ _H_VERTS


def _project_bary(bary: np.ndarray) -> np.ndarray:
    """Project each row onto the probability simplex {b >= 0, sum(b) = 1}."""
    u = np.sort(bary, axis=1)[:, ::-1]
    cssv = np.cumsum(u, axis=1) - 1.0
    ind = np.arange(1, 4, dtype=np.float64)[None, :]
    cond = u - cssv / ind > 0.0
    rho = np.sum(cond, axis=1) - 1
    theta = cssv[np.arange(bary.shape[0]), rho] / (rho + 1.0)
    return np.maximum(bary - theta[:, None], 0.0)


def _heilbronn_areas(bary: np.ndarray, tri_idx: np.ndarray) -> np.ndarray:
    xy = _bary_to_xy(bary)
    p0 = xy[tri_idx[:, 0]]
    p1 = xy[tri_idx[:, 1]]
    p2 = xy[tri_idx[:, 2]]
    cross = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (
        p2[:, 0] - p0[:, 0]
    )
    return 0.5 * np.abs(cross)


class HeilbronnDomain:
    name = "heilbronn_n11"
    m_buckets = len(_H_TRIS)  # 165
    sentinel_aggregation = "min"

    def __init__(self, seed: int):
        self.seed = seed
        rng = np.random.default_rng(seed)
        # Root: jittered barycentric grid
        raw = rng.dirichlet(np.array([1.2, 1.2, 1.2]), size=_H_N)
        self.root_state = _project_bary(raw)
        root_eval = self.eval_full(self.root_state)
        self.root_score = float(root_eval["score"])
        self.root_buckets = list(root_eval["bucket_scores"])
        self.pass_thresh = float(np.percentile(self.root_buckets, 25))
        self.preset_perm = rng.permutation(4).tolist()

    def eval_slice(self, state: np.ndarray, idxs: Sequence[int]) -> List[float]:
        sub_tris = _H_TRIS[np.asarray(idxs, dtype=np.int32)]
        areas = _heilbronn_areas(state, sub_tris)
        return [float(3000.0 * a) for a in areas]

    def eval_full(self, state: np.ndarray) -> Dict[str, Any]:
        areas = _heilbronn_areas(state, _H_TRIS)
        b_scores = [float(3000.0 * a) for a in areas]
        score = float(min(b_scores))
        thresh = getattr(self, "pass_thresh", float(np.percentile(b_scores, 25)))
        pm = [1 if s >= thresh else 0 for s in b_scores]
        return {
            "score": score,
            "bucket_scores": b_scores,
            "pass_mask": pm,
        }

    def initial_branch_state(self, branch_idx: int, rng: np.random.Generator) -> np.ndarray:
        mode = self.preset_perm[branch_idx % len(self.preset_perm)]
        if mode == 0:
            # Structured perimeter + interior lattice
            pts = np.array(
                [
                    [0.98, 0.01, 0.01],
                    [0.01, 0.98, 0.01],
                    [0.01, 0.01, 0.98],
                    [0.50, 0.49, 0.01],
                    [0.49, 0.01, 0.50],
                    [0.01, 0.50, 0.49],
                    [0.70, 0.15, 0.15],
                    [0.15, 0.70, 0.15],
                    [0.15, 0.15, 0.70],
                    [0.38, 0.32, 0.30],
                    [0.28, 0.39, 0.33],
                ],
                dtype=np.float64,
            )
            pts += rng.normal(0.0, 0.04, size=pts.shape)
            return _project_bary(pts)
        elif mode == 1:
            # Dirichlet uniform
            return _project_bary(rng.dirichlet([1.0, 1.0, 1.0], size=_H_N))
        elif mode == 2:
            # Boundary-biased Dirichlet (stronger corners/edges)
            return _project_bary(rng.dirichlet([0.55, 0.55, 0.55], size=_H_N))
        else:
            # Interior-heavy Dirichlet
            return _project_bary(rng.dirichlet([1.8, 1.8, 1.8], size=_H_N))

    def mutate(self, state: np.ndarray, step: int, rng: np.random.Generator) -> np.ndarray:
        """
        Real worst-triangle repulsion + stochastic perturbation step:
        moves points belonging to the tightest triangles slightly along finite-diff
        ascent + noise (so some mutations genuinely improve and some regress).
        """
        cand = state.copy()
        areas = _heilbronn_areas(cand, _H_TRIS)
        worst_idx = np.argsort(areas)[:4]
        hot_pts = np.unique(_H_TRIS[worst_idx].ravel())
        step_sz = 0.045 * (0.82 ** max(0, step - 1))

        # Half the time apply targeted repulsion on the tightest triangle(s) + noise
        if rng.random() < 0.65:
            t = _H_TRIS[worst_idx[0]]
            xy = _bary_to_xy(cand)
            # Compute exact altitude direction for one randomly chosen vertex of worst tri
            pick = int(rng.integers(0, 3))
            v_i = int(t[pick])
            v_a = int(t[(pick + 1) % 3])
            v_b = int(t[(pick + 2) % 3])
            edge = xy[v_b] - xy[v_a]
            norm_e = max(1e-9, float(np.linalg.norm(edge)))
            perp = np.array([-edge[1] / norm_e, edge[0] / norm_e])
            sign = 1.0 if np.dot(xy[v_i] - xy[v_a], perp) >= 0.0 else -1.0
            delta_xy = sign * perp * step_sz * rng.uniform(0.4, 1.4)
            # Convert small xy displacement into barycentric displacement via least squares
            # xy = b0*V0 + b1*V1 + (1-b0-b1)*V2 -> d_xy = [V0-V2, V1-V2] @ [db0, db1]
            mat = np.column_stack([_H_VERTS[0] - _H_VERTS[2], _H_VERTS[1] - _H_VERTS[2]])
            db01 = np.linalg.solve(mat, delta_xy)
            cand[v_i] += np.array([db01[0], db01[1], -(db01[0] + db01[1])])
            # Also mild jitter on other hot points
            for p_idx in hot_pts:
                if p_idx != v_i:
                    cand[p_idx] += rng.normal(0.0, step_sz * 0.25, size=3)
        else:
            # Broader multi-point random walk
            k = int(rng.integers(2, 5))
            pts = rng.choice(_H_N, size=k, replace=False)
            cand[pts] += rng.normal(0.0, step_sz * 0.7, size=(k, 3))

        return _project_bary(cand)

    def crossover_state(
        self,
        state_u: np.ndarray,
        buckets_u: Sequence[float],
        state_v: np.ndarray,
        buckets_v: Sequence[float],
    ) -> np.ndarray:
        """
        Symmetry-aligned (D_3 x Hungarian) point-set crossover:
        finds best equilateral-triangle symmetry & point matching between u and v,
        then blends points incident to u's worst triangles toward aligned v.
        """
        xy_u = _bary_to_xy(state_u)
        best_cost = 1e30
        best_v_aligned = state_v
        for perm in _D3_PERMS:
            v_perm = state_v[:, list(perm)]
            xy_v = _bary_to_xy(v_perm)
            dmat = np.linalg.norm(xy_u[:, None, :] - xy_v[None, :, :], axis=2)
            row_ind, col_ind = linear_sum_assignment(dmat)
            cost = float(dmat[row_ind, col_ind].sum())
            if cost < best_cost:
                best_cost = cost
                best_v_aligned = v_perm[col_ind]

        bu = np.asarray(buckets_u, dtype=np.float64)
        worst_tris = np.argsort(bu)[:6]
        weak_pts = set(int(p) for p in _H_TRIS[worst_tris].ravel())

        child = state_u.copy()
        for p in range(_H_N):
            if p in weak_pts:
                child[p] = 0.5 * state_u[p] + 0.5 * best_v_aligned[p]
            else:
                child[p] = 0.8 * state_u[p] + 0.2 * best_v_aligned[p]
        return _project_bary(child)


# =============================================================================
# Domain 3: Ramsey Coloring R(4,4) on N=20 (4845 4-cliques -> M=100 blocks)
# =============================================================================

_R_N = 20
_R_EDGES = list(combinations(range(_R_N), 2))
_R_E_COUNT = len(_R_EDGES)  # 190
_R_EDGE_IDX = {e: i for i, e in enumerate(_R_EDGES)}
_R_QUADS_EDGES = np.empty((4845, 6), dtype=np.int32)
for _qi, (_a, _b, _c, _d) in enumerate(combinations(range(_R_N), 4)):
    _R_QUADS_EDGES[_qi, 0] = _R_EDGE_IDX[(_a, _b)]
    _R_QUADS_EDGES[_qi, 1] = _R_EDGE_IDX[(_a, _c)]
    _R_QUADS_EDGES[_qi, 2] = _R_EDGE_IDX[(_a, _d)]
    _R_QUADS_EDGES[_qi, 3] = _R_EDGE_IDX[(_b, _c)]
    _R_QUADS_EDGES[_qi, 4] = _R_EDGE_IDX[(_b, _d)]
    _R_QUADS_EDGES[_qi, 5] = _R_EDGE_IDX[(_c, _d)]

# Partition the 4845 4-cliques into 100 fixed stratified blocks (deterministic order)
_R_M_BLOCKS = 100
_R_BLOCK_SLICES: List[np.ndarray] = []
_perm_q = np.random.default_rng(442026).permutation(len(_R_QUADS_EDGES))
for _b in range(_R_M_BLOCKS):
    _R_BLOCK_SLICES.append(_perm_q[_b::_R_M_BLOCKS])
_R_QUAD_BLOCK_ID = np.empty(len(_R_QUADS_EDGES), dtype=np.int32)
for _b, _arr in enumerate(_R_BLOCK_SLICES):
    _R_QUAD_BLOCK_ID[_arr] = _b


class RamseyR44Domain:
    name = "ramsey_r44_n20"
    m_buckets = _R_M_BLOCKS  # 100
    sentinel_aggregation = "mean"

    def __init__(self, seed: int):
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.root_state = rng.integers(0, 2, size=_R_E_COUNT, dtype=np.int8)
        root_eval = self.eval_full(self.root_state)
        self.root_score = float(root_eval["score"])
        self.root_buckets = list(root_eval["bucket_scores"])
        self.root_block_med = float(np.median(self.root_buckets))
        self.preset_perm = rng.permutation(4).tolist()

    def eval_slice(self, state: np.ndarray, idxs: Sequence[int]) -> List[float]:
        out: List[float] = []
        for b in idxs:
            q_ids = _R_BLOCK_SLICES[int(b)]
            s = state[_R_QUADS_EDGES[q_ids]].sum(axis=1)
            cnt = int(np.sum((s == 0) | (s == 6)))
            out.append(float(-cnt))
        return out

    def eval_full(self, state: np.ndarray) -> Dict[str, Any]:
        s = state[_R_QUADS_EDGES].sum(axis=1)
        mono = (s == 0) | (s == 6)
        total_k4 = int(np.sum(mono))
        block_counts = np.bincount(_R_QUAD_BLOCK_ID, weights=mono.astype(np.int32), minlength=_R_M_BLOCKS)
        b_scores = [float(-int(c)) for c in block_counts]
        score = max(0.0, 100.0 - 0.5 * float(total_k4))
        med = getattr(self, "root_block_med", float(np.median(b_scores)))
        pm = [1 if bs > med else 0 for bs in b_scores]
        return {
            "score": score,
            "bucket_scores": b_scores,
            "pass_mask": pm,
            "total_k4": total_k4,
        }

    def _edge_conflicts(self, state: np.ndarray) -> np.ndarray:
        s = state[_R_QUADS_EDGES].sum(axis=1)
        mono = (s == 0) | (s == 6)
        if not np.any(mono):
            return np.zeros(_R_E_COUNT, dtype=np.int32)
        return np.bincount(_R_QUADS_EDGES[mono].ravel(), minlength=_R_E_COUNT)

    def initial_branch_state(self, branch_idx: int, rng: np.random.Generator) -> np.ndarray:
        mode = self.preset_perm[branch_idx % len(self.preset_perm)]
        if mode == 0:
            # Perturbed circulant coloring (difference set mod 20)
            diff_set = set(rng.choice(range(1, 11), size=5, replace=False).tolist())
            st = np.zeros(_R_E_COUNT, dtype=np.int8)
            for idx, (u, v) in enumerate(_R_EDGES):
                d = min((v - u) % _R_N, (u - v) % _R_N)
                st[idx] = 1 if d in diff_set else 0
            flips = rng.choice(_R_E_COUNT, size=14, replace=False)
            st[flips] ^= 1
            return st
        elif mode == 1:
            # Quadratic-residue-inspired modular coloring
            p = 19
            qr = {(x * x) % p for x in range(1, p)}
            shift = int(rng.integers(0, _R_N))
            st = np.zeros(_R_E_COUNT, dtype=np.int8)
            for idx, (u, v) in enumerate(_R_EDGES):
                d = ((v - u) + shift) % p
                st[idx] = 1 if d in qr else 0
            flips = rng.choice(_R_E_COUNT, size=16, replace=False)
            st[flips] ^= 1
            return st
        elif mode == 2:
            # Balanced random coloring p=0.50
            return rng.integers(0, 2, size=_R_E_COUNT, dtype=np.int8)
        else:
            # Slightly skewed random coloring
            prob = 0.45 if (branch_idx % 2 == 0) else 0.55
            return (rng.random(_R_E_COUNT) < prob).astype(np.int8)

    def mutate(self, state: np.ndarray, step: int, rng: np.random.Generator) -> np.ndarray:
        """Conflict-guided multi-edge flip + stochastic noise (real local search proposal)."""
        cand = state.copy()
        ec = self._edge_conflicts(cand)
        hot = np.where(ec > 0)[0]
        if len(hot) == 0:
            return cand
        if rng.random() < 0.70:
            # Flip 1..3 high-conflict edges weighted by conflict count
            k = int(rng.integers(1, min(4, len(hot) + 1)))
            probs = ec[hot].astype(np.float64)
            probs /= probs.sum()
            chosen = rng.choice(hot, size=k, replace=False, p=probs)
            cand[chosen] ^= 1
        else:
            # Exploration kick: flip 2..6 random edges
            k = int(rng.integers(2, 7))
            chosen = rng.choice(_R_E_COUNT, size=k, replace=False)
            cand[chosen] ^= 1
        return cand

    def crossover_state(
        self,
        state_u: np.ndarray,
        buckets_u: Sequence[float],
        state_v: np.ndarray,
        buckets_v: Sequence[float],
    ) -> np.ndarray:
        """Conflict-guided edge splicing: inherit each edge from whichever parent has fewer incident K4 conflicts."""
        ec_u = self._edge_conflicts(state_u)
        ec_v = self._edge_conflicts(state_v)
        prefer_u = sum(buckets_u) >= sum(buckets_v)
        child = state_u.copy() if prefer_u else state_v.copy()
        take_u = ec_u < ec_v
        take_v = ec_v < ec_u
        child[take_u] = state_u[take_u]
        child[take_v] = state_v[take_v]
        return child


# =============================================================================
# Random-Pair Crossover Ablation Policy (Strict Control for Error-Fingerprint XO)
# =============================================================================


class RandomPairCrossoverPolicy(LeanDAGPolicy):
    """
    Identical to LeanDAGPolicy EXCEPT whenever a CROSSOVER action is available,
    it replaces Error-Fingerprint pair selection with a deterministically seeded
    random unused pair of distinct above-baseline revealed frontiers.
    Uses the EXACT same real `crossover_resolver` inside `World`.
    """

    kind = "lean_dag_random_xo"

    def __init__(
        self,
        beta: float = 0.6,
        slope_weight: float = 0.55,
        max_recovery: int = 1,
        entropic_tau: float = 0.0,
        xo_seed: int = 1337,
    ):
        super().__init__(
            beta=beta,
            slope_weight=slope_weight,
            max_recovery=max_recovery,
            use_counterfactual=False,
            use_crossover=True,
            entropic_tau=entropic_tau,
        )
        self.xo_seed = int(xo_seed)

    def batch(self, world: World) -> List[str]:
        chosen = super().batch(world)
        if not any(a.startswith("CROSSOVER(") for a in chosen):
            return chosen
        # Collect distinct above-baseline branch frontiers
        base = world.tree.baseline_score
        branch_frontiers: Dict[int, str] = {}
        for nid, node in world.revealed.items():
            if nid == world.tree.root_id:
                continue
            if node.meta.get("is_crossover_child") or nid in world._crossover_node_ids:
                continue
            kids = [
                c
                for c in world.tree.children_map.get(nid, [])
                if c not in world._crossover_node_ids
            ]
            has_rev = any(c in world.revealed for c in kids)
            if not has_rev:
                branch_frontiers[node.branch] = nid
        promising = sorted(
            nid
            for nid in branch_frontiers.values()
            if world.problem.is_success(world.revealed[nid])
            and world.problem.score(world.revealed[nid]) > base
        )
        unused_pairs = []
        for i in range(len(promising)):
            for j in range(i + 1, len(promising)):
                u, v = promising[i], promising[j]
                pair = (min(u, v), max(u, v))
                if pair not in world._used_crossovers:
                    unused_pairs.append((u, v))
        if not unused_pairs:
            return chosen
        tag = f"{self.xo_seed}|{world.tree.task}|{world.rounds}|{world.probes}"
        h_int = int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little")
        rng = random.Random(h_int)
        ru, rv = rng.choice(unused_pairs)
        return [
            f"CROSSOVER({ru},{rv})" if a.startswith("CROSSOVER(") else a
            for a in chosen
        ]


# =============================================================================
# Tree Builder for Protocol A (Strictly Real Recorded Trees)
# =============================================================================


def build_real_tree(
    domain_cls,
    seed: int,
    n_branches: int = 8,
    depth: int = 6,
    max_parallelism: int = 4,
) -> Tuple[DiscoveryTree, Dict[str, np.ndarray], Any, Callable[[Node, Node], Optional[Node]]]:
    dom = domain_cls(seed)
    tree = DiscoveryTree(
        task=f"{dom.name}_s{seed}",
        baseline_score=dom.root_score,
        max_parallelism=max_parallelism,
    )
    states: Dict[str, np.ndarray] = {"root": dom.root_state.copy()}
    root_node = Node(
        id="root",
        parent_id=None,
        branch=-1,
        attempt=0,
        score=dom.root_score,
        fail_class="ok",
        bucket_scores=dom.root_buckets,
    )
    tree.add(root_node)

    for b in range(n_branches):
        br_rng = _det_rng(f"{dom.name}|tree|{seed}|branch|{b}")
        cur_state = dom.initial_branch_state(b, br_rng)
        cur_eval = dom.eval_full(cur_state)
        nid = f"b{b}_a1"
        states[nid] = cur_state.copy()
        tree.add(
            Node(
                id=nid,
                parent_id="root",
                branch=b,
                attempt=1,
                score=cur_eval["score"],
                fail_class="ok",
                pass_mask=cur_eval["pass_mask"],
                bucket_scores=cur_eval["bucket_scores"],
            )
        )
        best_state = cur_state.copy()
        best_score = float(cur_eval["score"])
        prev_id = nid

        for step in range(2, depth + 1):
            # Generate real candidate mutation from best state on this branch
            cand_state = dom.mutate(best_state, step, br_rng)
            cand_eval = dom.eval_full(cand_state)
            cid = f"b{b}_a{step}"
            states[cid] = cand_state.copy()
            tree.add(
                Node(
                    id=cid,
                    parent_id=prev_id,
                    branch=b,
                    attempt=step,
                    score=cand_eval["score"],
                    fail_class="ok",
                    pass_mask=cand_eval["pass_mask"],
                    bucket_scores=cand_eval["bucket_scores"],
                )
            )
            if cand_eval["score"] > best_score:
                best_score = float(cand_eval["score"])
                best_state = cand_state.copy()
            prev_id = cid

    xo_cache: Dict[Tuple[str, str], Node] = {}

    def real_crossover_resolver(nu: Node, nv: Node) -> Optional[Node]:
        # Ordered key (nu.id, nv.id) prevents cross-contamination on asymmetric crossovers
        key = (nu.id, nv.id)
        if key in xo_cache:
            return xo_cache[key]
        su = states.get(nu.id)
        sv = states.get(nv.id)
        if su is None or sv is None:
            return None
        child_state = dom.crossover_state(su, nu.bucket_scores, sv, nv.bucket_scores)
        ev = dom.eval_full(child_state)
        cid = f"realxo_{nu.id}_{nv.id}"
        states[cid] = child_state
        child = Node(
            id=cid,
            parent_id=nu.id,
            branch=nu.branch,
            attempt=max(nu.attempt, nv.attempt) + 1,
            score=ev["score"],
            fail_class="ok",
            pass_mask=ev["pass_mask"],
            bucket_scores=ev["bucket_scores"],
            meta={"secondary_parent_id": nv.id, "is_crossover_child": True},
        )
        xo_cache[key] = child
        return child

    return tree, states, dom, real_crossover_resolver


# =============================================================================
# Protocol A: Strict Offline Replay (Train/Test Split, strict_real_only=True)
# =============================================================================


def run_protocol_a(
    domain_cls,
    n_train: int,
    n_test: int,
    budgets: Sequence[int] = (8, 12, 16, 24),
    beta1: float = 0.25,
    beta2: float = 0.50,
) -> Dict[str, Any]:
    dom_name = domain_cls.name
    base_seed = {"weibull_binpack": 1000, "heilbronn_n11": 2000, "ramsey_r44_n20": 3000}[dom_name]

    train_items = [build_real_tree(domain_cls, base_seed + i) for i in range(n_train)]
    test_items = [build_real_tree(domain_cls, base_seed + 500 + i) for i in range(n_test)]

    beta_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    tau_grid = [0.5, 2.0, 6.0]

    # Define policy families (each tuned STRICTLY on Train split; unified slope_weight=0.45)
    families: Dict[str, List[Tuple[str, Any]]] = {
        "DeepestFirst": [(f"b={b}", DeepestFirst(beta=b)) for b in beta_grid],
        "WidestFirst": [(f"b={b}", WidestFirst(beta=b)) for b in beta_grid],
        "DynamicPortfolio": [(f"b={b}", DynamicPortfolio(beta=b)) for b in beta_grid],
        "OptimalPolicy": [(f"b={b}", OptimalPolicy(beta=b, slope_weight=0.45)) for b in beta_grid],
        "LeanDAG_TreeOnly_Tau0": [
            (
                f"b={b}",
                LeanDAGPolicy(
                    beta=b,
                    slope_weight=0.45,
                    use_counterfactual=False,
                    use_crossover=False,
                    entropic_tau=0.0,
                ),
            )
            for b in beta_grid
        ],
        "LeanDAG_TreeOnly_Tau": [
            (
                f"b={b},tau={t}",
                LeanDAGPolicy(
                    beta=b,
                    slope_weight=0.45,
                    use_counterfactual=False,
                    use_crossover=False,
                    entropic_tau=t,
                ),
            )
            for b in beta_grid
            for t in tau_grid
        ],
        "LeanDAG_RealEFXO": [
            (
                f"b={b}",
                LeanDAGPolicy(
                    beta=b,
                    slope_weight=0.45,
                    use_counterfactual=False,
                    use_crossover=True,
                    entropic_tau=0.0,
                ),
            )
            for b in beta_grid
        ],
        "LeanDAG_RealRandXO": [
            (
                f"b={b}",
                RandomPairCrossoverPolicy(
                    beta=b,
                    slope_weight=0.45,
                    entropic_tau=0.0,
                    xo_seed=base_seed + 77,
                ),
            )
            for b in beta_grid
        ],
    }

    def eval_policy_on_items(
        pol, items, max_probes: Optional[int], metric_key: str
    ) -> Tuple[List[float], List[float], float]:
        vals: List[float] = []
        probes_list: List[float] = []
        synth_total = 0.0
        for tree, _, _, resolver in items:
            res = replay(
                tree,
                pol,
                beta1=beta1,
                beta2=beta2,
                max_rounds=40,
                strict_real_only=True,
                crossover_resolver=resolver,
                max_probes=max_probes,
            )
            synth_total += res["synthetic_nodes"]
            assert res["synthetic_nodes"] == 0.0, "Zero-cheat violation: synthetic node detected!"
            vals.append(float(res[metric_key]))
            probes_list.append(float(res["probes"]))
        return vals, probes_list, synth_total

    results_by_setting: Dict[str, Any] = {}

    settings: List[Tuple[str, Optional[int], str]] = [
        (f"budget_{b}", b, "quality") for b in budgets
    ] + [("unbounded_V", None, "v")]

    for setting_name, max_p, metric_key in settings:
        tuned_params: Dict[str, str] = {}
        test_scores: Dict[str, List[float]] = {}
        test_probes: Dict[str, List[float]] = {}
        train_means: Dict[str, float] = {}

        for fam_name, cands in families.items():
            best_label = ""
            best_pol = None
            best_tr_mean = -1e30
            for label, pol in cands:
                tr_vals, _, synth = eval_policy_on_items(pol, train_items, max_p, metric_key)
                assert synth == 0.0
                m_val = float(np.mean(tr_vals))
                if m_val > best_tr_mean + 1e-12:
                    best_tr_mean = m_val
                    best_label = label
                    best_pol = pol
            tuned_params[fam_name] = best_label
            train_means[fam_name] = round(best_tr_mean, 4)
            te_vals, te_pr, synth_te = eval_policy_on_items(best_pol, test_items, max_p, metric_key)
            assert synth_te == 0.0
            test_scores[fam_name] = te_vals
            test_probes[fam_name] = te_pr

        # Pairwise comparisons against OptimalPolicy (Google Dream-RSI) + EF vs Random XO
        opt_vals = test_scores["OptimalPolicy"]
        comparisons: Dict[str, Any] = {}
        for fam_name, vals in test_scores.items():
            st = paired_stats(vals, opt_vals, seed=base_seed + len(fam_name))
            st["tuned_on_train"] = tuned_params[fam_name]
            st["train_mean"] = train_means[fam_name]
            st["mean_probes"] = round(float(np.mean(test_probes[fam_name])), 2)
            comparisons[fam_name] = st

        ef_vs_rand = paired_stats(
            test_scores["LeanDAG_RealEFXO"],
            test_scores["LeanDAG_RealRandXO"],
            seed=base_seed + 999,
        )
        results_by_setting[setting_name] = {
            "metric": metric_key,
            "max_probes": max_p,
            "vs_OptimalPolicy": comparisons,
            "EFXO_vs_RandXO": ef_vs_rand,
        }

    return {
        "domain": dom_name,
        "n_train": n_train,
        "n_test": n_test,
        "settings": results_by_setting,
    }


# =============================================================================
# Protocol B: Live Online Equal-Compute Tournament (B = 24.0 full-eval equivs)
# =============================================================================


def _run_online_episode(
    domain_cls,
    seed: int,
    strategy: str,
    budget: float = 24.0,
) -> Dict[str, Any]:
    """
    Live equal-compute search using paired per-branch RNG streams.
    Strategies:
      - DeepestFirst: linear single-branch refinement
      - WidestFirst: best-of-N parallel diverse roots
      - OptimalPolicy: multi-branch portfolio (root opening + greedy best-branch refinement)
      - OptimalPolicy_Sentinel: OptimalPolicy + WaldMicroSentinel (5% real slice early-abort)
      - LeanDAG_EFXO: OptimalPolicy + real Error-Fingerprint crossover
      - LeanDAG_EFXO_Sentinel: full stack (real EF crossover + WaldMicroSentinel)
    """
    dom = domain_cls(seed)
    use_sentinel = strategy in ("OptimalPolicy_Sentinel", "LeanDAG_EFXO_Sentinel")
    use_xo = strategy in ("LeanDAG_EFXO", "LeanDAG_EFXO_Sentinel")
    sentinel = (
        WaldMicroSentinel(
            adv_frac=0.025,
            strat_frac=0.025,
            gamma_lcb=1.96,
            tol_margin=0.0 if dom.sentinel_aggregation == "min" else 0.05,
            noise_regime="deterministic",
        )
        if use_sentinel
        else None
    )

    cost_spent = 0.0
    best_score = dom.root_score
    # Track quality trajectory (cost_spent, best_score) for compute-savings analysis
    trajectory: List[Tuple[float, float]] = [(0.0, best_score)]

    # Branch records: list of dicts with best state, score, buckets, pass_mask, step, rejects
    branches: List[Dict[str, Any]] = []
    used_xo_pairs: set = set()
    sentinel_checked = 0
    sentinel_aborted = 0
    sentinel_false_negatives = 0
    xo_count = 0
    xo_improved = 0
    full_evals = 0

    def open_branch(b_idx: int) -> None:
        nonlocal cost_spent, best_score, full_evals
        if cost_spent + 1.0 > budget + 1e-9:
            return
        br_rng = _det_rng(f"{dom.name}|online|{seed}|init|{b_idx}")
        st = dom.initial_branch_state(b_idx, br_rng)
        ev = dom.eval_full(st)
        cost_spent += 1.0
        full_evals += 1
        sc = float(ev["score"])
        if sc > best_score:
            best_score = sc
        trajectory.append((cost_spent, best_score))
        branches.append(
            {
                "id": b_idx,
                "state": st,
                "score": sc,
                "buckets": ev["bucket_scores"],
                "pass_mask": ev["pass_mask"],
                "step": 1,
                "mut_count": 0,
                "stagnation_cost": 0.0,
            }
        )

    def refine_branch(br: Dict[str, Any]) -> bool:
        nonlocal cost_spent, best_score, sentinel_checked, sentinel_aborted, sentinel_false_negatives, full_evals
        # Strict equal-budget guard: never start a probe unless a full evaluation can fit
        # in the remaining budget (guarantees cost_spent <= budget and prevents tail-abort inflation).
        if cost_spent + 1.0 > budget + 1e-9:
            return False
        br["mut_count"] += 1
        m_rng = _det_rng(f"{dom.name}|online|{seed}|mut|{br['id']}|{br['mut_count']}")
        cand_st = dom.mutate(br["state"], br["step"] + 1, m_rng)

        if sentinel is not None:
            parent_node = Node(
                id=f"p_{br['id']}",
                parent_id="root",
                branch=br["id"],
                attempt=br["step"],
                score=br["score"],
                bucket_scores=br["buckets"],
            )
            child_node = Node(
                id=f"c_{br['id']}_{br['mut_count']}",
                parent_id=parent_node.id,
                branch=br["id"],
                attempt=br["step"] + 1,
                score=None,
            )
            sentinel_checked += 1
            gate = sentinel.evaluate_gate(
                parent_node=parent_node,
                child_node=child_node,
                parent_pointwise_scores=br["buckets"],
                eval_slice_fn=lambda idxs: dom.eval_slice(cand_st, idxs),
                aggregation=dom.sentinel_aggregation,
            )
            if gate["aborted"]:
                slice_cost = float(gate["cost_spent"])
                cost_spent += slice_cost
                sentinel_aborted += 1
                # Off-ledger ground-truth FNR telemetry (NEVER used by policy!)
                gt_ev = dom.eval_full(cand_st)
                if float(gt_ev["score"]) > br["score"] + 1e-9:
                    sentinel_false_negatives += 1
                br["stagnation_cost"] += slice_cost
                trajectory.append((cost_spent, best_score))
                return True
            # Passed sentinel: reuse Stage-1 slice values -> total cost = 1.0 full eval
            ev = dom.eval_full(cand_st)
            cost_spent += 1.0
            full_evals += 1
        else:
            ev = dom.eval_full(cand_st)
            cost_spent += 1.0
            full_evals += 1

        sc = float(ev["score"])
        br["step"] += 1
        if sc > br["score"] + 1e-9:
            br["state"] = cand_st
            br["score"] = sc
            br["buckets"] = ev["bucket_scores"]
            br["pass_mask"] = ev["pass_mask"]
            br["stagnation_cost"] = 0.0
            if sc > best_score:
                best_score = sc
        else:
            br["stagnation_cost"] += 1.0
        trajectory.append((cost_spent, best_score))
        return True

    def try_ef_crossover() -> bool:
        nonlocal cost_spent, best_score, xo_count, xo_improved, full_evals
        if cost_spent + 1.0 > budget + 1e-9:
            return False
        if len(branches) < 2:
            return False
        # Pick the most complementary unused pair by Error Fingerprint (pass_mask union gain)
        best_pair = None
        best_prio = (-1.0, -1e30)
        for i in range(len(branches)):
            for j in range(i + 1, len(branches)):
                bi, bj = branches[i], branches[j]
                pair_id = (min(bi["id"], bj["id"]), max(bi["id"], bj["id"]))
                if pair_id in used_xo_pairs:
                    continue
                pm_i = bi["pass_mask"]
                pm_j = bj["pass_mask"]
                m = max(1, len(pm_i))
                ri = sum(pm_i) / m
                rj = sum(pm_j) / m
                u_rate = sum(1 for a, b in zip(pm_i, pm_j) if a or b) / m
                union_gain = max(0.0, u_rate - max(ri, rj))
                prio = (union_gain, bi["score"] + bj["score"])
                if prio > best_prio:
                    best_prio = prio
                    best_pair = (bi, bj, pair_id)
        if best_pair is None or best_prio[0] <= 0.0:
            return False
        bi, bj, pair_id = best_pair
        used_xo_pairs.add(pair_id)
        # Put stronger parent first consistently
        if bj["score"] > bi["score"]:
            bi, bj = bj, bi
        child_st = dom.crossover_state(bi["state"], bi["buckets"], bj["state"], bj["buckets"])
        ev = dom.eval_full(child_st)
        cost_spent += 1.0
        full_evals += 1
        xo_count += 1
        sc = float(ev["score"])
        if sc > max(bi["score"], bj["score"]) + 1e-9:
            xo_improved += 1
        if sc > best_score:
            best_score = sc
        if sc > min(bi["score"], bj["score"]):
            new_id = 100 + xo_count
            branches.append(
                {
                    "id": new_id,
                    "state": child_st,
                    "score": sc,
                    "buckets": ev["bucket_scores"],
                    "pass_mask": ev["pass_mask"],
                    "step": max(bi["step"], bj["step"]) + 1,
                    "mut_count": 0,
                    "stagnation_cost": 0.0,
                }
            )
        trajectory.append((cost_spent, best_score))
        return True

    if strategy == "DeepestFirst":
        open_branch(0)
        while cost_spent + 1.0 <= budget + 1e-9:
            if not refine_branch(branches[0]):
                break
    elif strategy == "WidestFirst":
        b_idx = 0
        while cost_spent + 1.0 <= budget + 1e-9:
            open_branch(b_idx)
            b_idx += 1
    else:
        # Live online multi-branch portfolio: open 6 diverse initial branches, then allocate
        # compute with cost-equivalent stagnation tracking & decoupled full-eval crossover cadence.
        for b_idx in range(6):
            open_branch(b_idx)
        next_new_branch = 6
        refine_turns = 0
        last_xo_full_eval = -1
        while cost_spent + 1.0 <= budget + 1e-9:
            # Trigger crossover strictly by full_evals cadence (decoupled from 0.05-cost sentinel aborts!)
            if (
                use_xo
                and full_evals >= 8
                and (full_evals - 6) % 3 == 0
                and full_evals != last_xo_full_eval
            ):
                last_xo_full_eval = full_evals
                if try_ef_crossover():
                    continue
            active = [b for b in branches if b["stagnation_cost"] < 6.0]
            if not active:
                if next_new_branch < 12 and cost_spent + 1.0 <= budget + 1e-9:
                    open_branch(next_new_branch)
                    next_new_branch += 1
                    continue
                active = branches
            active.sort(key=lambda b: (b["score"], -b["stagnation_cost"]), reverse=True)
            refine_turns += 1
            target = active[0] if (refine_turns % 3 != 0 or len(active) < 2) else active[1]
            if not refine_branch(target):
                break

    assert cost_spent <= budget + 1e-9, f"Budget overrun: {cost_spent} > {budget}"

    return {
        "best_score": float(best_score),
        "cost_spent": round(float(cost_spent), 4),
        "full_evals": int(full_evals),
        "sentinel_checked": int(sentinel_checked),
        "sentinel_aborted": int(sentinel_aborted),
        "sentinel_false_negatives": int(sentinel_false_negatives),
        "xo_count": int(xo_count),
        "xo_improved": int(xo_improved),
        "trajectory": trajectory,
    }


def run_protocol_b(domain_cls, n_seeds: int, budget: float = 24.0) -> Dict[str, Any]:
    dom_name = domain_cls.name
    base_seed = {"weibull_binpack": 5000, "heilbronn_n11": 6000, "ramsey_r44_n20": 7000}[dom_name]
    strategies = [
        "DeepestFirst",
        "WidestFirst",
        "OptimalPolicy",
        "OptimalPolicy_Sentinel",
        "LeanDAG_EFXO",
        "LeanDAG_EFXO_Sentinel",
    ]
    raw: Dict[str, List[Dict[str, Any]]] = {s: [] for s in strategies}
    for s in strategies:
        for i in range(n_seeds):
            raw[s].append(_run_online_episode(domain_cls, base_seed + i, s, budget=budget))

    opt_scores = [ep["best_score"] for ep in raw["OptimalPolicy"]]
    opt_median = float(np.median(opt_scores))

    summary: Dict[str, Any] = {}
    for s in strategies:
        scores = [ep["best_score"] for ep in raw[s]]
        st = paired_stats(scores, opt_scores, seed=base_seed + len(s))
        st["mean_cost"] = round(float(np.mean([ep["cost_spent"] for ep in raw[s]])), 3)
        st["mean_full_evals"] = round(float(np.mean([ep["full_evals"] for ep in raw[s]])), 2)

        # Compute cost to reach OptimalPolicy's median quality
        costs_to_target = []
        reached = 0
        for ep in raw[s]:
            hit = None
            for c_val, q_val in ep["trajectory"]:
                if q_val >= opt_median - 1e-9:
                    hit = c_val
                    break
            if hit is not None:
                reached += 1
                costs_to_target.append(hit)
            else:
                costs_to_target.append(budget)
        st["reach_opt_median_rate"] = round(reached / float(n_seeds), 3)
        st["mean_cost_to_opt_median"] = round(float(np.mean(costs_to_target)), 3)

        tot_chk = sum(ep["sentinel_checked"] for ep in raw[s])
        tot_abt = sum(ep["sentinel_aborted"] for ep in raw[s])
        tot_fn = sum(ep["sentinel_false_negatives"] for ep in raw[s])
        if tot_chk > 0:
            st["sentinel_abort_rate"] = round(tot_abt / float(tot_chk), 4)
            st["sentinel_fnr_among_aborted"] = round(tot_fn / float(max(1, tot_abt)), 4)
            st["sentinel_fn_total"] = int(tot_fn)
            st["sentinel_aborted_total"] = int(tot_abt)
            st["sentinel_checked_total"] = int(tot_chk)
        tot_xo = sum(ep["xo_count"] for ep in raw[s])
        tot_xo_imp = sum(ep["xo_improved"] for ep in raw[s])
        if tot_xo > 0:
            st["xo_total"] = int(tot_xo)
            st["xo_beat_both_parents_rate"] = round(tot_xo_imp / float(tot_xo), 4)
        summary[s] = st

    return {
        "domain": dom_name,
        "n_seeds": n_seeds,
        "budget": budget,
        "optimal_policy_median": round(opt_median, 4),
        "strategies": summary,
    }


# =============================================================================
# Protocol C: Hard-Threshold Dead-Bucket Ablation (BackwardSubGoalDecomposer)
# =============================================================================


def run_protocol_c(n_seeds: int, budget: int = 40) -> Dict[str, Any]:
    """
    Tests BackwardSubGoalDecomposer on TWO real hard-threshold dead-bucket challenges
    where 100% of initial branches fail the strict target (pass_count == 0):
      - Challenge C1: Weibull Hard-Tail 4-Bucket Challenge
      - Challenge C2: Heilbronn n=11 Strict Area Threshold Challenge

    Three arms at strict equal budget (B = 40 real evals, paired RNG per seed):
      1. Blind_Binary_Control: sees ONLY binary 0/1 pass indicator (dead = 0).
      2. Direct_Margin_HillClimb: sees continuous margin directly (greedy climb, NO ladder).
      3. BackwardSubGoal_Ladder: calls real BackwardSubGoalDecomposer.decompose() with
         self-paced stepping-stone ladder (0.5, 0.25, 0.0).
    """
    decomposer = BackwardSubGoalDecomposer(ladder_fractions=(0.5, 0.25, 0.0))

    def run_challenge(challenge: str, seed: int, arm: str) -> Dict[str, float]:
        if challenge == "weibull_hard_tail":
            dom = WeibullBinPackDomain(seed)
            # Group the 40 hardest instances into 4 hard-tail blocks (10 instances each)
            order_hard = np.argsort(dom.root_excess)[::-1]
            blocks = [order_hard[k * 10 : (k + 1) * 10] for k in range(4)]
            init_states = []
            init_blk_exc = []
            for b in range(6):
                r = _det_rng(f"C1|{seed}|init|{b}")
                st = dom.initial_branch_state(b, r)
                ev = dom.eval_full(st)
                blk_vals = [float(np.mean(ev["excess"][blk])) for blk in blocks]
                init_states.append(st)
                init_blk_exc.append(blk_vals)
            # Calibrate target strictly below the best initial worst-block excess (-0.12%)
            # so every initial branch fails (0% initial unlock) while unlocking is realistically achievable.
            best_init_worst = min(max(m) for m in init_blk_exc)
            target_blks = [max(0.1, best_init_worst - 0.12) for _ in range(4)]

            def eval_margins(st: np.ndarray) -> List[float]:
                ev = dom.eval_full(st)
                return [
                    float(target_blks[k] - float(np.mean(ev["excess"][blocks[k]])))
                    for k in range(4)
                ]

            mutate_fn = dom.mutate
        else:
            dom = HeilbronnDomain(seed)
            init_states = []
            init_mins = []
            for b in range(6):
                r = _det_rng(f"C2|{seed}|init|{b}")
                st = dom.initial_branch_state(b, r)
                ev = dom.eval_full(st)
                init_states.append(st)
                init_mins.append(float(ev["score"]))
            # Strict target strictly above all 6 initial branches (+12.0 on 3000x scale = +0.004 area)
            target_score = max(init_mins) + 12.0

            def eval_margins(st: np.ndarray) -> List[float]:
                ev = dom.eval_full(st)
                # Single composite dead-bucket margin (min triangle area - target)
                return [float(ev["score"] - target_score)]

            mutate_fn = dom.mutate

        # Build initial pool of 6 evaluated nodes (costs 6 of the 40 evals)
        pool: List[Tuple[Node, np.ndarray, List[float]]] = []
        for b, st in enumerate(init_states):
            m_vec = eval_margins(st)
            n_obj = Node(
                id=f"init_{b}",
                parent_id="root",
                branch=b,
                attempt=1,
                score=float(min(m_vec)),
                fail_class="ok",
                bucket_scores=m_vec,
                pass_mask=[1 if x > 0.0 else 0 for x in m_vec],
            )
            pool.append((n_obj, st, m_vec))

        remaining = budget - len(pool)
        best_min_margin = max(float(min(m)) for _, _, m in pool)
        unlocked = 1.0 if best_min_margin > 0.0 else 0.0

        # Active anchor & subgoal state
        if arm == "Blind_Binary_Control":
            # Cannot see continuous margins while all buckets are 0 -> picks arbitrary init
            anchor_idx = 0
            anchor_st = pool[anchor_idx][1].copy()
            anchor_pass = sum(1 for x in pool[anchor_idx][2] if x > 0.0)
        elif arm == "Direct_Margin_HillClimb":
            best_i = max(range(len(pool)), key=lambda i: min(pool[i][2]))
            anchor_st = pool[best_i][1].copy()
            anchor_val = float(min(pool[best_i][2]))
        else:
            # BackwardSubGoal_Ladder: invoke real BackwardSubGoalDecomposer
            dec = decomposer.decompose([p[0] for p in pool])
            if dec["stepping_stone_subgoals"]:
                # Pick hardest dead bucket's first stepping stone (frac=0.5)
                hardest_b = min(
                    dec["dead_buckets"],
                    key=lambda b_id: dec["subgoal_ladders"][b_id][0]["current_best_margin"],
                )
                ladder = dec["subgoal_ladders"][hardest_b]
                ladder_pos = 0
                cur_step = ladder[ladder_pos]
                anchor_id = cur_step["anchor_node_id"]
                anchor_st = next(st for n, st, _ in pool if n.id == anchor_id).copy()
                anchor_val = float(min(next(m for n, _, m in pool if n.id == anchor_id)))
            else:
                best_i = max(range(len(pool)), key=lambda i: min(pool[i][2]))
                anchor_st = pool[best_i][1].copy()
                anchor_val = float(min(pool[best_i][2]))
                ladder = []
                ladder_pos = 0
                hardest_b = 0

        for step in range(1, remaining + 1):
            m_rng = _det_rng(f"{challenge}|{seed}|step|{step}")
            cand_st = mutate_fn(anchor_st, step, m_rng)
            cand_m = eval_margins(cand_st)
            cand_min = float(min(cand_m))
            if cand_min > best_min_margin:
                best_min_margin = cand_min
            if cand_min > 0.0:
                unlocked = 1.0

            if arm == "Blind_Binary_Control":
                cand_pass = sum(1 for x in cand_m if x > 0.0)
                if cand_pass > anchor_pass:
                    anchor_st = cand_st
                    anchor_pass = cand_pass
                elif cand_pass == 0 and step % 4 == 0:
                    # Periodic restart among initial pool when blind
                    anchor_st = pool[(step // 4) % len(pool)][1].copy()
            elif arm == "Direct_Margin_HillClimb":
                if cand_min > anchor_val:
                    anchor_st = cand_st
                    anchor_val = cand_min
            else:
                # BackwardSubGoal_Ladder: evaluate active stepping-stone subgoal
                if ladder and ladder_pos < len(ladder):
                    sub_eval = ladder[ladder_pos]["subgoal_evaluator_fn"](cand_m)
                    # Promote candidate if it clears the stepping-stone OR improves worst margin
                    if sub_eval > 0.0:
                        anchor_st = cand_st
                        anchor_val = cand_min
                        ladder_pos = min(len(ladder) - 1, ladder_pos + 1)
                        # Re-decompose with promoted root_seed to refresh remaining dead buckets
                        new_node = Node(
                            id=f"promo_{step}",
                            parent_id="root",
                            branch=0,
                            attempt=step + 1,
                            score=cand_min,
                            fail_class="ok",
                            bucket_scores=cand_m,
                            pass_mask=[1 if x > 0.0 else 0 for x in cand_m],
                        )
                        pool.append((new_node, cand_st.copy(), cand_m))
                        dec = decomposer.decompose([p[0] for p in pool])
                        if dec["dead_buckets"]:
                            hardest_b = min(
                                dec["dead_buckets"],
                                key=lambda b_id: dec["subgoal_ladders"][b_id][0]["current_best_margin"],
                            )
                            ladder = dec["subgoal_ladders"][hardest_b]
                            ladder_pos = 0
                        else:
                            # All dead buckets unlocked: clear ladder so post-unlock hill-climbing never regresses!
                            ladder = []
                            ladder_pos = 0
                    elif cand_min > anchor_val:
                        anchor_st = cand_st
                        anchor_val = cand_min
                else:
                    if cand_min > anchor_val:
                        anchor_st = cand_st
                        anchor_val = cand_min

        return {"unlocked": unlocked, "best_min_margin": best_min_margin}

    out: Dict[str, Any] = {}
    arms = ["Blind_Binary_Control", "Direct_Margin_HillClimb", "BackwardSubGoal_Ladder"]
    for ch_idx, ch_name in enumerate(["weibull_hard_tail", "heilbronn_strict_thresh"]):
        base_seed = 9000 + 500 * ch_idx
        res_arms = {a: [run_challenge(ch_name, base_seed + i, a) for i in range(n_seeds)] for a in arms}
        blind_m = [r["best_min_margin"] for r in res_arms["Blind_Binary_Control"]]
        direct_m = [r["best_min_margin"] for r in res_arms["Direct_Margin_HillClimb"]]
        ladder_m = [r["best_min_margin"] for r in res_arms["BackwardSubGoal_Ladder"]]

        out[ch_name] = {
            "n_seeds": n_seeds,
            "budget": budget,
            "unlock_rates": {
                a: round(float(np.mean([r["unlocked"] for r in res_arms[a]])), 4)
                for a in arms
            },
            "mean_best_margin": {
                a: round(float(np.mean([r["best_min_margin"] for r in res_arms[a]])), 4)
                for a in arms
            },
            "Ladder_vs_BlindBinary": paired_stats(ladder_m, blind_m, seed=base_seed + 11),
            "Ladder_vs_DirectMargin": paired_stats(ladder_m, direct_m, seed=base_seed + 22),
            "DirectMargin_vs_BlindBinary": paired_stats(direct_m, blind_m, seed=base_seed + 33),
        }
    return out


# =============================================================================
# Main Runner
# =============================================================================


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-Cheat Lean-DAG-RSI vs Google Dream-RSI Ablation")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke run (3 train / 3 test / 3 seeds)")
    parser.add_argument(
        "--out",
        default=os.path.join(REPO_ROOT, "benchmarks", "ablation_lean_dag_vs_dream_rsi.json"),
        help="Path to write JSON results",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    n_train = 3 if args.smoke else 15
    n_test = 3 if args.smoke else 15
    n_online_seeds = 3 if args.smoke else 20
    n_c_seeds = 3 if args.smoke else 20

    # Warm up Numba JIT once before timing domains
    _w_dom = WeibullBinPackDomain(42)
    _ = _w_dom.eval_full(_w_dom.root_state)
    t_jit = time.perf_counter() - t0
    print(f"[INFO] Mode={'SMOKE' if args.smoke else 'FULL'} | JIT warmup={t_jit:.2f}s", flush=True)

    domains = [WeibullBinPackDomain, HeilbronnDomain, RamseyR44Domain]

    report: Dict[str, Any] = {
        "mode": "smoke" if args.smoke else "full",
        "strict_real_only": True,
        "zero_llm": True,
        "protocol_a": {},
        "protocol_b": {},
        "protocol_c": {},
    }

    print("\n=== PROTOCOL A: Strict Offline Replay (strict_real_only=True, Train/Test Split) ===", flush=True)
    for dcls in domains:
        td = time.perf_counter()
        pa = run_protocol_a(dcls, n_train=n_train, n_test=n_test)
        report["protocol_a"][dcls.name] = pa
        dt = time.perf_counter() - td
        s16 = pa["settings"]["budget_16"]["vs_OptimalPolicy"]
        sv = pa["settings"]["unbounded_V"]["vs_OptimalPolicy"]
        print(
            f"  [{dcls.name}] ({dt:.2f}s) | B=16: Opt={s16['OptimalPolicy']['mean']:.2f} "
            f"Tau={s16['LeanDAG_TreeOnly_Tau']['mean']:.2f} (d={s16['LeanDAG_TreeOnly_Tau']['delta_mean']:+.2f}, p={s16['LeanDAG_TreeOnly_Tau']['wilcoxon_p']:.4f}) "
            f"EFXO={s16['LeanDAG_RealEFXO']['mean']:.2f} (d={s16['LeanDAG_RealEFXO']['delta_mean']:+.2f}, p={s16['LeanDAG_RealEFXO']['wilcoxon_p']:.4f}) "
            f"| V: Opt={sv['OptimalPolicy']['mean']:.2f} Tau={sv['LeanDAG_TreeOnly_Tau']['mean']:.2f} (p={sv['LeanDAG_TreeOnly_Tau']['wilcoxon_p']:.4f}) "
            f"EFXO={sv['LeanDAG_RealEFXO']['mean']:.2f} (p={sv['LeanDAG_RealEFXO']['wilcoxon_p']:.4f})",
            flush=True,
        )

    print("\n=== PROTOCOL B: Live Online Equal-Compute Tournament (Budget=24.0 full evals) ===", flush=True)
    for dcls in domains:
        td = time.perf_counter()
        pb = run_protocol_b(dcls, n_seeds=n_online_seeds, budget=24.0)
        report["protocol_b"][dcls.name] = pb
        dt = time.perf_counter() - td
        st = pb["strategies"]
        sent = st["OptimalPolicy_Sentinel"]
        full = st["LeanDAG_EFXO_Sentinel"]
        print(
            f"  [{dcls.name}] ({dt:.2f}s) | Opt={st['OptimalPolicy']['mean']:.2f} "
            f"Opt+Sent={sent['mean']:.2f} (d={sent['delta_mean']:+.2f}, p={sent['wilcoxon_p']:.4f}, abt={sent.get('sentinel_abort_rate',0):.2f}, fnr={sent.get('sentinel_fnr_among_aborted',0):.3f}) "
            f"EFXO={st['LeanDAG_EFXO']['mean']:.2f} (d={st['LeanDAG_EFXO']['delta_mean']:+.2f}, p={st['LeanDAG_EFXO']['wilcoxon_p']:.4f}) "
            f"Full={full['mean']:.2f} (d={full['delta_mean']:+.2f}, p={full['wilcoxon_p']:.4f})",
            flush=True,
        )

    print("\n=== PROTOCOL C: Hard-Threshold Dead-Bucket Ablation (BackwardSubGoalDecomposer) ===", flush=True)
    tc = time.perf_counter()
    pc = run_protocol_c(n_seeds=n_c_seeds, budget=40)
    report["protocol_c"] = pc
    dt_c = time.perf_counter() - tc
    for ch_name, ch_res in pc.items():
        ur = ch_res["unlock_rates"]
        vs_b = ch_res["Ladder_vs_BlindBinary"]
        vs_d = ch_res["Ladder_vs_DirectMargin"]
        print(
            f"  [{ch_name}] ({dt_c:.2f}s) | unlock: Blind={ur['Blind_Binary_Control']:.2f} "
            f"Direct={ur['Direct_Margin_HillClimb']:.2f} Ladder={ur['BackwardSubGoal_Ladder']:.2f} "
            f"| Ladder vs Blind: d={vs_b['delta_mean']:+.3f} (p={vs_b['wilcoxon_p']:.4f}) "
            f"| Ladder vs Direct: d={vs_d['delta_mean']:+.3f} (p={vs_d['wilcoxon_p']:.4f})",
            flush=True,
        )

    total_sec = round(time.perf_counter() - t0, 2)
    report["elapsed_seconds"] = total_sec
    if not args.smoke:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"\n[DONE] Full benchmark saved to {args.out} in {total_sec:.2f}s", flush=True)
    else:
        print(f"\n[SMOKE PASS] Completed cleanly in {total_sec:.2f}s (zero synthetic nodes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
