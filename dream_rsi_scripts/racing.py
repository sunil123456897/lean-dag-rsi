"""
Lean-DAG-RSI v9 Dual-Mode Multi-Fidelity Racing Engine (`racing.py`).

Pure mathematical racing engine (stdlib + numpy only, zero knowledge of trees/bandits):
  - Mode A (`race_batch`): Common-Random-Numbers (CRN) Successive Halving with
    rotated stratified bucket permutations, zero-recompute incremental caching,
    hard budget enforcement, and exact 0%-FNR extremal (`min`/`max`) veto.
  - Mode B (`screen_one`): Multi-rung paired-CRN futility screening (exact FPC +
    O'Brien-Fleming alpha spending for `mean`, FPC-scaled paired bootstrap for
    `sharpe`, and exact 0%-FNR algebraic veto for extremal `min`/`max`).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

AggregationMode = Literal["mean", "min", "max", "sharpe"]


@dataclass(frozen=True)
class RaceConfig:
    n_buckets: int
    aggregation: AggregationMode = "mean"
    maximize: bool = True
    rungs: Tuple[float, ...] = ()
    keep_final: int = 1
    eta: float = 2.0
    alpha: float = 0.05
    tol: float = 0.0
    hard_ceiling: float = 1e6
    seed: int = 0


@dataclass
class EvalTrace:
    cid: str
    candidate: Any
    n_buckets: int
    cached: Dict[int, float] = field(default_factory=dict)
    score: float = float("-inf")
    cost: float = 0.0
    rung_reached: int = 0
    pruned_reason: Optional[str] = None

    @property
    def is_full(self) -> bool:
        return len(self.cached) >= self.n_buckets


@dataclass
class RaceResult:
    traces: List[EvalTrace]
    survivors: List[EvalTrace]
    winner: Optional[EvalTrace]
    cost_spent: float
    full_equiv_saved: float
    bucket_order: Tuple[int, ...]


def _is_exact_extremal(config: RaceConfig) -> bool:
    return (config.aggregation == "min" and config.maximize) or (
        config.aggregation == "max" and not config.maximize
    )


def _orient(val: float, maximize: bool) -> float:
    return float(val) if maximize else -float(val)


def aggregate_scores(values: Sequence[float], config: RaceConfig) -> float:
    """Aggregate raw bucket values under `config.aggregation` (never sign-flipped)."""
    if len(values) == 0:
        return float("-inf") if config.maximize else float("inf")
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return float("-inf") if config.maximize else float("inf")
    agg = config.aggregation
    if agg == "min":
        return float(np.min(arr))
    if agg == "max":
        return float(np.max(arr))
    if agg == "sharpe":
        mean_v = float(np.mean(arr))
        if arr.size < 2:
            return mean_v
        std_v = float(np.std(arr, ddof=1))
        return mean_v / max(std_v, 1e-9)
    return float(np.mean(arr))


def _norm_ppf_one_sided(alpha: float) -> float:
    """Acklam/Wichura-free pure-math upper normal quantile z_{1-alpha} via bisection on erfc."""
    p = min(max(1.0 - float(alpha), 0.500001), 0.999999)
    lo, hi = 0.0, 6.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        cdf = 1.0 - 0.5 * math.erfc(mid / math.sqrt(2.0))
        if cdf < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _t_crit_one_sided(df: int, alpha: float) -> float:
    """Cornish-Fisher expansion for one-sided Student-t critical value (zero scipy)."""
    z = _norm_ppf_one_sided(alpha)
    if df <= 1:
        return max(z, 6.314)
    d = float(df)
    z2 = z * z
    return z + (z2 * z + z) / (4.0 * d) + (5.0 * z2 * z2 * z + 16.0 * z2 * z + 3.0 * z) / (96.0 * d * d)


def _resolve_rung_sizes(config: RaceConfig, has_incumbent: bool = True) -> List[int]:
    n = max(1, int(config.n_buckets))
    if n <= 3:
        return [n]
    if config.rungs:
        raw_fracs = config.rungs
    elif not has_incumbent:
        # L0 cold screening (no incumbent threshold): wider Rung 1 avoids premature
        # pruning on high-variance `mean`/`sharpe` or unanchored `min` objectives.
        raw_fracs = (0.25, 0.55, 1.0)
    elif _is_exact_extremal(config):
        raw_fracs = (0.06, 0.25, 1.0)
    elif config.aggregation == "sharpe":
        # Sharpe needs k >= 20 at Rung 1 so FPC-scaled paired bootstrap futility is active
        raw_fracs = (0.20, 0.50, 1.0)
    else:
        raw_fracs = (0.15, 0.45, 1.0)
    sizes: List[int] = []
    for f in raw_fracs:
        k = max(1, min(n, int(round(float(f) * n))))
        if not sizes or k > sizes[-1]:
            sizes.append(k)
    if sizes[-1] != n:
        sizes.append(n)
    return sizes


def _tie_key(seed: int, race_id: int, rung: int, cid: str) -> float:
    h = hashlib.sha256(f"{seed}|{race_id}|{rung}|{cid}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") / float(1 << 64)


class Racer:
    """
    Stateful multi-fidelity racer. Rotates stratified CRN permutations across
    `race_id = 0, 1, 2, ...` so iterative L1 optimization never Goodharts a fixed slice.
    """

    def __init__(
        self,
        eval_slice: Callable[[Any, Sequence[int]], Sequence[float]],
        config: RaceConfig,
    ) -> None:
        self.eval_slice = eval_slice
        self.config = config
        self._race_id = 0
        self._rung_sizes = _resolve_rung_sizes(config)

    def _next_bucket_order(self, incumbent: Optional[EvalTrace], k1: int) -> Tuple[int, ...]:
        n = max(1, int(self.config.n_buckets))
        rng = np.random.default_rng(self.config.seed + 10007 * self._race_id + 13)
        self._race_id += 1

        if k1 >= n:
            return tuple(range(n))

        # Exact min/max mode with full incumbent: 50% worst incumbent buckets + 50% stratified complement
        if _is_exact_extremal(self.config) and incumbent is not None and incumbent.is_full:
            k_adv = max(1, k1 // 2)
            reverse = not self.config.maximize  # max-minimize -> largest incumbent values are worst
            ranked_worst = sorted(
                range(n),
                key=lambda i: float(incumbent.cached[i]),
                reverse=reverse,
            )
            adv = ranked_worst[:k_adv]
            adv_set = set(adv)
            comp = [i for i in range(n) if i not in adv_set]
            k_strat = k1 - len(adv)
            strat = self._stratified_sample(comp, k_strat, rng)
            first_set = set(adv) | set(strat)
            rest = [i for i in range(n) if i not in first_set]
            rng.shuffle(rest)
            return tuple(adv + strat + rest)

        # Unbiased stratified permutation covering all regimes/windows in Rung 1
        first = self._stratified_sample(list(range(n)), k1, rng)
        first_set = set(first)
        rest = [i for i in range(n) if i not in first_set]
        rng.shuffle(rest)
        return tuple(first + rest)

    @staticmethod
    def _stratified_sample(pool: List[int], k: int, rng: np.random.Generator) -> List[int]:
        if k <= 0 or not pool:
            return []
        if k >= len(pool):
            out = list(pool)
            rng.shuffle(out)
            return out
        edges = np.linspace(0, len(pool), k + 1, dtype=np.int64)
        picked: List[int] = []
        for s in range(k):
            lo, hi = int(edges[s]), int(edges[s + 1])
            if hi <= lo:
                hi = min(len(pool), lo + 1)
            idx = int(rng.integers(lo, hi))
            picked.append(pool[idx])
        return picked

    def _eval_missing(
        self,
        trace: EvalTrace,
        target_indices: Sequence[int],
        incumbent: Optional[EvalTrace],
    ) -> float:
        n = max(1, int(self.config.n_buckets))
        missing = [int(i) for i in target_indices if int(i) not in trace.cached]
        if not missing:
            vals = [trace.cached[int(i)] for i in target_indices]
            trace.score = aggregate_scores(vals, self.config)
            return 0.0
        delta_cost = len(missing) / float(n)
        try:
            raw_out = self.eval_slice(trace.candidate, missing)
            if len(raw_out) != len(missing):
                raise ValueError(f"eval_slice returned {len(raw_out)} values for {len(missing)} indices")
            for idx, val in zip(missing, raw_out):
                fv = float(val)
                if not math.isfinite(fv):
                    raise ValueError("non-finite bucket score")
                if incumbent is not None and idx in incumbent.cached:
                    if abs(fv - float(incumbent.cached[idx])) > self.config.hard_ceiling:
                        raise ValueError("hard_ceiling blowup")
                trace.cached[idx] = fv
        except Exception:
            trace.cost = min(1.0, trace.cost + delta_cost)
            trace.pruned_reason = "nonfinite_blowup"
            trace.score = float("-inf") if self.config.maximize else float("inf")
            return delta_cost

        trace.cost = min(1.0, len(trace.cached) / float(n))
        vals = [trace.cached[int(i)] for i in target_indices]
        trace.score = aggregate_scores(vals, self.config)
        return delta_cost

    def _passes_incumbent_veto(
        self,
        trace: EvalTrace,
        indices: Sequence[int],
        incumbent: Optional[EvalTrace],
        rung_idx: int,
        n_interim: int,
    ) -> Optional[str]:
        if incumbent is None or not incumbent.is_full or trace.pruned_reason is not None:
            return trace.pruned_reason
        k = len(indices)
        n = self.config.n_buckets
        if k >= n:
            return None

        # 1. Exact 0%-FNR algebraic veto for extremal min/max
        if _is_exact_extremal(self.config):
            cand_o = _orient(trace.score, self.config.maximize)
            inc_o = _orient(incumbent.score, self.config.maximize)
            if cand_o < inc_o - self.config.tol - 1e-12:
                return "exact_extremal_veto"
            return None

        # Geometric O'Brien-Fleming alpha spending strictly summing to <= config.alpha for any n_interim
        if n_interim <= 1:
            alpha_r = self.config.alpha
        else:
            # Weights 2^(r) / (2^n_interim - 1) spend conservatively early and sum exactly to 1.0
            denom = float((1 << n_interim) - 1)
            alpha_r = self.config.alpha * float(1 << rung_idx) / denom

        # 2. Paired-CRN FPC futility test for `mean`
        if self.config.aggregation == "mean" and k >= 10:
            diffs = np.array(
                [
                    _orient(trace.cached[i], self.config.maximize)
                    - _orient(incumbent.cached[i], self.config.maximize)
                    for i in indices
                ],
                dtype=np.float64,
            )
            mu = float(np.mean(diffs))
            sd = float(np.std(diffs, ddof=1))
            fpc = math.sqrt(max(0.0, 1.0 - float(k) / float(n)))
            se = (sd / math.sqrt(float(k))) * fpc
            t_crit = _t_crit_one_sided(k - 1, alpha_r)
            if mu + t_crit * se < -self.config.tol:
                return "futility_veto"
            return None

        # 3. FPC-scaled paired bootstrap futility test for `sharpe`
        if self.config.aggregation == "sharpe" and k >= 20:
            c_arr = np.array([trace.cached[i] for i in indices], dtype=np.float64)
            i_arr = np.array([incumbent.cached[i] for i in indices], dtype=np.float64)
            obs_diff = _orient(aggregate_scores(c_arr, self.config), self.config.maximize) - _orient(
                aggregate_scores(i_arr, self.config), self.config.maximize
            )
            fpc = math.sqrt(max(0.0, 1.0 - float(k) / float(n)))
            rng = np.random.default_rng(self.config.seed + 7919 * self._race_id + 31 * rung_idx)
            b_idx = rng.integers(0, k, size=(200, k))
            cb = c_arr[b_idx]
            ib = i_arr[b_idx]
            c_sh = cb.mean(axis=1) / np.maximum(cb.std(axis=1, ddof=1), 1e-9)
            i_sh = ib.mean(axis=1) / np.maximum(ib.std(axis=1, ddof=1), 1e-9)
            b_diffs = (c_sh - i_sh) if self.config.maximize else (i_sh - c_sh)
            scaled = obs_diff + fpc * (b_diffs - obs_diff)
            upper_q = float(np.percentile(scaled, 100.0 * (1.0 - alpha_r)))
            if upper_q < -self.config.tol:
                return "futility_veto"
        return None

    def eval_full(self, candidate: Any, cid: str = "cand") -> EvalTrace:
        n = max(1, int(self.config.n_buckets))
        tr = EvalTrace(cid=cid, candidate=candidate, n_buckets=n)
        self._eval_missing(tr, range(n), incumbent=None)
        tr.rung_reached = len(self._rung_sizes)
        return tr

    def _is_statistically_tied(
        self,
        leader: EvalTrace,
        challenger: EvalTrace,
        indices: Sequence[int],
    ) -> bool:
        """Uncertainty-aware halving guard: keep challenger if within 1.5*SE_fpc of leader."""
        k = len(indices)
        n = self.config.n_buckets
        if k < 4 or k >= n:
            return False
        if _is_exact_extremal(self.config):
            # In unanchored min/max screening, if scores are within 15% of leader's magnitude, keep both
            lo = _orient(leader.score, self.config.maximize)
            co = _orient(challenger.score, self.config.maximize)
            return (lo - co) <= 0.15 * max(1.0, abs(lo))
        if self.config.aggregation == "mean":
            diffs = np.array(
                [
                    _orient(leader.cached[i], self.config.maximize)
                    - _orient(challenger.cached[i], self.config.maximize)
                    for i in indices
                ],
                dtype=np.float64,
            )
            fpc = math.sqrt(max(0.0, 1.0 - float(k) / float(n)))
            se = (float(np.std(diffs, ddof=1)) / math.sqrt(float(k))) * fpc
            return float(np.mean(diffs)) <= 1.5 * se + 1e-12
        # Sharpe: keep challenger if oriented diff is within 0.25 (small-sample Sharpe SE ~ 1/sqrt(k))
        lo = _orient(leader.score, self.config.maximize)
        co = _orient(challenger.score, self.config.maximize)
        fpc = math.sqrt(max(0.0, 1.0 - float(k) / float(n)))
        return (lo - co) <= 1.5 * (1.0 / math.sqrt(float(k))) * fpc

    def _race_exact_extremal_unanchored(
        self,
        traces: List[EvalTrace],
        order: Tuple[int, ...],
        budget_left: Optional[float],
    ) -> RaceResult:
        """
        Exact Branch-and-Bound L0 screening for extremal `min`/`max` without an initial incumbent:
          1. Evaluate Rung 0 (~12%) on all K candidates to identify the sharpest anchor.
          2. Complete that 1 anchor to 100% -> establishes an exact algebraic bound `live_inc`.
          3. Screen remaining K-1 candidates against `live_inc` with 0%-FNR exact veto,
             tightening `live_inc` online whenever a stronger full survivor emerges.
        Guarantees 100% Top-1 identification (zero false negatives) when budget suffices!
        """
        n = max(1, int(self.config.n_buckets))
        k0 = max(1, min(n, int(round(0.12 * n))))
        k1 = max(k0, min(n, int(round(0.40 * n))))
        rungs_bb = [k0] + ([k1] if k1 > k0 and k1 < n else []) + ([n] if n > k0 else [])
        cost_spent = 0.0
        race_tag = self._race_id

        # Step 1: Rung 0 on affordable candidates (reserve tail (n - k0)/n for 1 full anchor)
        s0 = order[:k0]
        if budget_left is not None:
            inc0 = k0 / float(n)
            tail0 = float(n - k0) / float(n)
            max_aff = int(math.floor((budget_left - tail0 + 1e-12) / max(inc0, 1e-12)))
            if max_aff < 1:
                for t in traces:
                    t.pruned_reason = "budget_cap"
                return RaceResult(traces, [], None, 0.0, 0.0, order)
            entered = traces[:max_aff]
            for t in traces[max_aff:]:
                t.pruned_reason = "budget_cap"
        else:
            entered = list(traces)

        for t in entered:
            cost_spent += self._eval_missing(t, s0, incumbent=None)
            t.rung_reached = 1

        valid = [t for t in entered if t.pruned_reason is None]
        if not valid:
            return RaceResult(traces, [], None, round(cost_spent, 6), max(0.0, len(traces) - cost_spent), order)

        valid.sort(
            key=lambda t: (_orient(t.score, self.config.maximize), _tie_key(self.config.seed, race_tag, 0, t.cid)),
            reverse=True,
        )

        # Step 2: Finish top candidate to 100% -> initial full survivor
        anchor = valid[0]
        cost_spent += self._eval_missing(anchor, order[:n], incumbent=None)
        anchor.rung_reached = len(rungs_bb)
        survivors: List[EvalTrace] = [anchor] if (anchor.is_full and anchor.pruned_reason is None) else []
        keep_final = max(1, int(self.config.keep_final))
        # Exact Top-keep_final threshold: only prune once we have >= keep_final full survivors,
        # and ALWAYS compare against the k-th best (`survivors[keep_final - 1]`), never `survivors[0]`!
        bound_tr: Optional[EvalTrace] = survivors[keep_final - 1] if len(survivors) >= keep_final else None

        # Step 3: Screen remaining candidates against exact Top-keep_final bound (0%-FNR)
        for cand_tr in valid[1:]:
            if bound_tr is not None:
                # Check already-cached Rung 0 against bound_tr at ZERO extra cost!
                if _orient(cand_tr.score, self.config.maximize) < _orient(bound_tr.score, self.config.maximize) - self.config.tol - 1e-12:
                    cand_tr.pruned_reason = "exact_extremal_veto"
                    continue
            for r_pos, k_r in enumerate(rungs_bb[1:], start=2):
                slice_r = order[:k_r]
                if budget_left is not None:
                    need = len([i for i in slice_r if i not in cand_tr.cached]) / float(n)
                    tail = float(n - k_r) / float(n)
                    if cost_spent + need + tail > budget_left + 1e-12:
                        cand_tr.pruned_reason = "budget_cap"
                        break
                cost_spent += self._eval_missing(cand_tr, slice_r, incumbent=bound_tr)
                cand_tr.rung_reached = r_pos
                if cand_tr.pruned_reason is not None:
                    break
                if bound_tr is not None and k_r < n:
                    if _orient(cand_tr.score, self.config.maximize) < _orient(bound_tr.score, self.config.maximize) - self.config.tol - 1e-12:
                        cand_tr.pruned_reason = "exact_extremal_veto"
                        break
            if cand_tr.is_full and cand_tr.pruned_reason is None:
                survivors.append(cand_tr)
                survivors.sort(key=lambda t: _orient(t.score, self.config.maximize), reverse=True)
                if len(survivors) >= keep_final:
                    bound_tr = survivors[keep_final - 1]

        survivors = survivors[:keep_final] if len(survivors) > keep_final else survivors
        winner = survivors[0] if survivors else None
        ordered_traces = sorted(
            traces,
            key=lambda t: (1 if t.is_full else 0, t.rung_reached, _orient(t.score, self.config.maximize)),
            reverse=True,
        )
        return RaceResult(
            traces=ordered_traces,
            survivors=survivors,
            winner=winner,
            cost_spent=round(cost_spent, 6),
            full_equiv_saved=round(max(0.0, float(len(traces)) - cost_spent), 6),
            bucket_order=order,
        )

    def race_batch(
        self,
        candidates: Sequence[Tuple[str, Any]],
        incumbent: Optional[EvalTrace] = None,
        budget_left: Optional[float] = None,
    ) -> RaceResult:
        """Mode A: CRN Successive Halving with exact extremal veto & hard budget cap."""
        n = max(1, int(self.config.n_buckets))
        has_inc = incumbent is not None and incumbent.is_full
        rungs = _resolve_rung_sizes(self.config, has_incumbent=has_inc)
        order = self._next_bucket_order(incumbent, k1=rungs[0])
        traces = [EvalTrace(cid=cid, candidate=cand, n_buckets=n) for cid, cand in candidates]
        if not traces:
            return RaceResult([], [], None, 0.0, 0.0, order)

        # Cannot finish even 1 candidate to 100% under budget_left -> abort immediately
        if budget_left is not None and budget_left < 1.0 - 1e-12:
            for t in traces:
                t.pruned_reason = "budget_cap"
            return RaceResult(traces, [], None, 0.0, 0.0, order)

        # Exact Branch-and-Bound L0 screening when extremal min/max has no incumbent yet
        if _is_exact_extremal(self.config) and not has_inc and len(traces) >= 2 and n > 3:
            return self._race_exact_extremal_unanchored(traces, order, budget_left)

        cost_spent = 0.0
        n_rungs = len(rungs)
        n_interim = max(0, n_rungs - 1)
        active: List[EvalTrace] = list(traces)
        race_tag = self._race_id

        for r_idx, k_r in enumerate(rungs):
            if not active:
                break
            slice_r = order[:k_r]
            is_last = r_idx == n_rungs - 1

            # Hard budget guard: trim active set BEFORE evaluating rung so >= 1 survivor can reach 100%
            if budget_left is not None:
                rem = budget_left - cost_spent
                # Per-candidate incremental cost on this rung (all active have identical cached set so far)
                inc_cost = len([i for i in slice_r if i not in active[0].cached]) / float(n)
                finish_tail = 0.0 if is_last else float(n - k_r) / float(n)
                if inc_cost <= 1e-12:
                    max_afford = len(active)
                else:
                    usable = rem - finish_tail
                    max_afford = int(math.floor((usable + 1e-12) / inc_cost))
                if max_afford < 1:
                    for t in active:
                        t.pruned_reason = "budget_cap"
                    active = []
                    break
                if max_afford < len(active):
                    for t in active[max_afford:]:
                        t.pruned_reason = "budget_cap"
                    active = active[:max_afford]

            next_active: List[EvalTrace] = []
            for t in active:
                dc = self._eval_missing(t, slice_r, incumbent)
                cost_spent += dc
                t.rung_reached = r_idx + 1
                if t.pruned_reason is not None:
                    continue
                if not is_last:
                    veto = self._passes_incumbent_veto(t, slice_r, incumbent, r_idx, n_interim)
                    if veto is not None:
                        t.pruned_reason = veto
                        continue
                next_active.append(t)

            if not next_active:
                active = []
                break

            # Sort survivors by oriented score with deterministic random tie-breaker
            next_active.sort(
                key=lambda t: (
                    _orient(t.score, self.config.maximize),
                    _tie_key(self.config.seed, race_tag, r_idx, t.cid),
                ),
                reverse=True,
            )

            if is_last:
                active = [t for t in next_active if t.is_full]
            else:
                keep_floor = max(1, int(self.config.keep_final))
                if r_idx == n_rungs - 2:
                    n_keep = min(len(next_active), keep_floor)
                    # Uncertainty-aware L0 guard: when screening without incumbent, keep
                    # statistically tied challengers (up to keep_floor + 2) to protect Top-1.
                    if not has_inc and len(next_active) > n_keep:
                        leader = next_active[0]
                        cap_keep = min(len(next_active), keep_floor + 2)
                        while n_keep < cap_keep and self._is_statistically_tied(leader, next_active[n_keep], slice_r):
                            n_keep += 1
                else:
                    n_keep = max(keep_floor, int(math.ceil(len(next_active) / max(1.1, self.config.eta))))
                    n_keep = min(len(next_active), n_keep)
                for dropped in next_active[n_keep:]:
                    dropped.pruned_reason = "halved"
                active = next_active[:n_keep]

        survivors = [t for t in active if t.is_full]
        winner = survivors[0] if survivors else None
        # Order all traces: full survivors first (by oriented score), then pruned by rung & oriented score
        ordered_traces = sorted(
            traces,
            key=lambda t: (
                1 if t.is_full else 0,
                t.rung_reached,
                _orient(t.score, self.config.maximize),
            ),
            reverse=True,
        )
        saved = max(0.0, float(len(traces)) - cost_spent)
        return RaceResult(
            traces=ordered_traces,
            survivors=survivors,
            winner=winner,
            cost_spent=round(cost_spent, 6),
            full_equiv_saved=round(saved, 6),
            bucket_order=order,
        )

    def screen_one(
        self,
        candidate: Tuple[str, Any],
        incumbent: EvalTrace,
        budget_left: Optional[float] = None,
    ) -> RaceResult:
        """Mode B: K=1 multi-rung paired-CRN screening against full `incumbent`."""
        return self.race_batch([candidate], incumbent=incumbent, budget_left=budget_left)
