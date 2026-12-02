"""
Lean-DAG-RSI v9 Universal Idea Arena (`arena.py`).

Compact 3-level progressive template (~20-30 lines for user/LLM to fill):
  - L0 (required): `evaluate_slice` (or `evaluate_full`), `baseline`, `directions`
    -> CRN Batch-Racing screening + 3-Axis Decision Brief.
  - L1 (optional): `mutate` / `param_bounds`, `crossover`, `restart`
    -> Self-disabling per-arm discounted `OperatorBandit` + mandatory Racing gate
       on ALL operators (No-Harm guarantee).
  - L2 (optional): `blind_vault_eval` (`BlindVaultGuard`, max_calls=1) + `exact_verify`.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

if __package__:
    from .cache import EvalRuntime, canonical_candidate_hash
    from .cartridge import BlindVaultGuard
    from .racing import (
        AggregationMode,
        EvalTrace,
        RaceConfig,
        Racer,
        _orient,
        _t_crit_one_sided,
        aggregate_scores,
        complementarity_metrics,
        complementarity_score,
    )
    from .tree import DiscoveryTree, Node, _safe, save_tree
else:
    from cache import EvalRuntime, canonical_candidate_hash
    from cartridge import BlindVaultGuard
    from racing import (
        AggregationMode,
        EvalTrace,
        RaceConfig,
        Racer,
        _orient,
        _t_crit_one_sided,
        aggregate_scores,
        complementarity_metrics,
        complementarity_score,
    )
    from tree import DiscoveryTree, Node, _safe, save_tree


class _FullEvalAdapter:
    """Top-level picklable adapter wrapping scalar `evaluate_full` for `Racer` & `ProcessPoolExecutor`."""

    def __init__(self, fn: Callable[[Any], float]) -> None:
        self.fn = fn

    def __call__(self, cand: Any, idxs: Sequence[int]) -> List[float]:
        val = float(self.fn(cand))
        return [val] * len(idxs)


@dataclass
class ArenaSpec:
    # L0: Minimal required contract
    task_name: str
    baseline: Any
    directions: Dict[str, Any]
    evaluate_slice: Optional[Callable[[Any, Sequence[int]], Sequence[float]]] = None
    n_buckets: int = 1
    evaluate_full: Optional[Callable[[Any], float]] = None
    aggregation: AggregationMode = "mean"
    maximize: bool = True
    chronological: bool = False
    bucket_labels: Optional[Sequence[str]] = None
    # L1: Optional online search hooks
    mutate: Optional[Callable[[Any, np.random.Generator], Any]] = None
    param_bounds: Optional[Sequence[Tuple[float, float]]] = None
    crossover: Optional[Callable[[EvalTrace, EvalTrace], Any]] = None
    restart: Optional[Callable[[np.random.Generator], Any]] = None
    # L2: Optional verification & blind vault lock
    blind_vault_eval: Optional[Callable[[Any], Dict[str, Any]]] = None
    exact_verify: Optional[Callable[[Any], Tuple[bool, Dict[str, Any]]]] = None


class OperatorBandit:
    """
    Per-arm discounted Thompson Sampling over `{mutate, crossover, explore}`.
    Discounts ONLY the pulled arm (eliminating failure amnesia on broken operators),
    uses discrete +1.0 trial counts (rapid self-disabling), and scale-invariant
    efficiency normalization with Empirical Bayes shrinkage.
    """

    def __init__(
        self,
        arms: Sequence[str] = ("mutate", "crossover", "explore"),
        gamma: float = 0.85,
        seed: int = 0,
    ) -> None:
        self.arms = list(arms)
        self.gamma = float(gamma)
        self.rng = np.random.default_rng(seed)
        self.succ: Dict[str, float] = {a: 0.0 for a in self.arms}
        self.fail: Dict[str, float] = {a: 0.0 for a in self.arms}
        self.eff_sum: Dict[str, float] = {a: 0.0 for a in self.arms}
        self.pulls: Dict[str, int] = {a: 0 for a in self.arms}
        self.cost_by_arm: Dict[str, float] = {a: 0.0 for a in self.arms}
        self._pos_effs: List[float] = []

    def select(self, eligible: Sequence[str]) -> str:
        elig = [a for a in eligible if a in self.succ]
        if not elig:
            raise ValueError("OperatorBandit.select called with no eligible arms")
        # Ensure each eligible arm gets at least 1 cold-start probe before exploitation
        unprobed = [a for a in elig if self.pulls[a] == 0]
        if unprobed:
            return unprobed[0]

        best_arm = elig[0]
        best_val = -1.0
        for a in elig:
            p_hit = float(self.rng.beta(1.0 + self.succ[a], 1.0 + self.fail[a]))
            eff_shrink = (self.eff_sum[a] + 1.0) / (self.succ[a] + 1.0)
            val = p_hit * eff_shrink
            if val > best_val:
                best_val = val
                best_arm = a
        return best_arm

    def update(self, arm: str, gain: float, cost: float) -> None:
        if arm not in self.succ:
            return
        g = self.gamma
        # Per-arm discounting ONLY on selected arm
        self.succ[arm] *= g
        self.fail[arm] *= g
        self.eff_sum[arm] *= g
        self.pulls[arm] += 1
        c = max(float(cost), 0.05)
        self.cost_by_arm[arm] += float(cost)
        if gain > 1e-12:
            raw_eff = float(gain) / c
            self._pos_effs.append(raw_eff)
            scale = float(np.median(self._pos_effs[-20:])) if self._pos_effs else raw_eff
            e_norm = min(3.0, max(0.1, raw_eff / max(scale, 1e-12)))
            self.succ[arm] += 1.0
            self.eff_sum[arm] += e_norm
        else:
            self.fail[arm] += 1.0

    def summary(self) -> Dict[str, Dict[str, float]]:
        tot_cost = max(1e-9, sum(self.cost_by_arm.values()))
        return {
            a: {
                "pulls": float(self.pulls[a]),
                "cost": round(self.cost_by_arm[a], 4),
                "cost_share": round(self.cost_by_arm[a] / tot_cost, 4),
                "post_hit_rate": round((1.0 + self.succ[a]) / (2.0 + self.succ[a] + self.fail[a]), 4),
            }
            for a in self.arms
        }


def _generalization_ci95(
    cand: EvalTrace,
    base: EvalTrace,
    cfg: RaceConfig,
    seed: int,
) -> Tuple[float, float]:
    """Paired 95% CI WITHOUT FPC (for out-of-sample generalization in Decision Brief)."""
    common = sorted(set(cand.cached.keys()) & set(base.cached.keys()))
    k = len(common)
    if k < 2:
        d = _orient(cand.score, cfg.maximize) - _orient(base.score, cfg.maximize)
        return (float(d), float(d))
    c_arr = np.array([cand.cached[i] for i in common], dtype=np.float64)
    b_arr = np.array([base.cached[i] for i in common], dtype=np.float64)
    if cfg.aggregation == "mean":
        diffs = (c_arr - b_arr) if cfg.maximize else (b_arr - c_arr)
        mu = float(np.mean(diffs))
        se = float(np.std(diffs, ddof=1)) / math.sqrt(float(k))
        t_c = _t_crit_one_sided(k - 1, 0.025)
        return (float(mu - t_c * se), float(mu + t_c * se))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(500, k))
    boots = np.empty(500, dtype=np.float64)
    for b in range(500):
        s_c = aggregate_scores(c_arr[idx[b]], cfg)
        s_b = aggregate_scores(b_arr[idx[b]], cfg)
        boots[b] = _orient(s_c, cfg.maximize) - _orient(s_b, cfg.maximize)
    return (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def _build_diagnostics(
    champion: EvalTrace,
    base_trace: EvalTrace,
    branch_state: Dict[str, Dict[str, Any]],
    cfg: RaceConfig,
    bucket_labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build actionable per-bucket diagnostics bridging `Arena` -> human / outer-loop LLM."""

    def _lbl(idx: int) -> str:
        if bucket_labels is not None and 0 <= idx < len(bucket_labels):
            return str(bucket_labels[idx])
        return f"b{idx}"

    # 1. Champion worst buckets & regressions vs baseline
    champ_items: List[Tuple[float, Dict[str, Any]]] = []
    regressions: List[Tuple[float, Dict[str, Any]]] = []
    for idx in sorted(champion.cached.keys()):
        c_val = float(champion.cached[idx])
        c_o = _orient(c_val, cfg.maximize)
        b_val = float(base_trace.cached.get(idx, c_val))
        b_o = _orient(b_val, cfg.maximize)
        delta_b = c_o - b_o
        entry = {
            "bucket": int(idx),
            "label": _lbl(idx),
            "champion": c_val,
            "baseline": b_val,
            "delta_vs_base": delta_b,
        }
        champ_items.append((c_o, entry))
        if delta_b < -1e-12:
            regressions.append((delta_b, entry))

    champ_items.sort(key=lambda pair: (pair[0], pair[1]["bucket"]))
    regressions.sort(key=lambda pair: (pair[0], pair[1]["bucket"]))
    champion_worst = [e for _, e in champ_items[:5]]
    champion_regs = [e for _, e in regressions[:5]]

    # 2. Top complementary donors strictly anchored on champion (excluding blowups & noise/clones)
    donors_raw: List[Dict[str, Any]] = []
    for cid, bs in branch_state.items():
        tr: EvalTrace = bs["best"]
        if tr.cid == champion.cid or tr.pruned_reason == "nonfinite_blowup":
            continue
        cm = complementarity_metrics(champion, tr, cfg, anchor_is_u=True)
        if cm["oracle_union_gain"] <= 1e-12:
            continue
        common = sorted(set(champion.cached.keys()) & set(tr.cached.keys()))
        if cfg.aggregation == "sharpe":
            if len(common) < 12 or complementarity_score(champion, tr, common, cfg) <= 0.0:
                continue
        elif cfg.aggregation == "mean" and len(common) >= 8:
            if complementarity_score(champion, tr, common, cfg) <= 0.0:
                continue
        win_details: List[Tuple[float, Dict[str, Any]]] = []
        for idx in common:
            c_val = float(champion.cached[idx])
            d_val = float(tr.cached[idx])
            gain = _orient(d_val, cfg.maximize) - _orient(c_val, cfg.maximize)
            if gain > 1e-12:
                win_details.append(
                    (
                        gain,
                        {
                            "bucket": int(idx),
                            "label": _lbl(idx),
                            "champion": round(c_val, 6),
                            "donor": round(d_val, 6),
                            "gain": round(gain, 6),
                        },
                    )
                )
        if not win_details:
            continue
        win_details.sort(key=lambda pair: (-pair[0], pair[1]["bucket"]))
        donors_raw.append(
            {
                "donor_id": cid,
                "overlap_buckets": int(cm["overlap_buckets"]),
                "oracle_union_gain": cm["oracle_union_gain"],
                "se_union": cm["se_union"],
                "win_count": len(win_details),
                "top_buckets": [d for _, d in win_details[:5]],
            }
        )
    donors_raw.sort(key=lambda d: (-float(d["oracle_union_gain"]), -int(d["win_count"]), d["donor_id"]))

    # 3. Dead / unimproved buckets (no valid non-baseline branch beats baseline by > 1e-12)
    non_base_traces: List[EvalTrace] = [
        bs["best"] for bs in branch_state.values() if bs["best"].pruned_reason != "nonfinite_blowup"
    ]
    if (
        champion.cid != "baseline"
        and champion.pruned_reason != "nonfinite_blowup"
        and all(id(champion) != id(t) for t in non_base_traces)
    ):
        non_base_traces.append(champion)

    unimp: List[Tuple[float, Dict[str, Any]]] = []
    for idx in sorted(base_trace.cached.keys()):
        b_val = float(base_trace.cached[idx])
        b_o = _orient(b_val, cfg.maximize)
        best_o = b_o
        best_raw = b_val
        improved = False
        for tr in non_base_traces:
            if idx not in tr.cached:
                continue
            v_raw = float(tr.cached[idx])
            v_o = _orient(v_raw, cfg.maximize)
            tol_imp = 1e-12 * max(abs(b_o), abs(v_o), 1e-18)
            if v_o > b_o + tol_imp:
                improved = True
                break
            if v_o > best_o:
                best_o = v_o
                best_raw = v_raw
        if not improved:
            unimp.append(
                (
                    best_o,
                    {
                        "bucket": int(idx),
                        "label": _lbl(idx),
                        "baseline": b_val,
                        "best_score": best_raw,
                    },
                )
            )
    unimp.sort(key=lambda pair: (pair[0], pair[1]["bucket"]))
    is_extremal = (cfg.aggregation == "min" and cfg.maximize) or (cfg.aggregation == "max" and not cfg.maximize)
    base_score_o = _orient(float(base_trace.score), cfg.maximize)
    champ_score_o = _orient(float(champion.score), cfg.maximize)
    if is_extremal:
        # On extremal min/max, only bottleneck-tier unimproved buckets are blind spots (exclude slack buckets >> champion.score)
        below_champ_cnt = sum(
            1
            for bo, _ in unimp
            if bo <= champ_score_o + 1e-4 * max(abs(champ_score_o), abs(bo), 1e-12)
        )
    elif cfg.aggregation == "mean":
        has_above = any(
            bo > champ_score_o + 1e-9 * max(abs(champ_score_o), abs(bo), 1e-12)
            for bo, _ in unimp
        )
        champ_improved = champ_score_o > base_score_o + 1e-12 * max(abs(base_score_o), abs(champ_score_o), 1e-18)
        if has_above or champ_improved:
            below_champ_cnt = sum(
                1
                for bo, _ in unimp
                if bo < champ_score_o - 1e-9 * max(abs(champ_score_o), abs(bo), 1e-12)
            )
        else:
            below_champ_cnt = len(unimp)
    else:
        below_champ_cnt = len(unimp)

    return {
        "champion_worst_buckets": champion_worst,
        "champion_regressions": champion_regs,
        "top_donors": donors_raw[:3],
        "dead_buckets": {
            "count": len(unimp),
            "below_champion_count": int(below_champ_cnt),
            "total_buckets": int(cfg.n_buckets),
            "hardest": [e for _, e in unimp[:10]],
        },
    }


def _build_bounds_hooks(
    bounds: Sequence[Tuple[float, float]],
) -> Tuple[Callable[[Any, np.random.Generator], Any], Callable[[np.random.Generator], Any]]:
    lo = np.array([float(a) for a, _ in bounds], dtype=np.float64)
    hi = np.array([float(b) for _, b in bounds], dtype=np.float64)
    span = np.maximum(hi - lo, 1e-9)

    def _mut(state: Any, rng: np.random.Generator) -> np.ndarray:
        arr = np.asarray(state, dtype=np.float64).copy()
        step = rng.normal(0.0, 0.12 * span)
        return np.clip(arr + step, lo, hi)

    def _rst(rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(lo, hi)

    return _mut, _rst


class Arena:
    """Zero-LLM Universal Idea Screening & Adaptive Search Arena (v9.2)."""

    def __init__(
        self,
        spec: ArenaSpec,
        seed: int = 0,
        pool_dir: Optional[str] = None,
        cache_dir: Optional[str] = None,
        cache_version: str = "v1",
        memory_dir: Optional[str] = None,
    ) -> None:
        self.spec = spec
        self.seed = int(seed)
        self.pool_dir = pool_dir
        self.cache_dir = cache_dir
        self.cache_version = str(cache_version)
        self.memory_dir = memory_dir

        if spec.evaluate_slice is not None:
            self._eval_slice: Callable[[Any, Sequence[int]], Sequence[float]] = spec.evaluate_slice
            self._n_buckets = max(1, int(spec.n_buckets))
        elif spec.evaluate_full is not None:
            self._eval_slice = _FullEvalAdapter(spec.evaluate_full)
            self._n_buckets = 1
        else:
            raise ValueError("ArenaSpec requires either `evaluate_slice` or `evaluate_full`")

        if spec.bucket_labels is not None and len(spec.bucket_labels) != self._n_buckets:
            raise ValueError(
                f"bucket_labels length ({len(spec.bucket_labels)}) must equal n_buckets ({self._n_buckets})"
            )

        self._mutate = spec.mutate
        self._restart = spec.restart
        if spec.param_bounds is not None:
            bm, br = _build_bounds_hooks(spec.param_bounds)
            if self._mutate is None:
                self._mutate = bm
            if self._restart is None:
                self._restart = br

    def run(
        self,
        budget: float = 24.0,
        batch_size: int = 4,
        noise_probes: int = 1,
        max_workers: int = 1,
        executor: Literal["thread", "process"] = "thread",
    ) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed)
        has_l1 = any(x is not None for x in (self._mutate, self.spec.crossover, self._restart))
        l0_keep = min(2, len(self.spec.directions)) if (has_l1 and self.spec.crossover is not None) else 1
        keep_comp = l0_keep >= 2 and self.spec.aggregation in ("mean", "sharpe")
        cfg = RaceConfig(
            n_buckets=self._n_buckets,
            aggregation=self.spec.aggregation,
            maximize=self.spec.maximize,
            keep_final=max(1, l0_keep),
            keep_complementary=keep_comp,
            seed=self.seed,
        )
        with EvalRuntime(
            self._eval_slice,
            task_name=self.spec.task_name,
            n_buckets=self._n_buckets,
            cache_dir=self.cache_dir,
            cache_version=self.cache_version,
            max_workers=max_workers,
            executor=executor,
        ) as rt:
            return self._run_with_runtime(
                rt=rt,
                cfg=cfg,
                rng=rng,
                has_l1=has_l1,
                budget=budget,
                batch_size=batch_size,
                noise_probes=noise_probes,
            )

    def _run_with_runtime(
        self,
        rt: EvalRuntime,
        cfg: RaceConfig,
        rng: np.random.Generator,
        has_l1: bool,
        budget: float,
        batch_size: int,
        noise_probes: int,
    ) -> Dict[str, Any]:
        racer = Racer(rt, cfg)
        cost_spent = 0.0

        # --- Phase L0: Baseline + noise calibration + CRN Batch-Racing across directions ---
        base_trace = racer.eval_full(self.spec.baseline, cid="baseline")
        cost_spent += base_trace.cost
        probe_scores = [base_trace.score]
        if int(noise_probes) > 1:
            racer_uncached = Racer(rt.call_uncached, cfg)
            for p_i in range(int(noise_probes) - 1):
                if cost_spent + 1.0 > budget + 1e-9:
                    break
                pt = racer_uncached.eval_full(self.spec.baseline, cid=f"baseline_probe_{p_i + 1}")
                cost_spent += pt.cost
                probe_scores.append(pt.score)
        finite_probes = [float(s) for s in probe_scores if math.isfinite(float(s))]
        sigma_noise = float(np.std(finite_probes, ddof=1)) if len(finite_probes) >= 2 else 0.0
        two_sigma = 2.0 * sigma_noise

        dir_items = list(self.spec.directions.items())
        l0_race = racer.race_batch(dir_items, incumbent=None, budget_left=max(0.0, budget - cost_spent))
        cost_spent += l0_race.cost_spent

        # Branch registry: full traces only for L1 parents/champions; keep all L0 traces for brief
        all_traces: Dict[str, EvalTrace] = {"baseline": base_trace}
        branch_state: Dict[str, Dict[str, Any]] = {}
        for t in l0_race.traces:
            all_traces[t.cid] = t
            branch_state[t.cid] = {
                "best": t,
                "start_score": t.score,
                "prev_score": t.score,
                "branch_cost": t.cost,
                "recent_cost": 0.0,
                "stagnation_cost": 0.0,
                "l1_steps": 0,
            }

        full_branches: List[str] = [t.cid for t in l0_race.survivors]
        champion: EvalTrace = base_trace
        for cid in full_branches:
            t = all_traces[cid]
            if _orient(t.score, cfg.maximize) > _orient(champion.score, cfg.maximize):
                champion = t

        # --- Phase L1: Self-Disabling Operator Bandit + Mandatory Racing Gate ---
        bandit = OperatorBandit(arms=("mutate", "crossover", "explore"), gamma=0.85, seed=self.seed + 101)
        used_xo_pairs: set = set()
        unscreened_dirs = [t.cid for t in l0_race.traces if not t.is_full and t.pruned_reason != "nonfinite_blowup"]
        l1_iter = 0
        # Use keep_final=1 for L1 racing rounds (focus compute on best child of each batch)
        l1_racer = Racer(
            rt,
            RaceConfig(
                n_buckets=self._n_buckets,
                aggregation=self.spec.aggregation,
                maximize=self.spec.maximize,
                keep_final=1,
                keep_complementary=False,
                seed=self.seed + 503,
            ),
        )

        def _best_xo_pair() -> Optional[Tuple[str, str, Dict[str, Any]]]:
            if self.spec.crossover is None or len(full_branches) < 2:
                return None
            best_p = None
            best_g = 0.0
            for i in range(len(full_branches)):
                for j in range(i + 1, len(full_branches)):
                    ui, vj = full_branches[i], full_branches[j]
                    tu, tv = branch_state[ui]["best"], branch_state[vj]["best"]
                    # Key by current trace IDs (tu.cid, tv.cid) so mutated improved branches can re-cross!
                    key = (min(tu.cid, tv.cid), max(tu.cid, tv.cid))
                    if key in used_xo_pairs:
                        continue
                    cm = complementarity_metrics(tu, tv, cfg, anchor_is_u=False)
                    if cfg.aggregation == "sharpe":
                        common_xo = sorted(set(tu.cached.keys()) & set(tv.cached.keys()))
                        hi_xo, lo_xo = (
                            (tu, tv)
                            if _orient(tu.score, cfg.maximize) >= _orient(tv.score, cfg.maximize)
                            else (tv, tu)
                        )
                        if len(common_xo) < 12 or complementarity_score(hi_xo, lo_xo, common_xo, cfg) <= 0.0:
                            continue
                    if cm["oracle_union_gain"] > best_g + 1e-12:
                        best_g = cm["oracle_union_gain"]
                        best_p = (ui, vj, cm)
            return best_p

        while has_l1 and (budget - cost_spent) >= 1.0 - 1e-9:
            l1_iter += 1
            eligible: List[str] = []
            if self._mutate is not None and (full_branches or champion is not None):
                eligible.append("mutate")
            xo_pair = _best_xo_pair()
            if xo_pair is not None:
                eligible.append("crossover")
            if unscreened_dirs or self._restart is not None:
                eligible.append("explore")
            if not eligible:
                break

            arm = bandit.select(eligible)
            rem_b = budget - cost_spent

            if arm == "mutate":
                # Pick highest-scoring non-stagnant full branch (or champion)
                ranked_br = sorted(
                    full_branches,
                    key=lambda c: _orient(branch_state[c]["best"].score, cfg.maximize),
                    reverse=True,
                )
                target_cid = ranked_br[0] if ranked_br else "baseline"
                for c in ranked_br:
                    if branch_state[c]["stagnation_cost"] < 4.0:
                        target_cid = c
                        break
                parent_tr = branch_state[target_cid]["best"] if target_cid in branch_state else champion
                cands = [
                    (f"mut_{l1_iter}_{k}", self._mutate(parent_tr.candidate, rng))
                    for k in range(max(1, int(batch_size)))
                ]
                res = l1_racer.race_batch(cands, incumbent=parent_tr, budget_left=rem_b)
                cost_spent += res.cost_spent
                gain = 0.0
                if target_cid in branch_state:
                    bs = branch_state[target_cid]
                    bs["branch_cost"] += res.cost_spent
                    bs["recent_cost"] += res.cost_spent
                    bs["l1_steps"] += 1
                    if res.winner is not None and _orient(res.winner.score, cfg.maximize) > _orient(parent_tr.score, cfg.maximize) + 1e-12:
                        gain = _orient(res.winner.score, cfg.maximize) - _orient(parent_tr.score, cfg.maximize)
                        bs["prev_score"] = parent_tr.score
                        bs["best"] = res.winner
                        bs["stagnation_cost"] = 0.0
                        all_traces[res.winner.cid] = res.winner
                        if _orient(res.winner.score, cfg.maximize) > _orient(champion.score, cfg.maximize):
                            champion = res.winner
                    else:
                        bs["stagnation_cost"] += res.cost_spent
                elif res.winner is not None and _orient(res.winner.score, cfg.maximize) > _orient(champion.score, cfg.maximize):
                    gain = _orient(res.winner.score, cfg.maximize) - _orient(champion.score, cfg.maximize)
                    champion = res.winner
                bandit.update("mutate", gain, res.cost_spent)

            elif arm == "crossover" and xo_pair is not None and self.spec.crossover is not None:
                ui, vj, _ = xo_pair
                tu, tv = branch_state[ui]["best"], branch_state[vj]["best"]
                used_xo_pairs.add((min(tu.cid, tv.cid), max(tu.cid, tv.cid)))
                if _orient(tv.score, cfg.maximize) > _orient(tu.score, cfg.maximize):
                    tu, tv = tv, tu
                child_cand = self.spec.crossover(tu, tv)
                cid_xo = f"xo_{l1_iter}_{ui[:14]}_{vj[:14]}"
                res = l1_racer.screen_one((cid_xo, child_cand), incumbent=champion, budget_left=rem_b)
                cost_spent += res.cost_spent
                gain = 0.0
                if res.winner is not None:
                    w = res.winner
                    all_traces[w.cid] = w
                    parent_max = max(_orient(tu.score, cfg.maximize), _orient(tv.score, cfg.maximize))
                    w_o = _orient(w.score, cfg.maximize)
                    if w_o > parent_max + 1e-12:
                        gain = w_o - parent_max
                    if w_o > min(_orient(tu.score, cfg.maximize), _orient(tv.score, cfg.maximize)):
                        full_branches.append(w.cid)
                        branch_state[w.cid] = {
                            "best": w,
                            "start_score": w.score,
                            "prev_score": w.score,
                            "branch_cost": res.cost_spent,
                            "recent_cost": res.cost_spent,
                            "stagnation_cost": 0.0,
                            "l1_steps": 1,
                        }
                    if w_o > _orient(champion.score, cfg.maximize):
                        champion = w
                bandit.update("crossover", gain, res.cost_spent)

            else:  # "explore"
                cands_exp: List[Tuple[str, Any]] = []
                while unscreened_dirs and len(cands_exp) < max(1, int(batch_size)):
                    d_cid = unscreened_dirs.pop(0)
                    cands_exp.append((f"{d_cid}_exp{l1_iter}", all_traces[d_cid].candidate))
                while self._restart is not None and len(cands_exp) < max(1, int(batch_size)):
                    cands_exp.append((f"rst_{l1_iter}_{len(cands_exp)}", self._restart(rng)))
                if not cands_exp:
                    break
                res = l1_racer.race_batch(cands_exp, incumbent=champion, budget_left=rem_b)
                cost_spent += res.cost_spent
                gain = 0.0
                if res.winner is not None:
                    w = res.winner
                    all_traces[w.cid] = w
                    w_o = _orient(w.score, cfg.maximize)
                    c_o = _orient(champion.score, cfg.maximize)
                    if w_o > c_o + 1e-12:
                        gain = w_o - c_o
                        champion = w
                    full_branches.append(w.cid)
                    branch_state[w.cid] = {
                        "best": w,
                        "start_score": w.score,
                        "prev_score": w.score,
                        "branch_cost": res.cost_spent,
                        "recent_cost": res.cost_spent,
                        "stagnation_cost": 0.0,
                        "l1_steps": 1,
                    }
                bandit.update("explore", gain, res.cost_spent)

            if res.cost_spent <= 1e-12:
                break

        # --- Phase L2: Single-shot exact verification & BlindVaultGuard (+ persistent vault_audit) ---
        l2_audit: Dict[str, Any] = {}
        vault_overfit = False
        if self.spec.exact_verify is not None:
            ok_ex, info_ex = self.spec.exact_verify(champion.candidate)
            l2_audit["exact_verify"] = {"ok": bool(ok_ex), "info": info_ex}
        if self.spec.blind_vault_eval is not None:
            if rt.cache is not None:
                raw_hash = canonical_candidate_hash(champion.candidate)
                prior_opens = rt.cache.get_vault_opens(rt.task_name)
                champ_hash = (
                    raw_hash
                    if raw_hash is not None
                    else f"uncacheable:{champion.cid}:open{len(prior_opens) + 1}"
                )
                prior_distinct = {row["cand_hash"] for row in prior_opens}
                matched = next(
                    (row for row in prior_opens if raw_hash is not None and row["cand_hash"] == raw_hash),
                    None,
                )
                if matched is not None:
                    v_rep = matched["report"]
                    unique_opened = len(prior_distinct)
                    l2_audit["blind_vault"] = v_rep
                    l2_audit["vault_audit"] = {
                        "prior_opens": len(prior_opens),
                        "unique_champions_opened": unique_opened,
                        "replayed": True,
                        "reopened_new_champion": False,
                        "holdout_compromised": unique_opened > 1,
                    }
                else:
                    guard = BlindVaultGuard(self.spec.blind_vault_eval, max_calls=1)
                    v_rep = guard.evaluate_once(champion.candidate)
                    rt.cache.record_vault_open(rt.task_name, champ_hash, self.seed, v_rep)
                    unique_opened = len(prior_distinct | {champ_hash})
                    l2_audit["blind_vault"] = v_rep
                    l2_audit["vault_audit"] = {
                        "prior_opens": len(prior_opens),
                        "unique_champions_opened": unique_opened,
                        "replayed": False,
                        "reopened_new_champion": len(prior_opens) > 0,
                        "holdout_compromised": unique_opened > 1,
                    }
            else:
                guard = BlindVaultGuard(self.spec.blind_vault_eval, max_calls=1)
                v_rep = guard.evaluate_once(champion.candidate)
                l2_audit["blind_vault"] = v_rep
            dev_delta = _orient(champion.score, cfg.maximize) - _orient(base_trace.score, cfg.maximize)
            if "delta_vs_baseline" in v_rep and float(v_rep["delta_vs_baseline"]) <= 0.0 < dev_delta:
                vault_overfit = True

        # --- Build 3-Axis Decision Brief ---
        champ_o = _orient(champion.score, cfg.maximize)
        base_o = _orient(base_trace.score, cfg.maximize)
        directions_brief: List[Dict[str, Any]] = []
        for cid, bs in branch_state.items():
            tr: EvalTrace = bs["best"]
            delta = _orient(tr.score, cfg.maximize) - base_o
            ci_lo, ci_hi = _generalization_ci95(tr, base_trace, cfg, seed=self.seed + len(directions_brief) + 1)
            comp = (
                complementarity_metrics(champion, tr, cfg, anchor_is_u=True)
                if (tr.cid != champion.cid and tr.pruned_reason != "nonfinite_blowup")
                else {
                    "overlap_buckets": 0 if tr.pruned_reason == "nonfinite_blowup" else len(tr.cached),
                    "oracle_union_gain": 0.0,
                    "se_union": 0.0,
                    "v_beats_u_buckets": [],
                }
            )
            # Axis 2: observed growth velocity
            if bs["l1_steps"] == 0:
                vel = None
                vel_status = "UNPROBED_L0"
            else:
                tot_gain = _orient(tr.score, cfg.maximize) - _orient(bs["start_score"], cfg.maximize)
                vel = round(tot_gain / max(bs["branch_cost"], 0.05), 6)
                vel_status = "CLIMBING" if bs["stagnation_cost"] < 2.0 else "PLATEAU"

            # Chronological split overfit check (first half vs second half)
            chrono_overfit = False
            if self.spec.chronological and tr.is_full and self._n_buckets >= 10:
                half = self._n_buckets // 2
                h1 = [_orient(tr.cached[i], cfg.maximize) - _orient(base_trace.cached[i], cfg.maximize) for i in range(half)]
                h2 = [_orient(tr.cached[i], cfg.maximize) - _orient(base_trace.cached[i], cfg.maximize) for i in range(half, self._n_buckets)]
                se2 = float(np.std(h2, ddof=1)) / math.sqrt(len(h2)) if len(h2) >= 2 else 0.0
                if float(np.mean(h1)) > 0.0 and float(np.mean(h2)) < -2.0 * se2:
                    chrono_overfit = True

            common_tr = sorted(set(champion.cached.keys()) & set(tr.cached.keys()))
            comp_filter_ok = True
            if tr.cid != champion.cid and tr.pruned_reason != "nonfinite_blowup":
                if cfg.aggregation == "sharpe":
                    comp_filter_ok = len(common_tr) >= 12 and complementarity_score(champion, tr, common_tr, cfg) > 0.0
                elif cfg.aggregation == "mean" and len(common_tr) >= 8:
                    comp_filter_ok = complementarity_score(champion, tr, common_tr, cfg) > 0.0

            is_comp = (
                tr.cid != champion.cid
                and tr.pruned_reason != "nonfinite_blowup"
                and comp_filter_ok
                and comp["overlap_buckets"] >= max(2, int(0.1 * self._n_buckets))
                and comp["oracle_union_gain"] > max(2.0 * comp["se_union"], 1e-9)
            )
            if tr.pruned_reason == "nonfinite_blowup":
                tag = "NOISE_DEAD"
            elif tr.cid == champion.cid and (vault_overfit or chrono_overfit):
                tag = "OVERFIT_RISK"
            elif tr.cid == champion.cid and delta > two_sigma:
                tag = "WINNER"
            elif chrono_overfit:
                tag = "OVERFIT_RISK"
            elif vel_status == "CLIMBING" or (ci_hi > (champ_o - base_o) and delta > 0.0):
                tag = "HIGH_POTENTIAL"
            elif is_comp:
                tag = "COMPLEMENTARY"
            elif ci_hi <= 0.0 and delta <= two_sigma:
                tag = "NOISE_DEAD"
            else:
                tag = "CONTENDER"

            directions_brief.append(
                {
                    "direction_id": cid,
                    "tag": tag,
                    "is_full": tr.is_full,
                    "pruned_reason": tr.pruned_reason,
                    "proven_quality": {
                        "score": float(tr.score),
                        "delta_vs_baseline": float(delta),
                        "ci95_lo": ci_lo,
                        "ci95_hi": ci_hi,
                        "two_sigma_noise": float(two_sigma),
                    },
                    "growth_velocity": {
                        "velocity": vel,
                        "status": vel_status,
                        "branch_cost": round(float(bs["branch_cost"]), 4),
                        "l1_steps": int(bs["l1_steps"]),
                    },
                    "complementarity": comp,
                }
            )

        directions_brief.sort(
            key=lambda d: (1 if d["is_full"] else 0, d["proven_quality"]["delta_vs_baseline"]),
            reverse=True,
        )

        diagnostics = _build_diagnostics(
            champion=champion,
            base_trace=base_trace,
            branch_state=branch_state,
            cfg=cfg,
            bucket_labels=self.spec.bucket_labels,
        )

        cache_stats = rt.stats()
        if rt.cache is not None and sigma_noise > 1e-15:
            cache_stats["stochastic_evaluator_warning"] = True

        report: Dict[str, Any] = {
            "task_name": self.spec.task_name,
            "aggregation": self.spec.aggregation,
            "maximize": bool(self.spec.maximize),
            "baseline_score": float(base_trace.score),
            "champion_id": champion.cid,
            "champion_score": float(champion.score),
            "champion_delta": float(champ_o - base_o),
            "champion_candidate": champion.candidate,
            "cost_spent": round(cost_spent, 6),
            "budget": float(budget),
            "l0_cost": l0_race.cost_spent,
            "l0_saved": l0_race.full_equiv_saved,
            "two_sigma_noise": float(two_sigma),
            "bandit": bandit.summary(),
            "directions": directions_brief,
            "diagnostics": diagnostics,
            "cache_stats": cache_stats,
            "l2_audit": l2_audit,
        }

        # Optional strictly read-only post-run cross-domain hints (zero numeric search impact)
        if self.memory_dir is not None:
            if __package__:
                from .memory_bank import MechanismBank
            else:
                from memory_bank import MechanismBank
            report["memory_hints"] = MechanismBank(self.memory_dir).advise(report, limit=2)

        # Optional persistence into pool_dir (tree + underscore-prefixed _arena_brief.json)
        if self.pool_dir is not None:
            tree = DiscoveryTree(
                task=self.spec.task_name,
                baseline_score=round(float(base_trace.score), 4),
                max_parallelism=max(1, int(batch_size)),
            )
            tree.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=round(float(base_trace.score), 4)))
            for b_idx, d_item in enumerate(directions_brief):
                raw_sc = float(d_item["proven_quality"]["score"])
                node_sc = round(raw_sc, 4) if math.isfinite(raw_sc) else 0.0
                tree.add(
                    Node(
                        id=d_item["direction_id"],
                        parent_id="root",
                        branch=b_idx,
                        attempt=1,
                        score=node_sc,
                        fail_class="ok" if d_item["pruned_reason"] != "nonfinite_blowup" else "algorithmic_failure",
                        meta={"tag": d_item["tag"], "is_full": d_item["is_full"]},
                    )
                )
            save_tree(tree, pool_dir=self.pool_dir)
            t_dir = os.path.join(self.pool_dir, _safe(self.spec.task_name))
            os.makedirs(t_dir, exist_ok=True)
            serializable = _sanitize_json_finite(
                {k: v for k, v in report.items() if k != "champion_candidate"}
            )
            with open(os.path.join(t_dir, "_arena_brief.json"), "w", encoding="utf-8", newline="\n") as fh:
                json.dump(serializable, fh, indent=2, allow_nan=False)

        return report


def _sanitize_json_finite(obj: Any) -> Any:
    """Replace non-finite floats with None for strict RFC-8259 JSON (`allow_nan=False`)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_finite(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json_finite(v) for v in obj]
    return obj


def _ascii(val: Any) -> str:
    return str(val).encode("ascii", "replace").decode("ascii")


def format_brief(report: Dict[str, Any]) -> str:
    """Compact strictly-ASCII 3-Axis Decision Brief + Diagnostics safe for Windows cp1251/cp1252."""
    lines = [
        f"=== ARENA v9 DECISION BRIEF: {_ascii(report['task_name'])} ===",
        f"Baseline: {report['baseline_score']:.4f} | Champion: {_ascii(report['champion_id'])} ({report['champion_score']:.4f}, delta={report['champion_delta']:+.4f})",
        f"Compute: {report['cost_spent']:.2f} / {report['budget']:.2f} evals (L0 cost={report['l0_cost']:.2f}, saved={report['l0_saved']:.2f}) | 2*sigma={report['two_sigma_noise']:.4f}",
    ]
    cstats = report.get("cache_stats") or {}
    if cstats.get("enabled"):
        lines.append(
            f"Cache: hits={int(cstats.get('hits', 0))} misses={int(cstats.get('misses', 0))} "
            f"executed={float(cstats.get('compute_evals_executed', 0.0)):.2f} evals "
            f"saved={float(cstats.get('compute_evals_saved', 0.0)):.2f} evals"
        )
    lines.append("")
    lines.append("Directions (3-Axis Verdict):")
    for d in report["directions"]:
        pq = d["proven_quality"]
        gv = d["growth_velocity"]
        cp = d["complementarity"]
        vel_s = "n/a" if gv["velocity"] is None else f"{gv['velocity']:+.4f}/eval"
        lines.append(
            f"  [{_ascii(d['tag']):14s}] {_ascii(d['direction_id']):18s} score={pq['score']:.4f} "
            f"(d={pq['delta_vs_baseline']:+.4f}, CI95=[{pq['ci95_lo']:+.4f},{pq['ci95_hi']:+.4f}]) "
            f"| vel={vel_s} ({_ascii(gv['status'])}) | union_gain={cp['oracle_union_gain']:+.4f} (n={cp['overlap_buckets']})"
        )
    diag = report.get("diagnostics") or {}
    if diag:
        lines.append("")
        lines.append("Diagnostics:")
        worst = diag.get("champion_worst_buckets") or []
        if worst:
            w_str = ", ".join(
                f"{_ascii(item['label'])}={item['champion']:.3f}(d={item['delta_vs_base']:+.3f})"
                for item in worst[:3]
            )
            lines.append(f"  Champion worst: {w_str}")
        regs = diag.get("champion_regressions") or []
        if regs:
            r_str = ", ".join(
                f"{_ascii(item['label'])}({item['delta_vs_base']:+.3f})"
                for item in regs[:3]
            )
            lines.append(f"  Champion regressions: {r_str}")
        donors = diag.get("top_donors") or []
        for dn in donors[:2]:
            b_str = ", ".join(
                f"{_ascii(b['label'])}(+{b['gain']:.3f})"
                for b in (dn.get("top_buckets") or [])[:3]
            )
            lines.append(
                f"  Hybrid opportunity: {_ascii(dn['donor_id'])} "
                f"(union={dn['oracle_union_gain']:+.4f}, wins={dn['win_count']}/{dn['overlap_buckets']}): {b_str}"
            )
        dead = diag.get("dead_buckets") or {}
        if int(dead.get("count", 0)) > 0:
            hard = dead.get("hardest") or []
            h_str = ", ".join(f"{_ascii(b['label'])}={b['best_score']:.3f}" for b in hard[:3])
            lines.append(
                f"  Unimproved buckets: {int(dead['count'])}/{int(dead.get('total_buckets', 0))} (hardest: {h_str})"
            )
    if report.get("bandit"):
        lines.append("")
        lines.append("Operator Bandit Shares:")
        for arm, st in report["bandit"].items():
            lines.append(
                f"  {_ascii(arm):10s}: pulls={int(st['pulls'])} cost={st['cost']:.2f} "
                f"share={100.0 * st['cost_share']:.1f}% hit_rate={st['post_hit_rate']:.2f}"
            )
    l2 = report.get("l2_audit") or {}
    if l2:
        lines.append("")
        lines.append(f"L2 Audit: {json.dumps(l2, ensure_ascii=True)}")
        va = l2.get("vault_audit") or {}
        if va.get("holdout_compromised") or va.get("reopened_new_champion"):
            n_uniq = int(va.get("unique_champions_opened", max(2, int(va.get("prior_opens", 1)) + 1)))
            lines.append(
                f"[WARNING] Blind Vault has been opened for {n_uniq} distinct champions on this task "
                "-- holdout independence compromised."
            )
    mh = report.get("memory_hints") or {}
    mh_hints = mh.get("hints") or []
    mh_warn = mh.get("warning")
    if mh_hints or mh_warn:
        syms_s = ", ".join(_ascii(s) for s in (mh.get("symptoms") or []))
        lines.append("")
        lines.append(f"Cross-Domain Memory Hints (symptoms: {syms_s}):")
        if mh_warn:
            lines.append(f"  [WARNING] {_ascii(mh_warn)}")
        for h in mh_hints[:2]:
            tag_h = "TRAP" if h.get("kind") == "trap" else "MECH"
            g_lbl = "falsifier" if h.get("kind") == "trap" else "fails_when"
            lines.append(
                f"  [{tag_h}] {_ascii(h.get('title', ''))} (from {_ascii(h.get('source_task', ''))}): "
                f"{_ascii(h.get('action', ''))} | {g_lbl}: {_ascii(h.get('guard_condition', ''))}"
            )
    return "\n".join(lines)
