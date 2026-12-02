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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

if __package__:
    from .cartridge import BlindVaultGuard
    from .racing import (
        AggregationMode,
        EvalTrace,
        RaceConfig,
        Racer,
        _orient,
        _t_crit_one_sided,
        aggregate_scores,
    )
    from .tree import DiscoveryTree, Node, _safe, save_tree
else:
    from cartridge import BlindVaultGuard
    from racing import (
        AggregationMode,
        EvalTrace,
        RaceConfig,
        Racer,
        _orient,
        _t_crit_one_sided,
        aggregate_scores,
    )
    from tree import DiscoveryTree, Node, _safe, save_tree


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
        return (round(d, 6), round(d, 6))
    c_arr = np.array([cand.cached[i] for i in common], dtype=np.float64)
    b_arr = np.array([base.cached[i] for i in common], dtype=np.float64)
    if cfg.aggregation == "mean":
        diffs = (c_arr - b_arr) if cfg.maximize else (b_arr - c_arr)
        mu = float(np.mean(diffs))
        se = float(np.std(diffs, ddof=1)) / math.sqrt(float(k))
        t_c = _t_crit_one_sided(k - 1, 0.025)
        return (round(mu - t_c * se, 6), round(mu + t_c * se, 6))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(500, k))
    boots = np.empty(500, dtype=np.float64)
    for b in range(500):
        s_c = aggregate_scores(c_arr[idx[b]], cfg)
        s_b = aggregate_scores(b_arr[idx[b]], cfg)
        boots[b] = _orient(s_c, cfg.maximize) - _orient(s_b, cfg.maximize)
    return (round(float(np.percentile(boots, 2.5)), 6), round(float(np.percentile(boots, 97.5)), 6))


def _complementarity_metrics(
    u: EvalTrace,
    v: EvalTrace,
    cfg: RaceConfig,
) -> Dict[str, Any]:
    """Compute complementarity strictly over common cached buckets S_common."""
    common = sorted(set(u.cached.keys()) & set(v.cached.keys()))
    if not common:
        return {"overlap_buckets": 0, "oracle_union_gain": 0.0, "se_union": 0.0, "v_beats_u_buckets": []}
    u_o = np.array([_orient(u.cached[i], cfg.maximize) for i in common], dtype=np.float64)
    v_o = np.array([_orient(v.cached[i], cfg.maximize) for i in common], dtype=np.float64)
    best_single_is_u = float(np.mean(u_o)) >= float(np.mean(v_o))
    anchor = u_o if best_single_is_u else v_o
    union_vec = np.maximum(u_o, v_o)
    gains = union_vec - anchor
    mean_gain = float(np.mean(gains))
    se_gain = (float(np.std(gains, ddof=1)) / math.sqrt(len(common))) if len(common) >= 2 else 0.0
    v_wins = [common[idx] for idx in range(len(common)) if v_o[idx] > u_o[idx] + 1e-12]
    v_wins.sort(key=lambda b_i: _orient(v.cached[b_i], cfg.maximize) - _orient(u.cached[b_i], cfg.maximize), reverse=True)
    return {
        "overlap_buckets": len(common),
        "oracle_union_gain": round(mean_gain, 6),
        "se_union": round(se_gain, 6),
        "v_beats_u_buckets": v_wins[:10],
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
    """Zero-LLM Universal Idea Screening & Adaptive Search Arena (v9)."""

    def __init__(
        self,
        spec: ArenaSpec,
        seed: int = 0,
        pool_dir: Optional[str] = None,
    ) -> None:
        self.spec = spec
        self.seed = int(seed)
        self.pool_dir = pool_dir

        if spec.evaluate_slice is not None:
            self._eval_slice = spec.evaluate_slice
            self._n_buckets = max(1, int(spec.n_buckets))
        elif spec.evaluate_full is not None:
            ef = spec.evaluate_full
            self._eval_slice = lambda cand, idxs: [float(ef(cand))] * len(idxs)
            self._n_buckets = 1
        else:
            raise ValueError("ArenaSpec requires either `evaluate_slice` or `evaluate_full`")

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
    ) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed)
        has_l1 = any(x is not None for x in (self._mutate, self.spec.crossover, self._restart))
        l0_keep = min(2, len(self.spec.directions)) if (has_l1 and self.spec.crossover is not None) else 1
        cfg = RaceConfig(
            n_buckets=self._n_buckets,
            aggregation=self.spec.aggregation,
            maximize=self.spec.maximize,
            keep_final=max(1, l0_keep),
            seed=self.seed,
        )
        racer = Racer(self._eval_slice, cfg)
        cost_spent = 0.0

        # --- Phase L0: Baseline + noise calibration + CRN Batch-Racing across directions ---
        base_trace = racer.eval_full(self.spec.baseline, cid="baseline")
        cost_spent += base_trace.cost
        probe_scores = [base_trace.score]
        for p_i in range(max(0, int(noise_probes) - 1)):
            if cost_spent + 1.0 > budget + 1e-9:
                break
            pt = racer.eval_full(self.spec.baseline, cid=f"baseline_probe_{p_i + 1}")
            cost_spent += pt.cost
            probe_scores.append(pt.score)
        sigma_noise = float(np.std(probe_scores, ddof=1)) if len(probe_scores) >= 2 else 0.0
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
            self._eval_slice,
            RaceConfig(
                n_buckets=self._n_buckets,
                aggregation=self.spec.aggregation,
                maximize=self.spec.maximize,
                keep_final=1,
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
                    cm = _complementarity_metrics(tu, tv, cfg)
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
                cid_xo = f"xo_{l1_iter}_{ui}_{vj}"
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

        # --- Phase L2: Single-shot exact verification & BlindVaultGuard ---
        l2_audit: Dict[str, Any] = {}
        vault_overfit = False
        if self.spec.exact_verify is not None:
            ok_ex, info_ex = self.spec.exact_verify(champion.candidate)
            l2_audit["exact_verify"] = {"ok": bool(ok_ex), "info": info_ex}
        if self.spec.blind_vault_eval is not None:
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
            comp = _complementarity_metrics(champion, tr, cfg) if tr.cid != champion.cid else {
                "overlap_buckets": len(tr.cached),
                "oracle_union_gain": 0.0,
                "se_union": 0.0,
                "v_beats_u_buckets": [],
            }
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

            is_comp = (
                tr.cid != champion.cid
                and comp["overlap_buckets"] >= max(2, int(0.1 * self._n_buckets))
                and comp["oracle_union_gain"] > max(2.0 * comp["se_union"], 1e-9)
            )
            if tr.cid == champion.cid and delta > two_sigma:
                tag = "OVERFIT_RISK" if (vault_overfit or chrono_overfit) else "WINNER"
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
                        "score": round(float(tr.score), 6),
                        "delta_vs_baseline": round(delta, 6),
                        "ci95_lo": ci_lo,
                        "ci95_hi": ci_hi,
                        "two_sigma_noise": round(two_sigma, 6),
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

        report: Dict[str, Any] = {
            "task_name": self.spec.task_name,
            "baseline_score": round(float(base_trace.score), 6),
            "champion_id": champion.cid,
            "champion_score": round(float(champion.score), 6),
            "champion_delta": round(champ_o - base_o, 6),
            "champion_candidate": champion.candidate,
            "cost_spent": round(cost_spent, 6),
            "budget": float(budget),
            "l0_cost": l0_race.cost_spent,
            "l0_saved": l0_race.full_equiv_saved,
            "two_sigma_noise": round(two_sigma, 6),
            "bandit": bandit.summary(),
            "directions": directions_brief,
            "l2_audit": l2_audit,
        }

        # Optional persistence into pool_dir (tree + underscore-prefixed _arena_brief.json)
        if self.pool_dir is not None:
            tree = DiscoveryTree(
                task=self.spec.task_name,
                baseline_score=round(float(base_trace.score), 4),
                max_parallelism=max(1, int(batch_size)),
            )
            tree.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=round(float(base_trace.score), 4)))
            for b_idx, d_item in enumerate(directions_brief):
                tree.add(
                    Node(
                        id=d_item["direction_id"],
                        parent_id="root",
                        branch=b_idx,
                        attempt=1,
                        score=round(float(d_item["proven_quality"]["score"]), 4),
                        fail_class="ok" if d_item["pruned_reason"] != "nonfinite_blowup" else "algorithmic_failure",
                        meta={"tag": d_item["tag"], "is_full": d_item["is_full"]},
                    )
                )
            save_tree(tree, pool_dir=self.pool_dir)
            t_dir = os.path.join(self.pool_dir, _safe(self.spec.task_name))
            os.makedirs(t_dir, exist_ok=True)
            serializable = {k: v for k, v in report.items() if k != "champion_candidate"}
            with open(os.path.join(t_dir, "_arena_brief.json"), "w", encoding="utf-8", newline="\n") as fh:
                json.dump(serializable, fh, indent=2)

        return report


def format_brief(report: Dict[str, Any]) -> str:
    """Compact strictly-ASCII 3-Axis Decision Brief safe for Windows cp1251/cp1252 stdout."""
    lines = [
        f"=== ARENA v9 DECISION BRIEF: {report['task_name']} ===",
        f"Baseline: {report['baseline_score']:.4f} | Champion: {report['champion_id']} ({report['champion_score']:.4f}, delta={report['champion_delta']:+.4f})",
        f"Compute: {report['cost_spent']:.2f} / {report['budget']:.2f} evals (L0 cost={report['l0_cost']:.2f}, saved={report['l0_saved']:.2f}) | 2*sigma={report['two_sigma_noise']:.4f}",
        "",
        "Directions (3-Axis Verdict):",
    ]
    for d in report["directions"]:
        pq = d["proven_quality"]
        gv = d["growth_velocity"]
        cp = d["complementarity"]
        vel_s = "n/a" if gv["velocity"] is None else f"{gv['velocity']:+.4f}/eval"
        lines.append(
            f"  [{d['tag']:14s}] {d['direction_id']:18s} score={pq['score']:.4f} "
            f"(d={pq['delta_vs_baseline']:+.4f}, CI95=[{pq['ci95_lo']:+.4f},{pq['ci95_hi']:+.4f}]) "
            f"| vel={vel_s} ({gv['status']}) | union_gain={cp['oracle_union_gain']:+.4f} (n={cp['overlap_buckets']})"
        )
    if report.get("bandit"):
        lines.append("")
        lines.append("Operator Bandit Shares:")
        for arm, st in report["bandit"].items():
            lines.append(
                f"  {arm:10s}: pulls={int(st['pulls'])} cost={st['cost']:.2f} "
                f"share={100.0 * st['cost_share']:.1f}% hit_rate={st['post_hit_rate']:.2f}"
            )
    if report.get("l2_audit"):
        lines.append("")
        lines.append(f"L2 Audit: {json.dumps(report['l2_audit'], ensure_ascii=True)}")
    return "\n".join(lines)
