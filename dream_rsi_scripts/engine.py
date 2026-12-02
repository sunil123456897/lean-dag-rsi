"""
Dream-RSI universal engine.

The replay simulator is domain-agnostic: it needs a tree of scored attempts and
nothing else. All task-specific knowledge lives behind the Problem interface, so
the same engine drives algorithm tuning, prompt iteration, config search,
schedule optimisation, hypothesis elimination, or bug diagnosis.

Guarantees
----------
- Deterministic: replay never calls a model and never executes anything.
- Prefix-only: a policy sees only nodes it has already revealed.
- Append-only history: trees are never rewritten, so past experience stays valid.

Design constraints inherited from the paper (Zheng et al., 2026, §3 & Appendix B.2)
-----------------------------------------------------------------------------------
- Only the exploration-policy code is meant to change; the evaluator, the task,
  and the interfaces stay fixed. This module implements the replay half of that
  loop.
- beta is a scalar fixed for the duration of one replay episode and swept by the
  caller, never inferred from observations mid-episode.
- Every behavioral threshold in `OptimalPolicy` routes through `_schedule(beta)`
  so that low beta prunes/stops early (fewer probes N) and high beta explores
  wider/deeper, making the offline beta sweep non-degenerate.
- Opened branches are ranked via full ordered prefix trajectories
  (`successful_anchor`, parent->child gain, stagnation steps, failure/repair
  history), never solely by the last leaf.
- Every policy implements `plan_grid(context) -> GridPlan(branch_count, refine_count, reason)`
  for next-cycle width/depth allocation before a new live grid is created.
"""

from __future__ import annotations

import hashlib
import linecache
import math
import random
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

# Facade re-exports from modular subsystems
if __package__:
    from .tree import (
        Problem,  # noqa: F401
        Node,  # noqa: F401
        GridPlan,  # noqa: F401
        GridPlanningContext,  # noqa: F401
        BranchTrajectory,  # noqa: F401
        DiscoveryTree,  # noqa: F401
        default_pool_dir,  # noqa: F401
        save_tree,  # noqa: F401
        load_pool,  # noqa: F401
        _safe,  # noqa: F401
        _percentile_linear,  # noqa: F401
        _collect_positive_gains,  # noqa: F401
        compute_tukey_cap,  # noqa: F401
        compute_counterfactual_step,  # noqa: F401
        _get_pass_mask,  # noqa: F401
        compute_error_fingerprint,  # noqa: F401
    )
else:
    from tree import (
        Problem,  # noqa: F401
        Node,  # noqa: F401
        GridPlan,  # noqa: F401
        GridPlanningContext,  # noqa: F401
        BranchTrajectory,  # noqa: F401
        DiscoveryTree,  # noqa: F401
        default_pool_dir,  # noqa: F401
        save_tree,  # noqa: F401
        load_pool,  # noqa: F401
        _safe,  # noqa: F401
        _percentile_linear,  # noqa: F401
        _collect_positive_gains,  # noqa: F401
        compute_tukey_cap,  # noqa: F401
        compute_counterfactual_step,  # noqa: F401
        _get_pass_mask,  # noqa: F401
        compute_error_fingerprint,  # noqa: F401
    )
if __package__:
    from .skill_state import (
        BackwardSubGoalDecomposer,  # noqa: F401
        decompose_dead_buckets,  # noqa: F401
        MutableSkillState,  # noqa: F401
    )
else:
    from skill_state import (
        BackwardSubGoalDecomposer,  # noqa: F401
        decompose_dead_buckets,  # noqa: F401
        MutableSkillState,  # noqa: F401
    )
if __package__:
    from .sentinel import (
        SentinelSlice,  # noqa: F401
        WaldMicroSentinel,  # noqa: F401
    )
else:
    from sentinel import (
        SentinelSlice,  # noqa: F401
        WaldMicroSentinel,  # noqa: F401
    )
if __package__:
    from .spectral import (
        _jacobi_eigh_symmetric,  # noqa: F401
        prune_epistatic_gauss_newton,  # noqa: F401
        _dual_gram_eigh_from_jacobian,  # noqa: F401
        compute_spectral_diagnostics,  # noqa: F401
        FrameTransform,  # noqa: F401
        EigenRotationTransform,  # noqa: F401
        KktSlackTransform,  # noqa: F401
        DyadicHomotopyTransform,  # noqa: F401
        OrientationFlipTransform,  # noqa: F401
        SpectralMetaAtlas,  # noqa: F401
        SpectralFrameLifter,  # noqa: F401
    )
else:
    from spectral import (
        _jacobi_eigh_symmetric,  # noqa: F401
        prune_epistatic_gauss_newton,  # noqa: F401
        _dual_gram_eigh_from_jacobian,  # noqa: F401
        compute_spectral_diagnostics,  # noqa: F401
        FrameTransform,  # noqa: F401
        EigenRotationTransform,  # noqa: F401
        KktSlackTransform,  # noqa: F401
        DyadicHomotopyTransform,  # noqa: F401
        OrientationFlipTransform,  # noqa: F401
        SpectralMetaAtlas,  # noqa: F401
        SpectralFrameLifter,  # noqa: F401
    )
if __package__:
    from .splicer import (
        _ast_iou,  # noqa: F401
        _extract_node_margins,  # noqa: F401
        _extract_node_ast_symbols,  # noqa: F401
        compute_hyper_crossover,  # noqa: F401
        predict_bucket_jepa,  # noqa: F401
        AstCodeSplicer,  # noqa: F401
    )
else:
    from splicer import (
        _ast_iou,  # noqa: F401
        _extract_node_margins,  # noqa: F401
        _extract_node_ast_symbols,  # noqa: F401
        compute_hyper_crossover,  # noqa: F401
        predict_bucket_jepa,  # noqa: F401
        AstCodeSplicer,  # noqa: F401
    )
if __package__:
    from .boundary import (
        ActiveBoundarySynthesizer,  # noqa: F401
    )
else:
    from boundary import (
        ActiveBoundarySynthesizer,  # noqa: F401
    )

class World:
    """
    Frozen replay world over one recorded tree, enforcing prefix-only view.

    Supports Lean-DAG-RSI extensions when `allow_counterfactual=True` or
    `allow_crossover=True` (enabled by default in `LeanDAGPolicy` and `LeanDAGWorld`):
    - Right-censored leaf continuation (`s_cf(v)`) bounded by the Tukey fence `U(T)`
      with geometric decay `gamma^h`.
    - Directed Acyclic Graph hybrid synthesis `CROSSOVER(u,v)` between distinct
      above-baseline branches, ranked by Error Fingerprint complementarity (`pass_u | pass_v`).
    """

    def __init__(
        self,
        tree: DiscoveryTree,
        problem: Optional[Problem] = None,
        allow_counterfactual: bool = False,
        allow_crossover: bool = False,
        gamma: float = 0.65,
        tau_cap: float = 1.5,
        crossover_synergy: float = 0.35,
        strict_real_only: bool = False,
        crossover_resolver: Optional[Callable[[Node, Node], Optional[Node]]] = None,
    ):
        self.tree = tree
        self.problem = problem or Problem()
        self.strict_real_only = bool(strict_real_only)
        self.crossover_resolver = crossover_resolver
        self.allow_counterfactual = False if self.strict_real_only else bool(allow_counterfactual)
        self.allow_crossover = bool(allow_crossover)
        self.gamma = gamma
        self.tau_cap = tau_cap
        self.crossover_synergy = crossover_synergy
        self._pos_gains = _collect_positive_gains(tree, self.problem)
        self.tukey_cap = compute_tukey_cap(tree, self.problem, tau_cap)
        self.max_depth = max((n.attempt for n in tree.nodes.values()), default=1)
        self._recorded_crossovers: Dict[Tuple[str, str], str] = {}
        self._crossover_node_ids: Set[str] = set()
        for n in tree.nodes.values():
            sec_pid = n.meta.get("secondary_parent_id") if isinstance(n.meta, dict) else None
            if (
                n.parent_id is not None
                and isinstance(sec_pid, str)
                and sec_pid
                and not n.meta.get("counterfactual")
            ):
                pair = (min(n.parent_id, sec_pid), max(n.parent_id, sec_pid))
                self._recorded_crossovers[pair] = n.id
                self._crossover_node_ids.add(n.id)
        self.reset()

    def reset(self) -> None:
        self.revealed: Dict[str, Node] = {
            self.tree.root_id: self.tree.nodes[self.tree.root_id]
        }
        self.rounds = 0
        self.probes = 0
        self._cf_counter = 0
        self._used_crossovers: Set[tuple] = set()

    # -- observable state ---------------------------------------------------

    def observed(self) -> Dict[str, Node]:
        return dict(self.revealed)

    def best_so_far(self) -> float:
        valid_scores = [self.tree.baseline_score] + [
            self.problem.score(n)
            for nid, n in self.revealed.items()
            if nid != self.tree.root_id and self.problem.is_success(n)
        ]
        return max(valid_scores)

    def opened_branches(self) -> Set[int]:
        return {n.branch for n in self.revealed.values() if n.branch >= 0}

    def legal_roots(self) -> List[str]:
        """Unopened root continuations remaining in the recorded tree (Appendix B.2)."""
        root_kids = [
            c
            for c in self.tree.children_map.get(self.tree.root_id, [])
            if c not in self.revealed
        ]
        return [self.tree.root_id] if root_kids else []

    def unopened_root_count(self) -> int:
        """Number of unopened branches hanging off the root."""
        return len(
            [
                c
                for c in self.tree.children_map.get(self.tree.root_id, [])
                if c not in self.revealed
            ]
        )

    def _all_parents_revealed(self, cid: str) -> bool:
        """
        Enforce strict DAG causality for recorded merge nodes: a recorded child `cid`
        with `secondary_parent_id` or `parent_ids` in `meta` can only be revealed
        once ALL of its recorded parents are in `self.revealed`.
        """
        node = self.tree.nodes.get(cid)
        if node is None:
            return False
        if node.parent_id is not None and node.parent_id not in self.revealed:
            return False
        sec_pid = node.meta.get("secondary_parent_id")
        if isinstance(sec_pid, str) and sec_pid and sec_pid not in self.revealed:
            return False
        extra_pids = node.meta.get("parent_ids")
        if isinstance(extra_pids, (list, tuple)):
            for pid in extra_pids:
                if isinstance(pid, str) and pid and pid not in self.revealed:
                    return False
        return True

    def _last_positive_gain(self, nid: str) -> float:
        node = self.revealed.get(nid)
        if node is None or not self.problem.is_success(node) or node.parent_id is None:
            return 0.0
        parent = self.revealed.get(node.parent_id) or self.tree.nodes.get(
            node.parent_id
        )
        if parent is None:
            return 0.0
        return max(0.0, self.problem.score(node) - self.problem.score(parent))

    def legal_actions(
        self,
        allow_counterfactual: Optional[bool] = None,
        allow_crossover: Optional[bool] = None,
    ) -> List[str]:
        """
        Admissible continuation points:
        - `root_id` when an unopened recorded branch exists,
        - any revealed leaf that still has an unrevealed recorded child,
        - (when `allow_counterfactual=True`) right-censored leaves at `attempt < max_depth`
          with positive last gain,
        - (when `allow_crossover=True`) `CROSSOVER(u,v)` for the most complementary pair
          of distinct above-baseline frontier leaves (using `pass_mask` Error Fingerprints
          when present).
        """
        use_cf = (
            False
            if self.strict_real_only
            else (
                self.allow_counterfactual
                if allow_counterfactual is None
                else allow_counterfactual
            )
        )
        use_xo = self.allow_crossover if allow_crossover is None else allow_crossover

        actions: List[str] = []
        root_kids = [
            c
            for c in self.tree.children_map.get(self.tree.root_id, [])
            if c not in self.revealed
            and (not self.strict_real_only or c not in self._crossover_node_ids)
        ]
        if root_kids:
            actions.append(self.tree.root_id)

        branch_frontiers: Dict[int, str] = {}
        for nid, node in self.revealed.items():
            if nid == self.tree.root_id:
                continue
            if self.strict_real_only and (
                nid in self._crossover_node_ids
                or (isinstance(node.meta, dict) and node.meta.get("is_crossover_child"))
            ):
                continue
            kids = [
                c
                for c in self.tree.children_map.get(nid, [])
                if not self.strict_real_only or c not in self._crossover_node_ids
            ]
            has_revealed_child = any(c in self.revealed for c in kids) or any(
                other.parent_id == nid
                and (
                    not self.strict_real_only
                    or (
                        other.id not in self._crossover_node_ids
                        and not (
                            isinstance(other.meta, dict)
                            and other.meta.get("is_crossover_child")
                        )
                    )
                )
                for other in self.revealed.values()
            )
            if has_revealed_child:
                continue
            branch_frontiers[node.branch] = nid
            if any(
                c not in self.revealed and self._all_parents_revealed(c) for c in kids
            ):
                actions.append(nid)
            elif use_cf:
                if (
                    self.problem.is_success(node)
                    and node.attempt < self.max_depth
                    and self._last_positive_gain(nid) > 0.0
                ):
                    actions.append(nid)

        if use_xo and len(branch_frontiers) >= 2:
            base = self.tree.baseline_score
            promising = [
                nid
                for nid in branch_frontiers.values()
                if self.problem.is_success(self.revealed[nid])
                and self.problem.score(self.revealed[nid]) > base
            ]
            promising.sort(
                key=lambda x: self.problem.score(self.revealed[x]), reverse=True
            )
            if len(promising) >= 2:
                candidate_pairs: List[Tuple[Tuple[float, float, float], str, str]] = []
                for i in range(len(promising)):
                    for j in range(i + 1, len(promising)):
                        u_id, v_id = promising[i], promising[j]
                        pair = (min(u_id, v_id), max(u_id, v_id))
                        if pair in self._used_crossovers:
                            continue
                        if self.strict_real_only:
                            has_recorded = (
                                pair in self._recorded_crossovers
                                and self._recorded_crossovers[pair] not in self.revealed
                            )
                            if not has_recorded and self.crossover_resolver is None:
                                continue
                        nu, nv = self.revealed[u_id], self.revealed[v_id]
                        su, sv = self.problem.score(nu), self.problem.score(nv)
                        fp = compute_error_fingerprint(
                            nu,
                            nv,
                            base,
                            su,
                            sv,
                            tukey_cap=self.tukey_cap,
                            crossover_synergy=self.crossover_synergy,
                            gamma=self.gamma,
                        )
                        if fp["has_fingerprint"] and fp["oracle_union_gain"] <= 0.0:
                            if self.strict_real_only:
                                continue
                            prio = (-1.0, fp["projected_score"], su + sv)
                        else:
                            prio = (
                                fp["oracle_union_gain"],
                                fp["projected_score"],
                                su + sv,
                            )
                        candidate_pairs.append((prio, u_id, v_id))
                if candidate_pairs:
                    candidate_pairs.sort(key=lambda item: item[0], reverse=True)
                    _, best_u, best_v = candidate_pairs[0]
                    actions.append(f"CROSSOVER({best_u},{best_v})")

        return actions

    # -- transitions --------------------------------------------------------

    def probe(self, parent_ids: Sequence[str]) -> List[Node]:
        """
        CONTINUE(v) or CROSSOVER(u,v) for each selected action.
        Deterministic: reveals the next recorded child (or counterfactual/crossover
        node when enabled). No model, no execution.
        """
        if len(parent_ids) > self.tree.max_parallelism:
            raise ValueError(
                f"batch of {len(parent_ids)} exceeds max_parallelism {self.tree.max_parallelism}"
            )
        out: List[Node] = []
        for pid in parent_ids:
            if pid.startswith("CROSSOVER(") and pid.endswith(")"):
                inner = pid[len("CROSSOVER(") : -1]
                u, v = [x.strip() for x in inner.split(",", 1)]
                if u not in self.revealed or v not in self.revealed:
                    raise ValueError(
                        f"crossover parents {pid!r} outside revealed prefix"
                    )
                node_u, node_v = self.revealed[u], self.revealed[v]
                pair = (min(u, v), max(u, v))
                self._used_crossovers.add(pair)
                self._cf_counter += 1

                # 1. Pre-recorded real crossover node in the frozen tree
                if (
                    pair in self._recorded_crossovers
                    and self._recorded_crossovers[pair] not in self.revealed
                ):
                    rec_child = self.tree.nodes[self._recorded_crossovers[pair]]
                    self.revealed[rec_child.id] = rec_child
                    self.probes += 1
                    out.append(rec_child)
                    continue

                # 2. Live real crossover evaluator callback (zero synthetic projection)
                if self.crossover_resolver is not None:
                    real_child = self.crossover_resolver(node_u, node_v)
                    if real_child is not None:
                        if real_child.id in self.revealed:
                            real_child = Node(
                                id=f"{real_child.id}_{self._cf_counter}",
                                parent_id=real_child.parent_id,
                                branch=real_child.branch,
                                attempt=real_child.attempt,
                                score=real_child.score,
                                fail_class=real_child.fail_class,
                                error=real_child.error,
                                artifact=real_child.artifact,
                                pass_mask=real_child.pass_mask,
                                bucket_scores=real_child.bucket_scores,
                                meta=dict(real_child.meta),
                            )
                        real_child.meta.setdefault("secondary_parent_id", v)
                        real_child.meta["is_crossover_child"] = True
                        self.revealed[real_child.id] = real_child
                        self.probes += 1
                        out.append(real_child)
                    continue

                # 3. Strict real-only mode hard-blocks synthetic score fabrication
                if self.strict_real_only:
                    raise ValueError(
                        f"strict_real_only=True forbids synthetic crossover score fabrication for {pid!r}"
                    )

                # 4. Legacy toy-simulator heuristic projection (strict_real_only=False only)
                if len(u) <= 24 and len(v) <= 24:
                    cid = f"xover_{self._cf_counter}_{u}_{v}"
                else:
                    pair_hash = hashlib.sha1(f"{u}|{v}".encode("utf-8")).hexdigest()[:12]
                    cid = f"xover_{self._cf_counter}_{pair_hash}"
                su = self.problem.score(node_u)
                sv = self.problem.score(node_v)
                fp = compute_error_fingerprint(
                    node_u,
                    node_v,
                    self.tree.baseline_score,
                    su,
                    sv,
                    tukey_cap=self.tukey_cap,
                    crossover_synergy=self.crossover_synergy,
                    gamma=self.gamma,
                )
                new_score = fp["projected_score"]
                child = Node(
                    id=cid,
                    parent_id=u,
                    branch=node_u.branch,
                    attempt=max(node_u.attempt, node_v.attempt) + 1,
                    score=new_score,
                    fail_class="ok",
                    pass_mask=fp["union_mask"],
                    meta={
                        "secondary_parent_id": v,
                        "counterfactual": "crossover",
                        "synthetic_toy_score": True,
                        "oracle_union_gain": fp["oracle_union_gain"],
                        "union_rate": fp["union_rate"],
                    },
                )
                self.revealed[cid] = child
                self.probes += 1
                out.append(child)
                continue

            if pid not in self.revealed:
                raise ValueError(f"action {pid!r} is outside the revealed prefix")
            pending = [
                c
                for c in self.tree.children_map.get(pid, [])
                if c not in self.revealed
                and (not self.strict_real_only or c not in self._crossover_node_ids)
                and self._all_parents_revealed(c)
            ]
            if pending:
                node = self.tree.nodes[pending[0]]
                self.revealed[node.id] = node
                self.probes += 1
                out.append(node)
            elif self.allow_counterfactual and not self.strict_real_only:
                parent_node = self.revealed[pid]
                ds = self._last_positive_gain(pid)
                if ds > 0.0 and parent_node.attempt < self.max_depth:
                    capped_step = compute_counterfactual_step(
                        ds=ds,
                        node_score=self.problem.score(parent_node),
                        root_score=self.tree.baseline_score,
                        pos_gains=self._pos_gains,
                        tukey_cap=self.tukey_cap,
                        tau_cap=self.tau_cap,
                    )
                    cf_step_num = int(parent_node.meta.get("cf_step", 0)) + 1
                    gain = (self.gamma**cf_step_num) * capped_step
                    self._cf_counter += 1
                    cid = f"cf_{self._cf_counter}_{pid}"
                    child = Node(
                        id=cid,
                        parent_id=pid,
                        branch=parent_node.branch,
                        attempt=parent_node.attempt + 1,
                        score=round(self.problem.score(parent_node) + gain, 4),
                        fail_class="ok",
                        meta={
                            "cf_step": cf_step_num,
                            "counterfactual": "extrapolated",
                            "synthetic_toy_score": True,
                        },
                    )
                    self.revealed[cid] = child
                    self.probes += 1
                    out.append(child)
        if out:
            self.rounds += 1
        return out

    # -- scoring ------------------------------------------------------------

    def reward(self, beta1: float = 0.01, beta2: float = 0.05) -> Dict[str, float]:
        """
        Monotone Work- and Latency-Penalized Replay Objective (Lean-DAG-RSI Fix):
            quality = max({baseline_score} U {score(n) : n in revealed, is_success(n)})
            V = quality - beta1 * N_probes - beta2 * (rounds / max(1, N_probes))
        Wait: to guarantee dV/dN <= -beta1 < 0 strictly for ALL k >= 1 (so adding
        wasted probes in the same round NEVER increases V), we penalize both total
        probes `N_probes` and sequential decision rounds `rounds`:
            V = quality - beta1 * N_probes - beta2 * rounds
        Properties:
        - At fixed rounds `k`, adding a wasted probe changes V by `-beta1 < 0`.
        - At fixed total probes `N`, batching them into fewer rounds `k` increases V
          by `+beta2` per saved round (rewarding true parallelism without reward hacking).
        - Failed attempts (`is_success(n) == False`) never corrupt `quality`, and
          `quality` never drops below `baseline_score`.
        """
        attempts = [n for nid, n in self.revealed.items() if nid != self.tree.root_id]
        valid_scores = [self.tree.baseline_score] + [
            self.problem.score(n) for n in attempts if self.problem.is_success(n)
        ]
        quality = max(valid_scores)
        n_probes = len(attempts)
        k = max(1, self.rounds)
        efficiency = n_probes / k
        return {
            "v": quality - beta1 * n_probes - beta2 * self.rounds,
            "quality": quality,
            "probes": float(n_probes),
            "rounds": float(k),
            "parallelism_efficiency": efficiency,
            "synthetic_nodes": float(
                sum(
                    1
                    for n in attempts
                    if isinstance(n.meta, dict) and n.meta.get("counterfactual")
                )
            ),
        }


class LeanDAGWorld(World):
    """
    Replay world with counterfactual right-censored leaf estimation and DAG crossover enabled.

    WARNING: When `strict_real_only=False` (legacy toy-simulator default), right-censored
    continuations (`cf_`) and unresolved crossovers (`projected_score`) are heuristic
    extrapolations and MUST NOT be used for comparative policy benchmarking. Pass
    `strict_real_only=True` (with pre-recorded crossover nodes or a real `crossover_resolver`)
    for zero-gaming empirical comparisons.
    """

    def __init__(
        self,
        tree: DiscoveryTree,
        problem: Optional[Problem] = None,
        gamma: float = 0.65,
        tau_cap: float = 1.5,
        crossover_synergy: float = 0.35,
        strict_real_only: bool = False,
        crossover_resolver: Optional[Callable[[Node, Node], Optional[Node]]] = None,
    ):
        super().__init__(
            tree,
            problem,
            allow_counterfactual=not strict_real_only,
            allow_crossover=True,
            gamma=gamma,
            tau_cap=tau_cap,
            crossover_synergy=crossover_synergy,
            strict_real_only=strict_real_only,
            crossover_resolver=crossover_resolver,
        )


def reconstruct_trajectories(world: World) -> Dict[int, BranchTrajectory]:
    """
    Appendix B.2 (lines 1051-1067):
    Reconstruct each opened branch's ordered prefix trajectory from `world.observed()`:
    - `successful_anchor`: best score among successful (`error is None` and `class == 'ok'`)
      evaluations in the branch. A later repairable failure NEVER erases this anchor!
    - `last_gain` and `mean_gain` across valid refinements.
    - `stagnation_steps`: consecutive valid steps where marginal gain was negligible.
    - `hard_failed` and `repairable_failed` status of the current branch frontier.
    """
    problem = world.problem
    observed = world.observed()
    by_branch: Dict[int, List[Node]] = {}
    for nid, node in observed.items():
        if nid == world.tree.root_id or node.branch < 0:
            continue
        if world.strict_real_only and (
            nid in world._crossover_node_ids
            or (isinstance(node.meta, dict) and node.meta.get("is_crossover_child"))
        ):
            continue
        by_branch.setdefault(node.branch, []).append(node)

    # Estimate scale from revealed prefix + baseline (strictly prefix-safe)
    revealed_scores = [
        problem.score(n) for n in observed.values() if problem.is_success(n)
    ]
    max_obs = max(revealed_scores, default=world.tree.baseline_score)
    span = max(
        abs(max_obs - world.tree.baseline_score),
        abs(world.tree.baseline_score) * 0.1,
        1e-6,
    )
    small_gain_thresh = 0.03 * span

    trajectories: Dict[int, BranchTrajectory] = {}
    for bid, b_nodes in by_branch.items():
        b_nodes.sort(key=lambda n: n.attempt)
        frontier = b_nodes[-1]
        anchor = world.tree.baseline_score
        prev_valid_score = world.tree.baseline_score
        gains: List[float] = []
        stagnation = 0
        consec_fail = 0

        for n in b_nodes:
            if problem.is_success(n):
                s = problem.score(n)
                gain = s - prev_valid_score
                gains.append(gain)
                if s > anchor:
                    anchor = s
                if gain <= small_gain_thresh:
                    stagnation += 1
                else:
                    stagnation = 0
                prev_valid_score = s
                consec_fail = 0
            else:
                consec_fail += 1

        last_gain = gains[-1] if gains else 0.0
        mean_gain = sum(gains) / len(gains) if gains else 0.0
        hard_failed = problem.hard_failure(frontier) or (
            consec_fail >= 2 and not problem.repairable(frontier)
        )
        repairable_failed = (
            not problem.is_success(frontier)
            and problem.repairable(frontier)
            and not hard_failed
        )

        trajectories[bid] = BranchTrajectory(
            branch_id=bid,
            nodes=b_nodes,
            frontier_id=frontier.id,
            depth=len(b_nodes),
            successful_anchor=anchor,
            latest_score=problem.score(frontier),
            last_gain=last_gain,
            mean_gain=mean_gain,
            stagnation_steps=stagnation,
            hard_failed=hard_failed,
            repairable_failed=repairable_failed,
            consecutive_failures=consec_fail,
        )
    return trajectories


class Policy:
    """Base exploration policy. Subclass and implement batch() and optionally plan_grid()."""

    #: Fixed for one episode; swept by the caller, never inferred mid-episode.
    beta: float = 0.6

    def __init__(self, beta: float = 0.6):
        self.beta = beta

    def batch(self, world: World) -> List[str]:
        raise NotImplementedError

    def plan_grid(self, context: GridPlanningContext) -> GridPlan:
        """
        Appendix B.2 (lines 1192-1248):
        Deterministic next-cycle grid planner. Runs BEFORE a new live grid is created
        and uses only prefix-safe completed cycle history.
        """
        if not context.history:
            w = max(1, min(context.default_branch_count, context.hard_max_branch_count))
            r = max(0, min(context.default_refine_count, context.hard_max_refine_count))
            return GridPlan(
                branch_count=w,
                refine_count=r,
                reason="Conservative bootstrap grid: insufficient prior live cycle history.",
            )

        last = context.history[-1]
        w = int(last.get("branch_count", context.default_branch_count))
        r = int(last.get("refine_count", context.default_refine_count))
        late_depth_gains = bool(last.get("late_depth_gains", False))
        early_roots_improved = bool(last.get("early_roots_improved", False))
        hard_failure_rate = float(last.get("hard_failure_rate", 0.0))

        if hard_failure_rate > 0.4:
            w = max(1, w - 1)
            r = max(1, r - 1)
            reason = (
                "Reduced width and depth conservatively due to high hard-failure rate."
            )
        elif late_depth_gains and not early_roots_improved:
            r = min(context.hard_max_refine_count, r + 1)
            reason = "High gains arrived late on deep branches; holding width and increasing refine depth."
        elif early_roots_improved and not late_depth_gains:
            w = min(context.hard_max_branch_count, w + 1)
            r = max(1, r - 1)
            reason = "Many distinct roots improved early while deep refinements stalled; increasing width."
        else:
            reason = "Maintaining balanced width/depth grid from prior live cycle."

        return GridPlan(
            branch_count=max(1, min(w, context.hard_max_branch_count)),
            refine_count=max(0, min(r, context.hard_max_refine_count)),
            reason=reason,
        )


class DynamicPortfolio(Policy):
    """
    Exploitation + exploration + at most one recovery slot.

    Parameterised rather than hardcoded, so a candidate policy is just a name
    plus a small dict of numbers. That keeps policy proposals serialisable (no
    arbitrary code persisted in the pool) while still allowing real variation.
    """

    kind = "dynamic_portfolio"

    def __init__(
        self,
        beta: float = 0.6,
        explore_threshold: float = 0.4,
        recovery_threshold: float = 0.3,
        max_recovery: int = 1,
    ):
        super().__init__(beta)
        self.explore_threshold = explore_threshold
        self.recovery_threshold = recovery_threshold
        self.max_recovery = max_recovery

    def params(self) -> Dict[str, Any]:
        return {
            "beta": self.beta,
            "explore_threshold": self.explore_threshold,
            "recovery_threshold": self.recovery_threshold,
            "max_recovery": self.max_recovery,
        }

    def batch(self, world: World) -> List[str]:
        legal = world.legal_actions()
        if not legal:
            return []

        slots = world.tree.max_parallelism
        problem = world.problem
        observed = world.observed()
        trajectories = reconstruct_trajectories(world)
        b = max(0.0, min(1.0, float(self.beta)))
        max_depth_for_beta = max(1, int(1 + round(6.0 * b)))

        root_actions = [a for a in legal if a == world.tree.root_id]
        leaf_actions = [a for a in legal if a != world.tree.root_id]

        exploit: List[tuple] = []
        recover: List[str] = []
        explore: List[str] = list(root_actions)

        for leaf in leaf_actions:
            if leaf.startswith("CROSSOVER("):
                if b >= self.explore_threshold:
                    explore.append(leaf)
                continue
            node = observed[leaf]
            traj = trajectories.get(node.branch)
            if problem.repairable(node) and not problem.is_success(node):
                recover.append(leaf)
            elif (
                problem.is_success(node)
                and problem.score(node) >= world.tree.baseline_score
            ):
                # Gate deep diminishing refinements by beta so beta_sweep is non-degenerate
                if traj is not None and traj.depth > max_depth_for_beta:
                    continue
                exploit.append((problem.score(node), leaf))
            elif self.beta > self.explore_threshold and not problem.hard_failure(node):
                explore.append(leaf)

        exploit.sort(reverse=True)
        chosen: List[str] = []
        reserve = (
            1
            if (
                recover
                and self.beta >= self.recovery_threshold
                and self.max_recovery > 0
            )
            else 0
        )
        for _, leaf in exploit:
            if len(chosen) < slots - reserve:
                chosen.append(leaf)
        for cand in recover[: self.max_recovery]:
            if len(chosen) < slots:
                chosen.append(cand)
        for cand in explore:
            if len(chosen) >= slots:
                break
            if cand not in chosen:
                chosen.append(cand)

        # Parallel root opening on Round 1 when slots and unopened roots remain
        if (
            world.tree.root_id in root_actions
            and not trajectories
            and len(chosen) < slots
        ):
            target_roots = min(
                slots,
                world.unopened_root_count(),
                max(1, int(1 + round((slots - 1) * max(0.3, b)))),
            )
            while len(chosen) < target_roots:
                chosen.append(world.tree.root_id)

        return chosen[:slots]


class OptimalPolicy(Policy):
    """
    Paper-faithful `OptimalPolicy` from Appendix B.2 of Dream-RSI (Zheng et al., 2026):
    1. Reconstructs full per-branch ordered prefix trajectories (`reconstruct_trajectories`)
       so a repairable failure never erases a branch's `successful_anchor`.
    2. Routes all behavioral thresholds through `_schedule(beta) -> dict`:
       - Low beta (0.0..0.3): fewer open branches, stricter marginal-gain & stagnation
         pruning, early portfolio stop (`batch = []`) -> fewer total probes N.
       - High beta (0.7..1.0): wider root opening, deeper patience through plateaus,
         active recovery slot -> higher peak attainment at higher probe cost N.
    3. Ensures the offline `beta_sweep` is non-degenerate whenever branches differ in
       slope or plateau depth.
    """

    kind = "optimal_policy"

    def __init__(
        self,
        beta: float = 0.6,
        slope_weight: float = 0.45,
        max_recovery: int = 1,
    ):
        super().__init__(float(beta))
        self.slope_weight = float(slope_weight)
        self.max_recovery = int(max_recovery)

    def params(self) -> Dict[str, Any]:
        return {
            "beta": self.beta,
            "slope_weight": self.slope_weight,
            "max_recovery": self.max_recovery,
        }

    @staticmethod
    def _schedule(beta: float, span: float = 1.0) -> Dict[str, float]:
        b = max(0.0, min(1.0, float(beta)))
        return {
            "max_open_branches": int(2 + round(4.0 * b)),
            "min_continue_gain": 0.08 * span * (1.0 - 0.85 * b),
            "max_stagnation": 0 if b < 0.25 else (1 if b < 0.65 else 3),
            "max_anchor_gap": (0.06 + 0.35 * b) * span,
            "allow_recovery": 1.0 if b >= 0.20 else 0.0,
            "reserve_root_slot": 1.0 if b >= 0.35 else 0.0,
        }

    def batch(self, world: World) -> List[str]:
        legal = world.legal_actions()
        if not legal:
            return []

        trajectories = reconstruct_trajectories(world)
        best_anchor = max(
            (t.successful_anchor for t in trajectories.values()),
            default=world.tree.baseline_score,
        )
        span = max(
            abs(best_anchor - world.tree.baseline_score),
            abs(world.tree.baseline_score) * 0.1,
            1.0,
        )
        sched = self._schedule(self.beta, span=span)
        slots = world.tree.max_parallelism
        legal_set = set(legal)

        can_open_root = (
            world.tree.root_id in legal_set
            and len(trajectories) < sched["max_open_branches"]
        )

        exploit_queue: List[tuple] = []
        recovery_queue: List[tuple] = []
        underexplored_queue: List[tuple] = []
        crossover_actions = [act for act in legal if act.startswith("CROSSOVER(")]

        for _, traj in trajectories.items():
            if traj.frontier_id not in legal_set or traj.hard_failed:
                continue
            if traj.repairable_failed:
                if sched["allow_recovery"] > 0.5 and self.max_recovery > 0:
                    rec_prio = traj.successful_anchor + (0.05 * span) / max(
                        1, traj.depth
                    )
                    recovery_queue.append((rec_prio, traj.frontier_id))
                continue

            anchor_gap = best_anchor - traj.successful_anchor
            if traj.depth >= 2 and traj.stagnation_steps > sched["max_stagnation"]:
                if traj.last_gain < sched["min_continue_gain"]:
                    continue
            if traj.depth >= 2 and anchor_gap > sched["max_anchor_gap"]:
                continue

            prio = (
                traj.successful_anchor
                + self.slope_weight * max(0.0, traj.last_gain)
                - 0.5 * anchor_gap
            )
            if traj.depth <= 1:
                underexplored_queue.append((prio, traj.frontier_id))
            else:
                exploit_queue.append((prio, traj.frontier_id))

        # Under strict_real_only, never let CROSSOVER override OptimalPolicy's early-stop
        # once all active branches have stagnated / been pruned.
        if crossover_actions and (
            not world.strict_real_only
            or bool(exploit_queue or underexplored_queue or can_open_root)
        ):
            xo_prio = (
                best_anchor + 0.05 * span
                if world.strict_real_only
                else best_anchor + 0.25 * span
            )
            for act in crossover_actions:
                exploit_queue.append((xo_prio, act))

        exploit_queue.sort(reverse=True)
        recovery_queue.sort(reverse=True)
        underexplored_queue.sort(reverse=True)

        chosen: List[str] = []
        reserve_rec = 1 if (recovery_queue and slots >= 2) else 0
        reserve_exp = (
            1
            if (
                (can_open_root or underexplored_queue)
                and sched["reserve_root_slot"] > 0.5
                and slots >= 2
            )
            else 0
        )
        max_exploit = max(0, slots - reserve_rec - reserve_exp)

        for _, fid in exploit_queue:
            if len(chosen) < max_exploit and fid not in chosen:
                chosen.append(fid)
        for _, fid in recovery_queue[: self.max_recovery]:
            if len(chosen) < slots - reserve_exp and fid not in chosen:
                chosen.append(fid)
        if can_open_root and len(chosen) < slots:
            if not trajectories:
                # Parallel root opening on Round 1 up to max_open_branches and unopened roots
                n_init = min(
                    slots - len(chosen),
                    world.unopened_root_count(),
                    int(sched["max_open_branches"]),
                )
                chosen.extend([world.tree.root_id] * max(1, n_init))
            else:
                chosen.append(world.tree.root_id)
        for _, fid in underexplored_queue:
            if len(chosen) < slots and fid not in chosen:
                chosen.append(fid)
        for _, fid in exploit_queue + recovery_queue[: self.max_recovery]:
            if len(chosen) >= slots:
                break
            if fid not in chosen:
                chosen.append(fid)

        return chosen[:slots]


def compute_max_tilted_objective(
    scores: Sequence[float],
    tau: float = 4.0,
    baseline: Optional[float] = None,
    prior_weights: Optional[Sequence[float]] = None,
    normalize_by_scale: bool = False,
) -> Dict[str, Any]:
    """
    TTT-Discover Extremal Max-Tilted / Entropic Objective (Tier S #7, Eqs. 11–13):
      - Unweighted log-sum-exp objective:
          J_tau(theta) = (1 / tau) * log( sum_v exp(tau * s_v) )
      - Prior-weighted entropic expectation (variational dual over Delta^{|V|-1}):
          J_{tau,norm}(theta) = (1 / tau) * log( sum_v q_tilde_v * exp(tau * s_v) )
                              = max_{w in Delta} { sum_v w_v * s_v - (1 / tau) * D_KL(w || q_tilde) }
      - Upper-tail robust scale `s_R` (detached via `stop_grad(s_R)`):
          Computed strictly on the upper half of finite rewards `{R(v) >= median(R)}`
          via `max(1.4826 * MAD_upper, std_upper, 1e-6 * max(1.0, |R_max|))` so a single
          catastrophic lower-tail crash (e.g., R = -10^6) cannot inflate `s_R` and
          collapse `tau / s_R -> 0`. Treated as `stop_grad(s_R)` so policy-gradient
          differentiation never incentivizes reward-variance inflation.
    """
    raw_vals = [float(s) for s in scores]
    n = len(raw_vals)
    b_val = (
        float(baseline)
        if (baseline is not None and math.isfinite(float(baseline)))
        else 0.0
    )
    if n == 0:
        return {
            "j_tau": b_val,
            "j_tau_expectation": b_val,
            "mean_score": b_val,
            "max_score": b_val,
            "tilted_weights": [],
            "tilted_weights_normalized": [],
            "champion_index": -1,
            "champion_weight": 0.0,
            "champion_weight_normalized": 0.0,
            "effective_sample_size": 0.0,
            "s_R": 1.0,
            "stop_grad_s_R": True,
            "kl_divergence": 0.0,
            "tau": float(tau) if math.isfinite(float(tau)) else 0.0,
        }

    finite_indices = [i for i, v in enumerate(raw_vals) if math.isfinite(v)]
    if not finite_indices:
        unif_w = [1.0 / float(n)] * n
        return {
            "j_tau": b_val,
            "j_tau_expectation": b_val,
            "mean_score": b_val,
            "max_score": b_val,
            "tilted_weights": unif_w,
            "tilted_weights_normalized": unif_w,
            "champion_index": 0,
            "champion_weight": unif_w[0],
            "champion_weight_normalized": unif_w[0],
            "effective_sample_size": float(n),
            "s_R": 1.0,
            "stop_grad_s_R": True,
            "kl_divergence": 0.0,
            "tau": float(tau) if math.isfinite(float(tau)) else 0.0,
        }

    if prior_weights is not None and len(prior_weights) == n:
        raw_q = [
            max(0.0, float(prior_weights[i]))
            if (i in finite_indices and math.isfinite(float(prior_weights[i])))
            else 0.0
            for i in range(n)
        ]
        sum_q = sum(raw_q)
        if sum_q > 0.0:
            q_tilde = [q / sum_q for q in raw_q]
        else:
            q_tilde = [
                (1.0 / float(len(finite_indices))) if i in finite_indices else 0.0
                for i in range(n)
            ]
    else:
        q_tilde = [
            (1.0 / float(len(finite_indices))) if i in finite_indices else 0.0
            for i in range(n)
        ]

    finite_vals = sorted(raw_vals[i] for i in finite_indices)
    med_r = _percentile_linear(finite_vals, 0.50)
    upper_vals = [v for v in finite_vals if v >= med_r - 1e-12]
    if len(upper_vals) >= 2:
        med_up = _percentile_linear(upper_vals, 0.50)
        abs_dev_up = sorted(abs(v - med_up) for v in upper_vals)
        mad_up = 1.4826 * _percentile_linear(abs_dev_up, 0.50)
        mean_up = sum(upper_vals) / float(len(upper_vals))
        std_up = math.sqrt(
            sum((v - mean_up) ** 2 for v in upper_vals) / float(len(upper_vals))
        )
    else:
        mad_up = 0.0
        std_up = 0.0

    mean_score = sum(q_tilde[i] * raw_vals[i] for i in finite_indices)
    s_max = max(raw_vals[i] for i in finite_indices)
    s_R = max(mad_up, std_up, 1e-6 * max(1.0, abs(s_max)))
    champ_idx = max(finite_indices, key=lambda i: raw_vals[i])
    tied_champ_indices = [
        i for i in finite_indices if abs(raw_vals[i] - s_max) <= 1e-12
    ]
    tau_f = float(tau) if math.isfinite(float(tau)) else 0.0

    if tau_f <= 1e-12:
        w = list(q_tilde)
        ess = 1.0 / max(1e-12, sum(wi * wi for wi in w))
        champ_w = sum(w[i] for i in tied_champ_indices)
        return {
            "j_tau": mean_score,
            "j_tau_expectation": mean_score,
            "mean_score": mean_score,
            "max_score": s_max,
            "tilted_weights": w,
            "tilted_weights_normalized": w,
            "champion_index": champ_idx,
            "champion_weight": champ_w,
            "champion_weight_normalized": champ_w,
            "effective_sample_size": ess,
            "s_R": round(s_R, 6),
            "stop_grad_s_R": True,
            "kl_divergence": 0.0,
            "tau": tau_f,
        }

    eff_tau = (tau_f / s_R) if normalize_by_scale else tau_f
    tau_norm_scale = tau_f / s_R

    # Log-sum-exp stabilization via shift by s_max over finite indices
    unnorm_exp = [
        math.exp(max(-700.0, min(700.0, eff_tau * (raw_vals[i] - s_max))))
        if i in finite_indices
        else 0.0
        for i in range(n)
    ]
    weighted_exp = [q_tilde[i] * unnorm_exp[i] for i in range(n)]
    Z_raw = max(1e-300, sum(unnorm_exp[i] for i in finite_indices))
    Z_norm = max(1e-300, sum(weighted_exp[i] for i in finite_indices))

    j_tau = s_max + (1.0 / eff_tau) * math.log(Z_raw)
    j_tau_expectation = s_max + (1.0 / eff_tau) * math.log(Z_norm)
    w = [we / Z_norm for we in weighted_exp]
    ess = 1.0 / max(1e-12, sum(wi * wi for wi in w))
    champ_w = sum(w[i] for i in tied_champ_indices)

    # Also compute scale-normalized weights using detached stop_grad(s_R)
    unnorm_exp_sr = [
        math.exp(max(-700.0, min(700.0, tau_norm_scale * (raw_vals[i] - s_max))))
        if i in finite_indices
        else 0.0
        for i in range(n)
    ]
    weighted_exp_sr = [q_tilde[i] * unnorm_exp_sr[i] for i in range(n)]
    Z_norm_sr = max(1e-300, sum(weighted_exp_sr[i] for i in finite_indices))
    w_sr = [we / Z_norm_sr for we in weighted_exp_sr]
    champ_w_sr = sum(w_sr[i] for i in tied_champ_indices)

    kl_div = sum(
        w[i] * math.log(max(1e-300, w[i]) / max(1e-300, q_tilde[i]))
        for i in finite_indices
        if w[i] > 0.0 and q_tilde[i] > 0.0
    )

    return {
        "j_tau": j_tau,
        "j_tau_expectation": j_tau_expectation,
        "mean_score": mean_score,
        "max_score": s_max,
        "tilted_weights": w,
        "tilted_weights_normalized": w_sr,
        "champion_index": champ_idx,
        "champion_weight": champ_w,
        "champion_weight_normalized": champ_w_sr,
        "effective_sample_size": ess,
        "s_R": round(s_R, 6),
        "stop_grad_s_R": True,
        "kl_divergence": round(kl_div, 6),
        "tau": tau_f,
    }


class LeanDAGPolicy(OptimalPolicy):
    """
    Upgraded Lean-DAG-RSI v8 Exploration Policy (`LeanDAGPortfolio`):
    - Enables Tukey-capped counterfactual leaf continuation (`s_cf(v)`) on right-censored
      high-velocity branches so premature cutoffs in prior trees do not blind selection.
    - Enables Directed Acyclic Graph hybrid synthesis `CROSSOVER(u,v)` between the top
      independent above-baseline branches.
    - Supports TTT-Discover Extremal Max-Tilted (`entropic_tau > 0`) parent ranking:
          w_v = exp(tau * s_hat_v) / sum_u exp(tau * s_hat_u),
          J_tau = (1 / tau) * log sum_v exp(tau * s_v)
      so open-ended extremal search focuses probe budget on singular record-breaking
      spikes instead of flat mediocre branches.
    """

    kind = "lean_dag"
    use_counterfactual: bool = True
    use_crossover: bool = True

    def __init__(
        self,
        beta: float = 0.6,
        slope_weight: float = 0.55,
        max_recovery: int = 1,
        use_counterfactual: bool = True,
        use_crossover: bool = True,
        entropic_tau: float = 0.0,
    ):
        super().__init__(
            beta=beta, slope_weight=slope_weight, max_recovery=max_recovery
        )
        self.use_counterfactual = bool(use_counterfactual)
        self.use_crossover = bool(use_crossover)
        self.entropic_tau = float(entropic_tau)

    def params(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "beta": self.beta,
            "slope_weight": self.slope_weight,
            "max_recovery": self.max_recovery,
            "use_counterfactual": self.use_counterfactual,
            "use_crossover": self.use_crossover,
        }
        if self.entropic_tau != 0.0:
            out["entropic_tau"] = self.entropic_tau
        return out

    def rank_parents_max_tilted(
        self,
        world: World,
        tau: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Rank open candidate frontiers in `world` under the TTT-Discover max-tilted
        entropic objective w_v proportional to exp(tau * s_hat_v), where s_hat_v
        combines counterfactual continuation score and velocity bonus normalized
        by observed score span.
        """
        eff_tau = float(self.entropic_tau if tau is None else tau)
        legal_set = set(world.legal_actions())
        trajectories = reconstruct_trajectories(world)
        candidates: List[Tuple[str, float, float]] = []  # (frontier_id, raw_score, cf_prio)

        best_anchor = max(
            (t.successful_anchor for t in trajectories.values()),
            default=world.tree.baseline_score,
        )
        span = max(
            abs(best_anchor - world.tree.baseline_score),
            abs(world.tree.baseline_score) * 0.1,
            1e-6,
        )
        for _, traj in sorted(trajectories.items()):
            if traj.frontier_id not in legal_set or traj.hard_failed:
                continue
            raw_s = traj.successful_anchor
            cf_prio = raw_s + self.slope_weight * max(0.0, traj.last_gain)
            candidates.append((traj.frontier_id, raw_s, cf_prio))

        if not candidates:
            return {
                "ranked_frontiers": [],
                "tilted_weights": {},
                "j_tau": world.tree.baseline_score,
                "j_tau_expectation": world.tree.baseline_score,
                "champion_frontier": None,
                "champion_weight": 0.0,
                "tau": eff_tau,
            }

        norm_scores = [(c[2] - world.tree.baseline_score) / span for c in candidates]
        raw_scores = [c[1] for c in candidates]
        tilt_norm = compute_max_tilted_objective(norm_scores, tau=max(0.0, eff_tau))
        tilt_raw = compute_max_tilted_objective(raw_scores, tau=max(0.0, eff_tau))
        weights = tilt_norm["tilted_weights"]

        order = sorted(
            range(len(candidates)),
            key=lambda i: (weights[i], candidates[i][2], candidates[i][1]),
            reverse=True,
        )
        ranked_frontiers = [candidates[i][0] for i in order]
        weight_map = {candidates[i][0]: round(weights[i], 6) for i in order}
        champ_id = ranked_frontiers[0] if ranked_frontiers else None
        return {
            "ranked_frontiers": ranked_frontiers,
            "tilted_weights": weight_map,
            "j_tau": round(tilt_raw["j_tau"], 6),
            "j_tau_expectation": round(tilt_raw["j_tau_expectation"], 6),
            "mean_score": round(tilt_raw["mean_score"], 6),
            "max_score": round(tilt_raw["max_score"], 6),
            "champion_frontier": champ_id,
            "champion_weight": round(weight_map.get(champ_id, 0.0), 6) if champ_id else 0.0,
            "effective_sample_size": round(tilt_norm["effective_sample_size"], 6),
            "tau": eff_tau,
        }

    def batch(self, world: World) -> List[str]:
        base_batch = super().batch(world)
        if self.entropic_tau <= 0.0 or not base_batch:
            return base_batch
        rank_info = self.rank_parents_max_tilted(world, tau=self.entropic_tau)
        ranked = rank_info["ranked_frontiers"]
        if not ranked:
            return base_batch
        slots = world.tree.max_parallelism
        base_set = set(base_batch)
        # Never resurrect stagnant/pruned branches that OptimalPolicy already filtered out
        eligible_ranked = [fid for fid in ranked if fid in base_set]
        if not eligible_ranked:
            return base_batch

        tilted_weights = rank_info["tilted_weights"]
        elig_w_sum = sum(tilted_weights.get(fid, 0.0) for fid in eligible_ranked)
        if elig_w_sum > 1e-12:
            norm_w = {fid: tilted_weights.get(fid, 0.0) / elig_w_sum for fid in eligible_ranked}
        else:
            norm_w = {fid: 1.0 / float(len(eligible_ranked)) for fid in eligible_ranked}
        ess = 1.0 / max(1e-12, sum(w * w for w in norm_w.values()))
        champ_w = norm_w[eligible_ranked[0]]

        # Allocate exploitation slots proportionally to entropic effective sample size (ESS):
        # high tau + singular spike -> ESS collapses -> prune mediocre branches to save probes.
        k_focus = max(1, min(slots, int(math.ceil(ess - 1e-9))))
        min_w = 0.05 / float(max(1, len(eligible_ranked)))
        focused_frontiers: List[str] = [eligible_ranked[0]]
        for fid in eligible_ranked[1:]:
            if len(focused_frontiers) >= k_focus:
                break
            if norm_w.get(fid, 0.0) >= min_w:
                focused_frontiers.append(fid)
        focused_set = set(focused_frontiers)

        chosen: List[str] = []
        # 1. Preserve crossovers anchored on focused frontiers
        for act in base_batch:
            if len(chosen) >= slots:
                break
            if act.startswith("CROSSOVER(") and act.endswith(")"):
                inner = act[len("CROSSOVER(") : -1]
                parts = [x.strip() for x in inner.split(",", 1)]
                if len(parts) == 2 and (parts[0] in focused_set or parts[1] in focused_set):
                    if act not in chosen:
                        chosen.append(act)

        # 2. Focused max-tilted frontiers (strict subset of base_batch)
        for fid in focused_frontiers:
            if len(chosen) < slots and fid not in chosen:
                chosen.append(fid)

        # 3. Preserve root-opening & repairable recovery only before a single spike dominates
        if champ_w < 0.85:
            root_id = world.tree.root_id
            for act in base_batch:
                if len(chosen) >= slots:
                    break
                if act == root_id:
                    chosen.append(act)
                elif (
                    act in world.revealed
                    and not world.problem.is_success(world.revealed[act])
                    and world.problem.repairable(world.revealed[act])
                    and act not in chosen
                ):
                    chosen.append(act)

        return chosen[:slots]


LeanDAGPortfolio = LeanDAGPolicy


class DeepestFirst(Policy):
    """Always push the deepest reachable frontier (up to a beta-controlled horizon)."""

    kind = "deepest_first"

    def params(self) -> Dict[str, Any]:
        return {"beta": self.beta}

    def batch(self, world: World) -> List[str]:
        legal = world.legal_actions()
        if not legal:
            return []
        b = max(0.0, min(1.0, float(self.beta)))
        max_depth = max(2, int(2 + round(6.0 * b)))
        depth = _depths(world.tree, world.revealed)
        filtered = [
            n
            for n in legal
            if n == world.tree.root_id
            or n.startswith("CROSSOVER(")
            or (
                not world.problem.hard_failure(world.revealed[n])
                and depth.get(n, 0) <= max_depth
            )
        ]
        if not filtered:
            return []
        ranked = sorted(
            filtered,
            key=lambda n: (
                depth.get(n, 0),
                world.problem.score(world.revealed[n]) if n in world.revealed else 0.0,
            ),
            reverse=True,
        )
        if ranked == [world.tree.root_id] and not world.opened_branches():
            n_init = min(world.tree.max_parallelism, world.unopened_root_count())
            return [world.tree.root_id] * max(1, n_init)
        return ranked[: world.tree.max_parallelism]


class WidestFirst(Policy):
    """Open every root branch in parallel before deepening any of them (up to beta horizon)."""

    kind = "widest_first"

    def params(self) -> Dict[str, Any]:
        return {"beta": self.beta}

    def batch(self, world: World) -> List[str]:
        legal = world.legal_actions()
        if not legal:
            return []
        b = max(0.0, min(1.0, float(self.beta)))
        max_depth = max(1, int(1 + round(6.0 * b)))
        depth = _depths(world.tree, world.revealed)
        slots = world.tree.max_parallelism
        root = world.tree.root_id
        batch: List[str] = []
        if root in legal:
            n_roots = min(slots, max(1, world.unopened_root_count()))
            batch.extend([root] * n_roots)
        for nid in legal:
            if len(batch) >= slots:
                break
            if nid != root and depth.get(nid, 0) <= max_depth:
                if nid in world.revealed and world.problem.hard_failure(
                    world.revealed[nid]
                ):
                    continue
                batch.append(nid)
        return batch


def _depths(tree: DiscoveryTree, revealed: Dict[str, Node]) -> Dict[str, int]:
    depth: Dict[str, int] = {tree.root_id: 0}
    for nid in revealed:
        chain = 0
        cur = nid
        seen = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            node = tree.nodes.get(cur) or revealed.get(cur)
            if node is None or node.parent_id is None:
                break
            chain += 1
            cur = node.parent_id
        depth[nid] = chain
    return depth


POLICY_KINDS = {
    DynamicPortfolio.kind: DynamicPortfolio,
    OptimalPolicy.kind: OptimalPolicy,
    LeanDAGPolicy.kind: LeanDAGPolicy,
    DeepestFirst.kind: DeepestFirst,
    WidestFirst.kind: WidestFirst,
}


def build_policy(spec: Dict[str, Any]) -> Policy:
    """Rebuild a policy from a JSON-serialisable spec produced by Policy.spec()."""
    kind = spec.get("kind", DynamicPortfolio.kind)
    cls = POLICY_KINDS.get(kind)
    if cls is None:
        raise ValueError(f"unknown policy kind: {kind!r}")
    # `label` and any other metadata are not constructor arguments.
    params = {k: v for k, v in spec.items() if k not in ("kind", "label", "rationale")}
    return cls(**params)


def policy_spec(policy: Policy, label: Optional[str] = None) -> Dict[str, Any]:
    """A policy as plain JSON. This is what the loop persists, not code."""
    spec: Dict[str, Any] = {"kind": getattr(policy, "kind", "custom")}
    if hasattr(policy, "params"):
        spec.update(policy.params())
    else:
        spec["beta"] = policy.beta
    if label:
        spec["label"] = label
    return spec


def replay(
    tree: DiscoveryTree,
    policy: Policy,
    problem: Optional[Problem] = None,
    beta1: float = 0.01,
    beta2: float = 0.05,
    max_rounds: int = 40,
    strict_real_only: bool = False,
    crossover_resolver: Optional[Callable[[Node, Node], Optional[Node]]] = None,
    max_probes: Optional[int] = None,
) -> Dict[str, float]:
    """Replay one policy against one frozen tree. Pure computation."""
    use_cf = False if strict_real_only else bool(getattr(policy, "use_counterfactual", False))
    use_xo = bool(getattr(policy, "use_crossover", False))
    world = World(
        tree,
        problem,
        allow_counterfactual=use_cf,
        allow_crossover=use_xo,
        strict_real_only=strict_real_only,
        crossover_resolver=crossover_resolver,
    )
    for _ in range(max_rounds):
        if max_probes is not None and world.probes >= max_probes:
            break
        batch = policy.batch(world)
        if not batch:
            break
        if max_probes is not None:
            rem = max_probes - world.probes
            if rem <= 0:
                break
            batch = batch[:rem]
        world.probe(batch)
    return world.reward(beta1, beta2)


def replay_over_history(
    trees: Sequence[DiscoveryTree],
    policy: Policy,
    problem: Optional[Problem] = None,
    beta1: float = 0.01,
    beta2: float = 0.05,
    max_rounds: int = 40,
    strict_real_only: bool = False,
    crossover_resolver: Optional[Callable[[Node, Node], Optional[Node]]] = None,
    max_probes: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Mean reward over every recorded tree, which is what makes policy selection
    monotone: because the incumbent is always in the candidate set, the chosen
    policy can never score worse on the frozen history than the current one.
    """
    if not trees:
        return {"mean_v": 0.0, "per_tree": [], "trees": 0}
    per = [
        replay(
            t,
            policy,
            problem,
            beta1,
            beta2,
            max_rounds,
            strict_real_only=strict_real_only,
            crossover_resolver=crossover_resolver,
            max_probes=max_probes,
        )
        for t in trees
    ]
    return {
        "mean_v": sum(p["v"] for p in per) / len(per),
        "mean_quality": sum(p["quality"] for p in per) / len(per),
        "mean_probes": sum(p["probes"] for p in per) / len(per),
        "per_tree": per,
        "trees": len(per),
    }


def select_policy(
    candidates: Dict[str, Policy],
    trees: Sequence[DiscoveryTree],
    problem: Optional[Problem] = None,
    beta1: float = 0.01,
    beta2: float = 0.05,
    max_rounds: int = 40,
    strict_real_only: bool = False,
    crossover_resolver: Optional[Callable[[Node, Node], Optional[Node]]] = None,
    max_probes: Optional[int] = None,
) -> Dict[str, Any]:
    """
    argmax over candidate policies by mean replay score.

    Include the incumbent under some key to obtain the paper's guarantee: the
    returned policy is never worse than the incumbent on the frozen history.
    """
    scored = {
        name: replay_over_history(
            trees,
            pol,
            problem,
            beta1,
            beta2,
            max_rounds,
            strict_real_only=strict_real_only,
            crossover_resolver=crossover_resolver,
            max_probes=max_probes,
        )
        for name, pol in candidates.items()
    }
    best = max(scored, key=lambda k: scored[k]["mean_v"]) if scored else None
    ranked = sorted(scored.items(), key=lambda kv: kv[1]["mean_v"], reverse=True)
    return {
        "best": best,
        "best_mean_v": scored[best]["mean_v"] if best else 0.0,
        "ranking": [(n, round(s["mean_v"], 6)) for n, s in ranked],
        "detail": scored,
    }


def sweep_beta(
    trees: Sequence[DiscoveryTree],
    problem: Optional[Problem] = None,
    policy_cls=DynamicPortfolio,
    values: Optional[Sequence[float]] = None,
    beta1: float = 0.01,
    beta2: float = 0.05,
    strict_real_only: bool = False,
    crossover_resolver: Optional[Callable[[Node, Node], Optional[Node]]] = None,
    max_probes: Optional[int] = None,
) -> List[tuple]:
    """Offline beta sweep. This is the 'dreaming' step in its simplest form."""
    vals = list(values) if values is not None else [i / 10 for i in range(11)]
    out = []
    for v in vals:
        res = replay_over_history(
            trees,
            policy_cls(beta=v),
            problem,
            beta1,
            beta2,
            strict_real_only=strict_real_only,
            crossover_resolver=crossover_resolver,
            max_probes=max_probes,
        )
        out.append((round(v, 3), round(res["mean_v"], 6)))
    return sorted(out, key=lambda kv: kv[1], reverse=True)


def pareto_sweep(
    trees: Sequence[DiscoveryTree],
    problem: Optional[Problem] = None,
    policy_cls=OptimalPolicy,
    values: Optional[Sequence[float]] = None,
    lam: float = 0.5,
    beta1: float = 0.01,
    beta2: float = 0.05,
) -> Dict[str, Any]:
    """
    Appendix B.2 Pareto sweep evaluation:
        pareto.reward = pareto.auc - lambda * parallel_penalty
    where:
    - `pareto.auc` measures mean quality-minus-work across the beta grid, and
    - `parallel_penalty` is the mean of `rounds / max(1, probes)` (1.0 for serial
      probes, approaching `1 / W` for full parallel batches).
    """
    vals = list(values) if values is not None else [i / 10 for i in range(11)]
    prob = problem or Problem()
    curve: List[Dict[str, float]] = []

    for b in vals:
        res = replay_over_history(trees, policy_cls(beta=b), prob, beta1, beta2)
        par_pens = (
            [pt["rounds"] / max(1.0, pt["probes"]) for pt in res["per_tree"]]
            if res["per_tree"]
            else [1.0]
        )
        mean_par_pen = sum(par_pens) / len(par_pens)
        curve.append(
            {
                "beta": round(b, 3),
                "mean_v": round(res["mean_v"], 6),
                "mean_quality": round(res["mean_quality"], 6),
                "mean_probes": round(res["mean_probes"], 4),
                "parallel_penalty": round(mean_par_pen, 6),
            }
        )

    auc = sum(p["mean_quality"] - beta1 * p["mean_probes"] for p in curve) / max(
        1, len(curve)
    )
    mean_par_penalty = sum(p["parallel_penalty"] for p in curve) / max(1, len(curve))
    reward = auc - lam * mean_par_penalty
    return {
        "pareto_reward": round(reward, 6),
        "pareto_auc": round(auc, 6),
        "parallel_penalty": round(mean_par_penalty, 6),
        "curve": curve,
    }


def evaluate_flat_plateau(
    eval_fn: Callable[[Sequence[float]], float],
    theta_opt: Sequence[float],
    bounds: Optional[Sequence[Tuple[float, float]]] = None,
    rel_jitter: float = 0.05,
    n_directions: int = 20,
    max_drop_tol: Optional[float] = None,
    max_drop_ratio: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Neuro-Symbolic Anti-Spike Flatness / Jitter Test:
    Perturbs all parameters `theta_opt` by +/- `rel_jitter` (default +/- 5%)
    across `n_directions` (default 20) deterministic seeded directions in R^d.
    Detects sharp needle overfitting ('игольное ушко') where a tiny parameter shift
    causes a cliff drop in performance.
    """
    base_vec = [float(x) for x in theta_opt]
    d = len(base_vec)
    peak_score = float(eval_fn(base_vec))
    if d == 0 or n_directions <= 0:
        return {
            "peak_score": round(peak_score, 6),
            "plateau_mean": round(peak_score, 6),
            "plateau_std": 0.0,
            "plateau_min": round(peak_score, 6),
            "cliff_drop": 0.0,
            "worst_drop": 0.0,
            "is_sharp_spike": False,
            "n_directions": 0,
            "rel_jitter": rel_jitter,
            "perturbed_scores": [],
        }

    radii: List[float] = []
    for j in range(d):
        if abs(base_vec[j]) > 1e-9:
            r_j = rel_jitter * abs(base_vec[j])
        elif bounds is not None and j < len(bounds):
            r_j = rel_jitter * abs(float(bounds[j][1]) - float(bounds[j][0]))
        else:
            r_j = rel_jitter
        radii.append(r_j)

    rng = random.Random(seed)
    perturbed_scores: List[float] = []
    for k in range(n_directions):
        if k < min(2 * d, n_directions // 2):
            # Deterministic axis-coupled +/- 100% corner/diagonal shifts
            axis = k // 2
            sign = 1.0 if (k % 2 == 0) else -1.0
            raw_dir = [
                sign
                if j == axis
                else (0.5 * sign if ((j + k) % 2 == 0) else -0.5 * sign)
                for j in range(d)
            ]
        else:
            raw_dir = [rng.uniform(-1.0, 1.0) for _ in range(d)]
            max_abs = max((abs(u) for u in raw_dir), default=1.0)
            if max_abs > 1e-9:
                raw_dir = [u / max_abs for u in raw_dir]

        trial_vec: List[float] = []
        for j in range(d):
            val = base_vec[j] + radii[j] * raw_dir[j]
            if bounds is not None and j < len(bounds):
                lo_j, hi_j = float(bounds[j][0]), float(bounds[j][1])
                val = max(lo_j, min(hi_j, val))
            trial_vec.append(val)
        perturbed_scores.append(float(eval_fn(trial_vec)))

    plateau_mean = sum(perturbed_scores) / len(perturbed_scores)
    plateau_min = min(perturbed_scores)
    variance = sum((s - plateau_mean) ** 2 for s in perturbed_scores) / len(
        perturbed_scores
    )
    plateau_std = math.sqrt(variance)
    cliff_drop = peak_score - plateau_mean
    worst_drop = peak_score - plateau_min
    tol = (
        float(max_drop_tol)
        if max_drop_tol is not None
        else max_drop_ratio * max(abs(peak_score), 1.0)
    )
    is_sharp_spike = bool(cliff_drop > tol)
    return {
        "peak_score": round(peak_score, 6),
        "plateau_mean": round(plateau_mean, 6),
        "plateau_std": round(plateau_std, 6),
        "plateau_min": round(plateau_min, 6),
        "cliff_drop": round(cliff_drop, 6),
        "worst_drop": round(worst_drop, 6),
        "is_sharp_spike": is_sharp_spike,
        "n_directions": n_directions,
        "rel_jitter": rel_jitter,
        "perturbed_scores": [round(s, 6) for s in perturbed_scores],
    }


def prune_tunable_params(
    eval_fn: Callable[[Sequence[float]], float],
    theta_opt: Sequence[float],
    theta_default: Sequence[float],
    param_names: Optional[Sequence[str]] = None,
    delta_tol: float = 1e-3,
) -> Dict[str, Any]:
    """
    RRSI Complexity Pruner (Секатор параметров из статьи RRSI):
    Freezes each tuned parameter in `theta_opt` back to `theta_default[i]` one by one.
    Greedily eliminates parameters whose removal reduces the objective by at most
    `delta_tol` (or improves it), locking them permanently to their default values.
    """
    current = [float(x) for x in theta_opt]
    defaults = [float(x) for x in theta_default]
    d = len(current)
    if len(defaults) != d:
        raise ValueError(
            f"theta_opt length ({d}) != theta_default length ({len(defaults)})"
        )
    names = (
        list(param_names)
        if param_names is not None and len(param_names) == d
        else [f"param_{i}" for i in range(d)]
    )
    full_score = float(eval_fn(current))

    ablation_table: List[Dict[str, Any]] = []
    active_indices: List[int] = []
    for i in range(d):
        if abs(current[i] - defaults[i]) <= 1e-12:
            ablation_table.append(
                {
                    "index": i,
                    "name": names[i],
                    "opt_val": current[i],
                    "default_val": defaults[i],
                    "score_when_frozen": round(full_score, 6),
                    "drop": 0.0,
                    "status": "pruned_already_default",
                }
            )
        else:
            active_indices.append(i)
            trial = list(current)
            trial[i] = defaults[i]
            s_frozen = float(eval_fn(trial))
            drop = full_score - s_frozen
            ablation_table.append(
                {
                    "index": i,
                    "name": names[i],
                    "opt_val": current[i],
                    "default_val": defaults[i],
                    "score_when_frozen": round(s_frozen, 6),
                    "drop": round(drop, 6),
                    "status": "candidate",
                }
            )

    # Greedy backward elimination of low-impact parameters
    pruned_indices: Set[int] = {i for i in range(d) if i not in active_indices}
    while active_indices:
        best_idx = None
        best_trial_score = -float("inf")
        best_drop = float("inf")
        for idx in active_indices:
            trial = list(current)
            trial[idx] = defaults[idx]
            s_try = float(eval_fn(trial))
            drop_from_full = full_score - s_try
            if drop_from_full < best_drop:
                best_drop = drop_from_full
                best_trial_score = s_try
                best_idx = idx
        if best_idx is not None and best_drop <= delta_tol:
            current[best_idx] = defaults[best_idx]
            active_indices.remove(best_idx)
            pruned_indices.add(best_idx)
            if best_trial_score > full_score:
                full_score = best_trial_score
        else:
            break

    for row in ablation_table:
        idx = int(row["index"])
        if idx in pruned_indices and row["status"] == "candidate":
            row["status"] = "pruned_redundant"
        elif idx not in pruned_indices:
            row["status"] = "kept_essential"

    pruned_score = float(eval_fn(current))
    kept_names = [names[i] for i in range(d) if i not in pruned_indices]
    pruned_names = [names[i] for i in range(d) if i in pruned_indices]
    return {
        "theta_pruned": current,
        "full_score": round(full_score, 6),
        "pruned_score": round(pruned_score, 6),
        "active_count": len(kept_names),
        "pruned_count": len(pruned_names),
        "kept_params": kept_names,
        "pruned_params": pruned_names,
        "ablation_table": ablation_table,
    }


def profile_callable_lines(
    fn: Callable[..., Any],
    *args: Any,
    top_k: int = 3,
    max_line_events: int = 50000,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Automated Bottleneck Autopsy Line Profiler:
    Executes `fn(*args, **kwargs)` under a lightweight `sys.settrace` line timer
    (`time.perf_counter_ns`) scoped to the candidate's source file, returning the
    function result along with the `top_k` source lines consuming the most CPU time.
    Automatically detaches `sys.settrace` after `max_line_events` (default 50,000)
    events so pure-Python inner loops never suffer unbounded tracing overhead.
    """
    code_obj = getattr(fn, "__code__", None)
    target_file = getattr(code_obj, "co_filename", None)
    frame_last: Dict[int, Tuple[str, int, int]] = {}
    line_stats: Dict[Tuple[str, int], List[int]] = {}
    event_counter = [0]
    capped = [False]

    def _trace(frame: Any, event: str, arg: Any) -> Any:
        now = time.perf_counter_ns()
        fid = id(frame)
        if fid in frame_last:
            prev_file, prev_line, prev_t = frame_last[fid]
            dt = max(0, now - prev_t)
            key = (prev_file, prev_line)
            if key not in line_stats:
                line_stats[key] = [dt, 1]
            else:
                line_stats[key][0] += dt
                line_stats[key][1] += 1

        event_counter[0] += 1
        if max_line_events > 0 and event_counter[0] >= max_line_events:
            capped[0] = True
            frame_last.clear()
            sys.settrace(old_trace)
            return None

        f_code = frame.f_code
        f_file = f_code.co_filename
        if event == "call":
            if target_file is not None and f_file != target_file:
                return None
            if f_code.co_name == "profile_callable_lines":
                return None
            frame_last[fid] = (f_file, frame.f_lineno, time.perf_counter_ns())
            return _trace
        elif event == "line":
            frame_last[fid] = (f_file, frame.f_lineno, time.perf_counter_ns())
            return _trace
        elif event in ("return", "exception"):
            frame_last.pop(fid, None)
            return _trace
        return _trace

    old_trace = sys.gettrace()
    t0 = time.perf_counter_ns()
    try:
        sys.settrace(_trace)
        result = fn(*args, **kwargs)
    finally:
        sys.settrace(old_trace)
    wall_ns = max(1, time.perf_counter_ns() - t0)

    total_line_ns = max(1, sum(v[0] for v in line_stats.values()))
    ranked = sorted(line_stats.items(), key=lambda kv: kv[1][0], reverse=True)[
        : max(1, top_k)
    ]
    hotspots: List[Dict[str, Any]] = []
    for (fname, lineno), (ns, hits) in ranked:
        src_line = linecache.getline(fname, lineno).strip()
        hotspots.append(
            {
                "line_no": int(lineno),
                "code": src_line,
                "pct_time": round(100.0 * ns / total_line_ns, 2),
                "time_ms": round(ns / 1e6, 4),
                "hits": int(hits),
            }
        )
    return {
        "result": result,
        "total_time_ms": round(wall_ns / 1e6, 4),
        "line_events_sampled": int(event_counter[0]),
        "trace_capped": bool(capped[0]),
        "line_hotspots": hotspots,
    }


def ideate_over_history(
    trees: Sequence[DiscoveryTree],
    problem: Optional[Problem] = None,
    skill_state: Optional[MutableSkillState] = None,
    library_primitives: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """
    Lean-DAG-RSI v8 Ideation Synthesizer:
    Analyzes all recorded discovery trees and produces concrete, actionable
    mechanisms for generating NEW ideas in the next online round:
      1. `crossovers`: pairs of distinct above-baseline branches (`CROSSOVER(u,v)`)
         ranked by Error-Fingerprint union coverage (`len(pass_u | pass_v)`) when
         `pass_mask` is recorded, avoiding blind crossover of identical-outcome clones.
      2. `censored_breakthroughs`: fast-rising branches (`last_gain > 0`) that were
         cut off early (`depth < max_depth`) and should be deepened first (`s_cf(v)`).
      3. `repairable_anchors`: branches with a strong `successful_anchor` whose
         latest attempt failed with a repairable error (`syntax_error`, `oom`, etc.).
      4. `neuro_symbolic_splits`: branches experiencing diminishing tweaks (`stagnation >= 1`)
         where continuous parameters/thresholds should be handed off to a numerical
         optimizer with Flat-Plateau Jitter (`evaluate_flat_plateau`) and RRSI Parameter
         Pruning (`prune_tunable_params`).
      5. `bottleneck_diagnostics`: automated forensic pinpointing from `failure_breakdown`
         (dominant error tag) and `line_hotspots` (top CPU hotspot source line).
      6. `dead_ends`: confirmed `algorithmic_failure` branches to never repeat.
      7. `backward_subgoals`: BES + LADDER backward subgoal decomposition for dead buckets
         where `M_{v, b*} <= 0` across all evaluated nodes.
      8. `skill_state`: bounded, schema-validated `MutableSkillState` (`SKILL.state`)
         updated atomically across `trees` with raw intermediate traces discarded.
    """
    prob = problem or Problem()
    crossovers: List[Dict[str, Any]] = []
    censored_breakthroughs: List[Dict[str, Any]] = []
    repairable_anchors: List[Dict[str, Any]] = []
    neuro_symbolic_splits: List[Dict[str, Any]] = []
    bottleneck_diagnostics: List[Dict[str, Any]] = []
    dead_ends: List[Dict[str, Any]] = []

    active_state = (
        skill_state
        if skill_state is not None
        else MutableSkillState(task=trees[0].task if trees else "default")
    )

    for idx, tree in enumerate(trees):
        active_state.commit_cycle(tree, prob, library_primitives=library_primitives)
        tukey_cap = compute_tukey_cap(tree, prob)
        w_full = World(tree, prob, allow_counterfactual=True, allow_crossover=True)
        # Reveal all recorded nodes to inspect the full realized tree structure
        for nid, node in tree.nodes.items():
            w_full.revealed[nid] = node
        trajs = reconstruct_trajectories(w_full)
        max_d = max((t.depth for t in trajs.values()), default=1)

        promising_branches: List[BranchTrajectory] = []
        for bid, tr in sorted(trajs.items()):
            if tr.hard_failed:
                dead_ends.append(
                    {
                        "tree_index": idx,
                        "branch": bid,
                        "frontier_id": tr.frontier_id,
                        "fail_class": prob.class_of(tree.nodes[tr.frontier_id]),
                        "score": tr.latest_score,
                    }
                )
                continue
            if tr.repairable_failed and tr.successful_anchor >= tree.baseline_score:
                frontier_node = tree.nodes[tr.frontier_id]
                repairable_anchors.append(
                    {
                        "tree_index": idx,
                        "branch": bid,
                        "frontier_id": tr.frontier_id,
                        "successful_anchor": tr.successful_anchor,
                        "fail_class": prob.class_of(frontier_node),
                        "error": frontier_node.error,
                    }
                )
            if tr.successful_anchor > tree.baseline_score:
                promising_branches.append(tr)
                if tr.depth < max_d and tr.last_gain > 0:
                    est_cf = round(
                        tr.successful_anchor + 0.65 * min(tr.last_gain, tukey_cap), 4
                    )
                    censored_breakthroughs.append(
                        {
                            "tree_index": idx,
                            "branch": bid,
                            "frontier_id": tr.frontier_id,
                            "depth": tr.depth,
                            "max_tree_depth": max_d,
                            "current_score": tr.successful_anchor,
                            "last_gain": round(tr.last_gain, 4),
                            "projected_s_cf": est_cf,
                        }
                    )
                if tr.stagnation_steps >= 1 and tr.depth >= 2:
                    neuro_symbolic_splits.append(
                        {
                            "tree_index": idx,
                            "branch": bid,
                            "frontier_id": tr.frontier_id,
                            "anchor_score": tr.successful_anchor,
                            "last_gain": round(tr.last_gain, 4),
                            "recommendation": (
                                f"Branch {bid} ({tr.frontier_id}) plateaued after {tr.depth} steps "
                                f"(last_gain={tr.last_gain:.3f}). Freeze discrete structure, optimize "
                                "continuous parameters via L-BFGS-B / coordinate search, and validate "
                                "with evaluate_flat_plateau() + prune_tunable_params()."
                            ),
                        }
                    )

        # Automated Bottleneck Autopsy over recorded nodes (`failure_breakdown` & `line_hotspots`)
        valid_tree_nodes = [
            n
            for nid, n in tree.nodes.items()
            if nid != tree.root_id and prob.is_success(n)
        ]
        valid_tree_nodes.sort(key=lambda n: prob.score(n), reverse=True)
        for n in valid_tree_nodes:
            fb = (
                n.failure_breakdown
                if n.failure_breakdown
                else n.meta.get("failure_breakdown", {})
            )
            lh = n.line_hotspots if n.line_hotspots else n.meta.get("line_hotspots", [])
            if not fb and not lh:
                continue
            top_tag = None
            top_tag_val = 0.0
            top_tag_share_pct = 0.0
            if isinstance(fb, dict) and fb:
                total_fb = sum(max(0.0, float(v)) for v in fb.values())
                sorted_fb = sorted(
                    fb.items(), key=lambda kv: float(kv[1]), reverse=True
                )
                top_tag = str(sorted_fb[0][0])
                top_tag_val = float(sorted_fb[0][1])
                top_tag_share_pct = (
                    round(100.0 * top_tag_val / total_fb, 2) if total_fb > 0 else 0.0
                )

            top_hotspot = None
            if isinstance(lh, list) and lh:
                sorted_lh = sorted(
                    lh, key=lambda item: float(item.get("pct_time", 0.0)), reverse=True
                )
                top_hotspot = sorted_lh[0]

            parts: List[str] = []
            if top_hotspot is not None:
                parts.append(
                    f"{float(top_hotspot.get('pct_time', 0.0)):.1f}% of CPU time is in line "
                    f"{top_hotspot.get('line_no')} (`{top_hotspot.get('code', '')}`)"
                )
            if top_tag is not None:
                parts.append(
                    f"{top_tag_share_pct:.1f}% of failures occur in tag `{top_tag}` ({top_tag_val:g})"
                )
            bottleneck_diagnostics.append(
                {
                    "tree_index": idx,
                    "node_id": n.id,
                    "branch": n.branch,
                    "score": prob.score(n),
                    "top_failure_tag": top_tag,
                    "top_failure_value": top_tag_val,
                    "top_failure_share_pct": top_tag_share_pct,
                    "top_hotspot": top_hotspot,
                    "failure_breakdown": dict(fb) if isinstance(fb, dict) else {},
                    "line_hotspots": list(lh) if isinstance(lh, list) else [],
                    "autopsy_prompt": f"Node {n.id} (score={prob.score(n):.4f}): "
                    + " and ".join(parts)
                    + ".",
                }
            )

        promising_branches.sort(key=lambda t: t.successful_anchor, reverse=True)
        if len(promising_branches) >= 2:
            # Evaluate all pairs (u_tr, v_tr) using Error Fingerprint union coverage
            pair_candidates: List[
                Tuple[Tuple[float, float, float], Dict[str, Any]]
            ] = []
            for i in range(len(promising_branches)):
                for j in range(i + 1, len(promising_branches)):
                    u_tr, v_tr = promising_branches[i], promising_branches[j]
                    u_node = max(
                        (n for n in u_tr.nodes if prob.is_success(n)),
                        key=lambda n: prob.score(n),
                        default=tree.nodes[u_tr.frontier_id],
                    )
                    v_node = max(
                        (n for n in v_tr.nodes if prob.is_success(n)),
                        key=lambda n: prob.score(n),
                        default=tree.nodes[v_tr.frontier_id],
                    )
                    fp = compute_error_fingerprint(
                        u_node,
                        v_node,
                        tree.baseline_score,
                        u_tr.successful_anchor,
                        v_tr.successful_anchor,
                        tukey_cap=tukey_cap,
                    )
                    if fp["has_fingerprint"] and fp["oracle_union_gain"] <= 0.0:
                        prio = (
                            -1.0,
                            fp["projected_score"],
                            u_tr.successful_anchor + v_tr.successful_anchor,
                        )
                    else:
                        prio = (
                            fp["oracle_union_gain"],
                            fp["projected_score"],
                            u_tr.successful_anchor + v_tr.successful_anchor,
                        )
                    if fp["has_fingerprint"]:
                        synth_prompt = (
                            f"Error-Fingerprint Crossover: combine {u_tr.frontier_id} "
                            f"(branch {u_tr.branch_id}, score={u_tr.successful_anchor}, "
                            f"pass_rate={fp['rate_u']:.2%}, unique_wins={fp['unique_u']}) with "
                            f"{v_tr.frontier_id} (branch {v_tr.branch_id}, score={v_tr.successful_anchor}, "
                            f"pass_rate={fp['rate_v']:.2%}, unique_wins={fp['unique_v']}) -> "
                            f"oracle union={fp['union_rate']:.2%} (+{fp['oracle_union_gain']:.2%} gain)."
                        )
                    else:
                        synth_prompt = (
                            f"Combine the mechanism of {u_tr.frontier_id} (branch {u_tr.branch_id}, "
                            f"score={u_tr.successful_anchor}) with the complementary mechanism of "
                            f"{v_tr.frontier_id} (branch {v_tr.branch_id}, score={v_tr.successful_anchor})."
                        )
                    entry = {
                        "tree_index": idx,
                        "action": f"CROSSOVER({u_tr.frontier_id},{v_tr.frontier_id})",
                        "parent_u": u_tr.frontier_id,
                        "parent_v": v_tr.frontier_id,
                        "score_u": u_tr.successful_anchor,
                        "score_v": v_tr.successful_anchor,
                        "has_error_fingerprint": fp["has_fingerprint"],
                        "oracle_union_rate": fp["union_rate"],
                        "oracle_union_gain": fp["oracle_union_gain"],
                        "unique_wins_u": fp["unique_u"],
                        "unique_wins_v": fp["unique_v"],
                        "projected_hybrid_score": fp["projected_score"],
                        "synthesis_prompt": synth_prompt,
                    }
                    pair_candidates.append((prio, entry))

            pair_candidates.sort(key=lambda item: item[0], reverse=True)
            if pair_candidates:
                crossovers.append(pair_candidates[0][1])

    harness_diagnostics = diagnose_harness_failures(trees, prob)
    backward_subgoals = decompose_dead_buckets(trees, prob)
    return {
        "crossovers": crossovers,
        "censored_breakthroughs": censored_breakthroughs,
        "repairable_anchors": repairable_anchors,
        "neuro_symbolic_splits": neuro_symbolic_splits,
        "bottleneck_diagnostics": bottleneck_diagnostics,
        "harness_diagnostics": harness_diagnostics,
        "dead_ends": dead_ends,
        "backward_subgoals": backward_subgoals,
        "skill_state": active_state.to_dict(),
    }


def validate_hypothesis_contract(contract: Dict[str, Any]) -> Dict[str, Any]:
    """
    Operational Hypothesis Pre-Commitment Gate H = (c, pi, d, a)
    (DiscoveryRSI Definition 1, Eq. 1, p. 5 & Figure 3, p. 7):
    Verifies that a candidate hypothesis declares all four required components
    BEFORE compiling or executing code on data:
      - `claim` (c): evidence-grounded claim specifying population/system and metric.
      - `plan` (pi): investigation plan specifying data splits, baseline comparisons, and controls.
      - `decision_criteria` (d): pre-committed rules for `support`, `weaken`, and `inconclusive` (`unclear`).
      - `alternative_explanations` (a): list/dict of confounders, biases, or artifacts + control checks.
    """
    if not isinstance(contract, dict):
        return {
            "valid": False,
            "missing_fields": [
                "claim",
                "plan",
                "decision_criteria",
                "alternative_explanations",
            ],
            "confounder_count": 0,
            "has_tri_state_criteria": False,
            "summary": "Invalid contract type (expected dict).",
        }

    missing: List[str] = []
    claim = str(contract.get("claim", "")).strip()
    if len(claim) < 5:
        missing.append("claim")

    plan = contract.get("plan")
    if isinstance(plan, dict):
        if not plan:
            missing.append("plan")
    elif isinstance(plan, str):
        if len(plan.strip()) < 5:
            missing.append("plan")
    else:
        missing.append("plan")

    criteria = contract.get("decision_criteria")
    has_tri_state = False
    if isinstance(criteria, dict):
        keys_lower = {str(k).lower() for k in criteria.keys()}
        has_support = "support" in keys_lower
        has_weaken = "weaken" in keys_lower
        has_unclear = ("inconclusive" in keys_lower) or ("unclear" in keys_lower)
        has_tri_state = bool(
            has_support
            and has_weaken
            and has_unclear
            and all(str(v).strip() for v in criteria.values())
        )
        if not has_tri_state:
            missing.append("decision_criteria(support/weaken/inconclusive)")
    else:
        missing.append("decision_criteria")

    alt = contract.get("alternative_explanations")
    confounder_count = 0
    if isinstance(alt, (list, tuple)):
        valid_alts = [x for x in alt if str(x).strip()]
        confounder_count = len(valid_alts)
    elif isinstance(alt, dict):
        valid_alts = [k for k, v in alt.items() if str(k).strip() and str(v).strip()]
        confounder_count = len(valid_alts)
    if confounder_count == 0:
        missing.append("alternative_explanations")

    is_valid = len(missing) == 0
    return {
        "valid": is_valid,
        "missing_fields": missing,
        "confounder_count": confounder_count,
        "has_tri_state_criteria": has_tri_state,
        "summary": (
            f"PASS: H=(c,pi,d,a) pre-committed with {confounder_count} confounder control(s)."
            if is_valid
            else f"REJECTED: missing or incomplete {missing}."
        ),
    }


def diagnose_harness_failures(
    trees: Sequence[DiscoveryTree],
    problem: Optional[Problem] = None,
) -> Dict[str, Any]:
    """
    Harness Replay Diagnostic Engine (DiscoveryRSI Sec. 3.4 & App. A.4, pp. 9, 25):
    Joins decision, contribution, and execution records across `trees` to locate
    four recurring workflow/harness breakdowns:
      1. `repeated_exploration`: distinct nodes/branches with 100% overlapping
         `pass_mask` (`oracle_union_gain == 0`) or identical score + tunable parameters.
      2. `failed_tool_use`: repairable execution failures (`timeout`, `syntax_error`, `oom`)
         that were never followed up by a repair child node.
      3. `lost_artifacts`: above-baseline successful nodes (`score > baseline_score`)
         whose `artifact` and `tunable_params` are both empty (unreproducible state).
      4. `premature_closure`: branches abandoned at depth 1 despite either positive gain
         (`last_gain > 0`) or a single repairable failure while the tree grew deeper.
    """
    prob = problem or Problem()
    repeated_exploration: List[Dict[str, Any]] = []
    failed_tool_use: List[Dict[str, Any]] = []
    lost_artifacts: List[Dict[str, Any]] = []
    premature_closure: List[Dict[str, Any]] = []

    for idx, tree in enumerate(trees):
        children_map = tree.children_map
        w_full = World(tree, prob, allow_counterfactual=True, allow_crossover=True)
        for nid, node in tree.nodes.items():
            w_full.revealed[nid] = node
        trajs = reconstruct_trajectories(w_full)
        max_d = max((t.depth for t in trajs.values()), default=1)

        # 1. Check nodes for failed_tool_use and lost_artifacts
        success_nodes: List[Node] = []
        for nid, node in tree.nodes.items():
            if nid == tree.root_id:
                continue
            ch_ids = children_map.get(nid, [])
            if not prob.is_success(node) and prob.repairable(node) and len(ch_ids) == 0:
                failed_tool_use.append(
                    {
                        "tree_index": idx,
                        "node_id": nid,
                        "branch": node.branch,
                        "fail_class": prob.class_of(node),
                        "error": node.error,
                        "remedy": f"Queue a Repair slot on `{nid}` ({prob.class_of(node)}).",
                    }
                )
            if prob.is_success(node) and prob.score(node) > tree.baseline_score:
                success_nodes.append(node)
                t_params = getattr(node, "tunable_params", None) or node.meta.get(
                    "tunable_params"
                )
                has_art = (
                    bool(node.artifact)
                    or bool(t_params)
                    or bool(
                        node.meta.get("artifact_hash") or node.meta.get("checkpoint")
                    )
                )
                if not has_art:
                    lost_artifacts.append(
                        {
                            "tree_index": idx,
                            "node_id": nid,
                            "branch": node.branch,
                            "score": prob.score(node),
                            "remedy": (
                                f"Node `{nid}` beat baseline ({prob.score(node)} > {tree.baseline_score}) "
                                "without persisting `artifact` or `tunable_params`."
                            ),
                        }
                    )

        # 2. Check pairwise repeated_exploration among successful nodes
        for i in range(len(success_nodes)):
            for j in range(i + 1, len(success_nodes)):
                u, v = success_nodes[i], success_nodes[j]
                if u.branch == v.branch:
                    continue
                fp = compute_error_fingerprint(
                    u,
                    v,
                    tree.baseline_score,
                    prob.score(u),
                    prob.score(v),
                )
                is_clone_fp = bool(
                    fp["has_fingerprint"] and fp["oracle_union_gain"] <= 1e-9
                )
                u_tp = getattr(u, "tunable_params", None) or u.meta.get(
                    "tunable_params"
                )
                v_tp = getattr(v, "tunable_params", None) or v.meta.get(
                    "tunable_params"
                )
                is_clone_params = bool(
                    not fp["has_fingerprint"]
                    and abs(prob.score(u) - prob.score(v)) <= 1e-9
                    and u_tp
                    and u_tp == v_tp
                )
                if is_clone_fp or is_clone_params:
                    repeated_exploration.append(
                        {
                            "tree_index": idx,
                            "node_u": u.id,
                            "node_v": v.id,
                            "branch_u": u.branch,
                            "branch_v": v.branch,
                            "reason": (
                                "zero_oracle_union_gain"
                                if is_clone_fp
                                else "identical_score_and_params"
                            ),
                            "remedy": (
                                f"Branches {u.branch} (`{u.id}`) and {v.branch} (`{v.id}`) "
                                "duplicate the same outcome slice; suppress clone credit via family cap."
                            ),
                        }
                    )

        # 3. Check trajectories for premature_closure
        for bid, tr in sorted(trajs.items()):
            if tr.depth == 1 and max_d >= 2 and not tr.hard_failed:
                if tr.last_gain > 0 or tr.repairable_failed:
                    premature_closure.append(
                        {
                            "tree_index": idx,
                            "branch": bid,
                            "frontier_id": tr.frontier_id,
                            "depth": tr.depth,
                            "max_tree_depth": max_d,
                            "last_gain": round(tr.last_gain, 4),
                            "repairable_failed": tr.repairable_failed,
                            "remedy": (
                                f"Branch {bid} (`{tr.frontier_id}`) closed at depth 1 "
                                f"(max_depth={max_d}); resume continuation or recovery."
                            ),
                        }
                    )

    total_issues = (
        len(repeated_exploration)
        + len(failed_tool_use)
        + len(lost_artifacts)
        + len(premature_closure)
    )
    return {
        "total_issues": total_issues,
        "repeated_exploration": repeated_exploration,
        "failed_tool_use": failed_tool_use,
        "lost_artifacts": lost_artifacts,
        "premature_closure": premature_closure,
    }


def compute_provenance_credit(
    hypotheses: Sequence[Dict[str, Any]],
    kappa: float = 2.0,
    nu: float = 2.0,
    sigma_ref: float = 8.3333,
    q_min: float = 0.5,
    q_max: float = 2.0,
    lambda_breakthrough: float = 0.35,
    lambda_repair: float = 0.10,
    equal_repair_bonus: bool = False,
    lambda_p_legacy: float = 0.25,
    gamma_coord: float = 0.2,
    c_loc: float = 2.0,
    c_glob: float = 2.0,
    w_max: float = 2.0,
) -> Dict[str, Any]:
    """
    DiscoveryRSI Hypothesis Credit Optimization & Anti-Clone Family Cap
    (Appendix B, Equations 3, 14-23 & Proposition 1, pp. 8, 27-30):
      1. Conservative rating (Eq. 14): `s_h = mu_h - kappa * sigma_h`
      2. Tie-aware within-stratum rank (Eq. 15): `r_h` in [0, 1]
      3. Coverage & uncertainty damping (Eq. 16):
         `rho_cov = n_h / (n_h + nu)`, `rho_unc = 1 / (1 + sigma_h / sigma_ref)`
      4. Bounded hypothesis weight (Eq. 17 with fix for the 'Cautious A-Student' bug):
         In DiscoveryRSI Eq. 17, `necessary-repair` and `substantive-progress` received
         the exact same bonus `lambda_p = 0.25`, causing `Repair` to crowd out `Crossover`
         and `Novelty`. By default (`equal_repair_bonus=False`), we assign
         `lambda_breakthrough = 0.35` to breakthroughs/crossovers and `lambda_repair = 0.10`
         to routine repairs. Pass `equal_repair_bonus=True` for legacy Eq. 17 (`0.25`).
      5. Provenance-verified contributor shares (Eq. 18):
         `gamma_coord` (0.2) split across verified Lead trajectories `L_h`,
         `1 - gamma_coord` (0.8) split across verified Producer trajectories `P_h`
         (ancestry-only trajectories without verified content hash/diff receive 0).
      6. Local & global scientific-family caps (Eq. 19-20):
         Caps total credit of any clone family at `C_loc = 2.0` and `C_glob = 2.0`,
         and caps each trajectory at `W_max = 2.0` (Proposition 1 conservation).
    """
    if not hypotheses:
        return {
            "hypothesis_weights": {},
            "trajectory_weights": {},
            "balanced_omega": {},
            "family_totals": {},
            "conservation_verified": True,
        }

    # Step 1: Conservative ranking statistic s_h (Eq. 14)
    s_map: Dict[str, float] = {}
    for h in hypotheses:
        hid = str(h["id"])
        mu_h = float(h.get("mu", 0.0))
        sigma_h = max(0.0, float(h.get("sigma", 0.0)))
        s_map[hid] = mu_h - kappa * sigma_h

    n_total = len(hypotheses)
    q_raw_map: Dict[str, float] = {}
    r_map: Dict[str, float] = {}

    for h in hypotheses:
        hid = str(h["id"])
        s_h = s_map[hid]
        if n_total == 1:
            r_h = 0.5
        else:
            less = sum(1.0 for k_id, s_k in s_map.items() if s_k < s_h - 1e-12)
            ties = sum(1.0 for k_id, s_k in s_map.items() if abs(s_k - s_h) <= 1e-12)
            r_h = (less + 0.5 * ties) / float(n_total)
        r_map[hid] = r_h

        n_cmp = max(0.0, float(h.get("comparisons", 1)))
        sigma_h = max(0.0, float(h.get("sigma", 0.0)))
        valid_gate = bool(h.get("valid", True)) and (n_cmp >= 1.0) and not bool(
            h.get("marginal_repetition", False)
        )
        if not valid_gate:
            q_raw_map[hid] = 0.0
            continue

        rho_cov = n_cmp / (n_cmp + nu) if (n_cmp + nu) > 0 else 0.0
        rho_unc = 1.0 / (1.0 + sigma_h / sigma_ref) if sigma_ref > 0 else 1.0

        progress_kind = str(h.get("progress_kind", "none")).lower()
        if equal_repair_bonus:
            p_bonus = (
                lambda_p_legacy
                if progress_kind in ("breakthrough", "crossover", "substantive", "repair")
                else 0.0
            )
        else:
            if progress_kind in ("breakthrough", "crossover", "substantive"):
                p_bonus = lambda_breakthrough
            elif progress_kind == "repair":
                p_bonus = lambda_repair
            else:
                p_bonus = 0.0

        q_val = min(
            q_max,
            q_min + (q_max - q_min) * r_h * rho_cov * rho_unc + p_bonus,
        )
        q_raw_map[hid] = q_val

    # Step 2: Conjunctive Clone-Family Equivalence Class C_f & Local family cap F_loc (Eq. 19)
    # Two hypotheses u, v belong to the same clone family C_f if they share an explicit
    # family ID OR satisfy the CONJUNCTIVE proximity criterion:
    #   ||phi(u) - phi(v)||_inf <= 1e-3  AND  (IoU_AST(u, v) >= 0.8 or ||theta_u - theta_v||_inf <= 1e-4)
    # Ensuring behavioral coincidence alone without AST/parameter overlap never merges distinct algorithms.
    def _extract_hyp_vec(h_dict: Dict[str, Any]) -> List[float]:
        mv = h_dict.get("margin_vector") or h_dict.get("pass_mask")
        if isinstance(mv, (list, tuple)) and len(mv) > 0:
            return [float(x) for x in mv]
        return []

    def _extract_hyp_ast(h_dict: Dict[str, Any]) -> Set[str]:
        raw = h_dict.get("ast_touches") or h_dict.get("modified_symbols")
        if isinstance(raw, (list, tuple, set)) and raw:
            return {str(s) for s in raw}
        code_str = h_dict.get("code")
        if isinstance(code_str, str) and code_str.strip():
            try:
                import ast as _ast
                tree_ast = _ast.parse(code_str)
                syms: Set[str] = set()
                for n_ast in _ast.walk(tree_ast):
                    if isinstance(n_ast, _ast.FunctionDef):
                        syms.add(f"fn:{n_ast.name}")
                    elif isinstance(n_ast, _ast.Assign):
                        for t_ast in n_ast.targets:
                            if isinstance(t_ast, _ast.Name):
                                syms.add(f"var:{t_ast.id}")
                return syms
            except Exception:
                return {code_str.strip()}
        return set()

    def _extract_hyp_params(h_dict: Dict[str, Any]) -> List[float]:
        tp = h_dict.get("tunable_params") or h_dict.get("params")
        if isinstance(tp, dict):
            return [float(tp[k]) for k in sorted(tp.keys()) if isinstance(tp[k], (int, float))]
        if isinstance(tp, (list, tuple)):
            return [float(x) for x in tp if isinstance(x, (int, float))]
        return []

    def _are_conjunctive_clones(ha: Dict[str, Any], hb: Dict[str, Any]) -> bool:
        phi_a, phi_b = _extract_hyp_vec(ha), _extract_hyp_vec(hb)
        if not phi_a or len(phi_a) != len(phi_b):
            return False
        linf_phi = max(abs(a - b) for a, b in zip(phi_a, phi_b))
        if linf_phi > 1e-3:
            return False
        ast_a, ast_b = _extract_hyp_ast(ha), _extract_hyp_ast(hb)
        ast_match = False
        if ast_a and ast_b:
            inter = len(ast_a & ast_b)
            uni = max(1, len(ast_a | ast_b))
            ast_match = (float(inter) / float(uni)) >= 0.8
        par_a, par_b = _extract_hyp_params(ha), _extract_hyp_params(hb)
        par_match = False
        if par_a and len(par_a) == len(par_b):
            par_match = max(abs(a - b) for a, b in zip(par_a, par_b)) <= 1e-4
        return bool(ast_match or par_match)

    resolved_loc_fam: Dict[str, str] = {}
    resolved_glob_fam: Dict[str, str] = {}
    for idx_h, h in enumerate(hypotheses):
        hid = str(h["id"])
        floc = str(h.get("local_family", h.get("global_family", hid)))
        fglob = str(h.get("global_family", floc))
        for prev_idx in range(idx_h):
            prev_h = hypotheses[prev_idx]
            prev_id = str(prev_h["id"])
            if _are_conjunctive_clones(h, prev_h):
                floc = resolved_loc_fam[prev_id]
                fglob = resolved_glob_fam[prev_id]
                break
        resolved_loc_fam[hid] = floc
        resolved_glob_fam[hid] = fglob

    loc_groups: Dict[str, List[str]] = {}
    for h in hypotheses:
        hid = str(h["id"])
        floc = resolved_loc_fam[hid]
        loc_groups.setdefault(floc, []).append(hid)

    q_tilde_map: Dict[str, float] = {}
    for floc, hids in loc_groups.items():
        loc_sum = sum(q_raw_map[k] for k in hids)
        scale_loc = min(1.0, c_loc / loc_sum) if loc_sum > 0.0 else 1.0
        for k in hids:
            q_tilde_map[k] = q_raw_map[k] * scale_loc

    # Step 3: Provenance contributor shares alpha_ih (Eq. 18) & u_ih = alpha_ih * q_tilde_h
    u_ih_map: Dict[Tuple[str, str], float] = {}
    alpha_map: Dict[Tuple[str, str], float] = {}
    traj_domain: Dict[str, str] = {}
    traj_group: Dict[str, str] = {}

    for h in hypotheses:
        hid = str(h["id"])
        dom = str(h.get("domain", "default"))
        grp = str(h.get("memory_group", f"grp_{hid}"))
        lead_pool = [str(t) for t in h.get("lead_trajectories", []) if str(t).strip()]
        prod_pool = [
            str(t)
            for t in h.get("producer_trajectories", [])
            if str(t).strip() and t not in lead_pool
        ]
        # Note: `ancestry_only_trajectories` intentionally receive 0 credit (Eq. 18)
        for t in lead_pool:
            alpha = gamma_coord / float(len(lead_pool))
            alpha_map[(t, hid)] = alpha
            u_ih_map[(t, hid)] = alpha * q_tilde_map[hid]
            traj_domain.setdefault(t, dom)
            traj_group.setdefault(t, grp)
        for t in prod_pool:
            alpha = (1.0 - gamma_coord) / float(len(prod_pool))
            alpha_map[(t, hid)] = alpha
            u_ih_map[(t, hid)] = alpha * q_tilde_map[hid]
            traj_domain.setdefault(t, dom)
            traj_group.setdefault(t, grp)

    # Step 4: Global scientific-family cap F_glob (Eq. 20)
    glob_groups: Dict[str, List[str]] = {}
    for h in hypotheses:
        hid = str(h["id"])
        fglob = resolved_glob_fam[hid]
        glob_groups.setdefault(fglob, []).append(hid)

    b_ih_map: Dict[Tuple[str, str], float] = {}
    family_totals: Dict[str, float] = {}
    for fglob, hids in glob_groups.items():
        u_f = sum(
            u_val
            for (t_id, h_id), u_val in u_ih_map.items()
            if h_id in hids
        )
        d_f = min(1.0, c_glob / u_f) if u_f > 0.0 else 1.0
        fam_sum = 0.0
        for (t_id, h_id), u_val in u_ih_map.items():
            if h_id in hids:
                b_val = d_f * u_val
                b_ih_map[(t_id, h_id)] = b_val
                fam_sum += b_val
        family_totals[fglob] = round(fam_sum, 6)

    # Step 5: Trajectory weight w_i = min(W_max, sum_h b_ih) (Eq. 3)
    all_trajs = sorted({t_id for (t_id, _) in b_ih_map.keys()})
    w_map: Dict[str, float] = {}
    for t_id in all_trajs:
        tot_b = sum(b_val for (tid, _), b_val in b_ih_map.items() if tid == t_id)
        w_map[t_id] = min(w_max, tot_b)

    # Step 6: Objective balancing omega_i across domains & shared-memory groups (Eq. 21)
    active_trajs = [t_id for t_id, w in w_map.items() if w > 0.0]
    dom_groups: Dict[str, Set[str]] = {}
    grp_sum_w: Dict[Tuple[str, str], float] = {}
    for t_id in active_trajs:
        d = traj_domain[t_id]
        g = traj_group[t_id]
        dom_groups.setdefault(d, set()).add(g)
        grp_sum_w[(d, g)] = grp_sum_w.get((d, g), 0.0) + w_map[t_id]

    n_domains = max(1, len(dom_groups))
    omega_map: Dict[str, float] = {}
    for t_id in active_trajs:
        d = traj_domain[t_id]
        g = traj_group[t_id]
        eta_d = 1.0 / float(n_domains)
        denom = grp_sum_w.get((d, g), 0.0)
        n_g = max(1, len(dom_groups.get(d, {g})))
        omega_map[t_id] = (eta_d / float(n_g)) * (w_map[t_id] / denom) if denom > 0 else 0.0

    # Verify Proposition 1 (Pre-normalization credit conservation, p. 30)
    prop1_ok = True
    for h in hypotheses:
        hid = str(h["id"])
        sum_b_h = sum(b_val for (_, h_id), b_val in b_ih_map.items() if h_id == hid)
        if sum_b_h > q_tilde_map[hid] + 1e-9:
            prop1_ok = False
    for fglob, f_tot in family_totals.items():
        if f_tot > c_glob + 1e-9:
            prop1_ok = False
    for t_id, w_val in w_map.items():
        if w_val < -1e-9 or w_val > w_max + 1e-9:
            prop1_ok = False

    return {
        "hypothesis_weights": {
            k: {
                "s_h": round(s_map[k], 6),
                "r_h": round(r_map[k], 6),
                "q_raw": round(q_raw_map[k], 6),
                "q_tilde": round(q_tilde_map[k], 6),
            }
            for k in s_map
        },
        "trajectory_weights": {k: round(v, 6) for k, v in w_map.items()},
        "balanced_omega": {k: round(v, 6) for k, v in omega_map.items()},
        "family_totals": family_totals,
        "conservation_verified": prop1_ok,
    }


def export_masked_sft_dataset(
    tree: DiscoveryTree,
    problem: Optional[Problem] = None,
    c_it: float = 0.5,
) -> Dict[str, Any]:
    """
    Selective Loss-Masked Trajectory Exporter (DiscoveryRSI Sec. 3.3 Eq. 4 & App. C.2 Eq. 24):
    Preserves the ENTIRE search tree (including failed branches, tool errors, and
    dead ends) inside the conditioning context window so the model sees the full
    error landscape, while setting `loss_mask = 1` (`credit = c_it = 0.5`) STRICTLY
    on verified above-baseline steps that contributed to the winning path/crossover.
    All failed attempts, dead ends, and non-contributing branches receive `loss_mask = 0`.
    """
    prob = problem or Problem()
    # Identify winning node and its contributing ancestor/crossover chain
    valid_nodes = [
        n
        for nid, n in tree.nodes.items()
        if nid != tree.root_id and prob.is_success(n) and prob.score(n) > tree.baseline_score
    ]
    supported_ids: Set[str] = set()
    if valid_nodes:
        champion = max(valid_nodes, key=lambda n: prob.score(n))
        queue = [champion.id]
        while queue:
            curr_id = queue.pop(0)
            if curr_id in supported_ids or curr_id == tree.root_id:
                continue
            curr_node = tree.nodes.get(curr_id)
            if curr_node is None:
                continue
            if prob.is_success(curr_node) and prob.score(curr_node) > tree.baseline_score:
                supported_ids.add(curr_id)
            if curr_node.parent_id:
                queue.append(curr_node.parent_id)
            extra_parents = curr_node.meta.get("crossover_parents", [])
            if isinstance(extra_parents, (list, tuple)):
                for ep in extra_parents:
                    if str(ep) in tree.nodes:
                        queue.append(str(ep))

    ordered_nodes = sorted(
        tree.nodes.values(),
        key=lambda n: (n.attempt, n.branch if n.branch is not None else -1, n.id),
    )
    sequence_records: List[Dict[str, Any]] = []
    supervised_steps = 0
    zero_loss_context_steps = 0

    for node in ordered_nodes:
        is_supported = node.id in supported_ids
        token_credit = float(c_it) if is_supported else 0.0
        loss_mask = 1 if is_supported else 0
        if is_supported:
            supervised_steps += 1
        else:
            zero_loss_context_steps += 1
        sequence_records.append(
            {
                "node_id": node.id,
                "parent_id": node.parent_id,
                "branch": node.branch,
                "score": prob.score(node),
                "fail_class": prob.class_of(node),
                "in_context": True,
                "loss_mask": loss_mask,
                "token_credit": token_credit,
            }
        )

    total_steps = max(1, len(sequence_records))
    M_i = sum(r["token_credit"] for r in sequence_records)
    return {
        "task": tree.task,
        "total_context_steps": len(sequence_records),
        "supervised_steps": supervised_steps,
        "zero_loss_context_steps": zero_loss_context_steps,
        "supervised_fraction": round(supervised_steps / float(total_steps), 4),
        "supervised_mass_M": round(M_i, 4),
        "supported_node_ids": sorted(supported_ids),
        "sequence": sequence_records,
    }


def accept_joint_2x2(
    scores_2x2: Dict[Tuple[str, str], float],
    incumbent_key: Tuple[str, str] = ("theta_0", "psi_0"),
    min_gain_tol: float = 0.0,
    novelty_scores: Optional[Dict[Tuple[str, str], float]] = None,
    min_novelty_floor: Optional[float] = None,
) -> Dict[str, Any]:
    """
    2x2 Joint Model x Harness Acceptance Gate (DiscoveryRSI Sec. 3.5 Eq. 6 & Alg. 1 line 12):
    Evaluates `{theta_k, theta_k+} x {psi_k, psi_k+}` on `Q_dev` separately and jointly,
    detecting negative coupling between model and harness updates, and enforcing an
    optional `min_novelty_floor` guard to prevent the Figure 6b 'Cautious A-Student'
    pathology (where overall rubric score rises while Novelty/Importance drops).
    """
    inc_score = float(scores_2x2.get(incumbent_key, -float("inf")))
    t0, p0 = incumbent_key
    # Identify candidate keys if present
    t_plus = next((t for (t, _) in scores_2x2.keys() if t != t0), t0)
    p_plus = next((p for (_, p) in scores_2x2.keys() if p != p0), p0)

    s_00 = float(scores_2x2.get((t0, p0), inc_score))
    s_10 = float(scores_2x2.get((t_plus, p0), s_00))
    s_01 = float(scores_2x2.get((t0, p_plus), s_00))
    s_11 = float(scores_2x2.get((t_plus, p_plus), s_00))

    delta_model_only = s_10 - s_00
    delta_harness_only = s_01 - s_00
    delta_joint = s_11 - s_00
    interaction_synergy = delta_joint - (delta_model_only + delta_harness_only)

    eligible: List[Tuple[float, Tuple[str, str]]] = []
    rejected_by_novelty: List[Tuple[str, str]] = []
    for pair, val in scores_2x2.items():
        if novelty_scores is not None and min_novelty_floor is not None:
            nov = float(novelty_scores.get(pair, min_novelty_floor))
            if pair != incumbent_key and nov < min_novelty_floor - 1e-12:
                rejected_by_novelty.append(pair)
                continue
        eligible.append((float(val), pair))

    eligible.sort(key=lambda item: (item[0], item[1] == incumbent_key), reverse=True)
    best_score, best_pair = eligible[0] if eligible else (inc_score, incumbent_key)
    if best_score < inc_score + min_gain_tol:
        accepted_pair = incumbent_key
        accepted_score = inc_score
    else:
        accepted_pair = best_pair
        accepted_score = best_score

    return {
        "accepted_pair": accepted_pair,
        "accepted_score": round(accepted_score, 6),
        "incumbent_score": round(inc_score, 6),
        "improved": accepted_pair != incumbent_key,
        "model_updated": accepted_pair[0] != t0,
        "harness_updated": accepted_pair[1] != p0,
        "interaction_synergy": round(interaction_synergy, 6),
        "has_negative_interference": bool(interaction_synergy < -1e-6),
        "rejected_by_novelty": rejected_by_novelty,
    }


def export_dag_dpo_pairs(
    tree: DiscoveryTree,
    problem: Optional[Problem] = None,
    min_score_gap: float = 1.0,
) -> Dict[str, Any]:
    """
    Lean-DAG-RSI v4 Prefix-Aligned Contrastive DAG-DPO / GRPO Fork Extractor:
    Finds every parent node `u` that branched into both a winning/breakthrough child `v_pos`
    and a rejected/trap/clone child `v_neg`, creating prefix-aligned pairs (u, v_pos, v_neg)
    so training actively pushes down symmetric traps, needle spikes, and clones.
    """
    prob = problem or Problem()
    baseline = tree.baseline_score
    children_by_parent: Dict[str, List[Node]] = {}
    for n in tree.nodes.values():
        if n.parent_id is not None:
            children_by_parent.setdefault(n.parent_id, []).append(n)

    pairs: List[Dict[str, Any]] = []
    for pid, kids in children_by_parent.items():
        if len(kids) < 2:
            continue
        pos_kids = [
            k for k in kids
            if prob.is_success(k) and prob.score(k) > baseline
        ]
        neg_kids = [
            k for k in kids
            if not prob.is_success(k) or prob.score(k) <= baseline
            or (isinstance(k.meta, dict) and k.meta.get("is_sharp_spike") is True)
        ]
        for vp in pos_kids:
            for vn in neg_kids:
                gap = prob.score(vp) - prob.score(vn)
                if gap >= min_score_gap:
                    pairs.append(
                        {
                            "prefix_parent_id": pid,
                            "chosen_id": vp.id,
                            "rejected_id": vn.id,
                            "chosen_score": round(prob.score(vp), 6),
                            "rejected_score": round(prob.score(vn), 6),
                            "score_gap": round(gap, 6),
                            "rejected_reason": (
                                "sharp_spike"
                                if (isinstance(vn.meta, dict) and vn.meta.get("is_sharp_spike"))
                                else prob.class_of(vn)
                            ),
                        }
                    )
    pairs.sort(key=lambda item: item["score_gap"], reverse=True)
    return {
        "task": tree.task,
        "pair_count": len(pairs),
        "dpo_pairs": pairs,
    }


def export_lean4_certificate(
    theorem_name: str,
    points_num_den: Sequence[Tuple[int, int]],
    scale_denom: int,
    bound_num: int,
    bound_den: int,
) -> Dict[str, Any]:
    """
    Lean-DAG-RSI v4 Two-Layer Lean 4 Formal Rational Certificate Generator:
    Generates:
      1. `Defs.lean`: static formal specification of exact rational triangle twice-area
         and Heilbronn minimum area in Lean 4 without any `Float` or `sorryAx`.
      2. `Cert_Run.lean`: machine-checkable theorem `theorem <theorem_name> : ... := by native_decide`.
    Also verifies the exact integer determinant inequality in Python so the certificate
    is guaranteed valid before invoking `lean`.
    """
    n_pts = len(points_num_den)
    all_in_unit_triangle = bool(
        scale_denom > 0
        and n_pts >= 3
        and all(0 <= x and 0 <= y and x + y <= scale_denom for x, y in points_num_den)
    )
    min_num: Optional[int] = None
    for i in range(n_pts):
        xi, yi = points_num_den[i]
        for j in range(i + 1, n_pts):
            xj, yj = points_num_den[j]
            for k in range(j + 1, n_pts):
                xk, yk = points_num_den[k]
                det = abs(xi * (yj - yk) + xj * (yk - yi) + xk * (yi - yj))
                if min_num is None or det < min_num:
                    min_num = det
    actual_num = min_num or 0
    actual_den = scale_denom ** 2
    lhs = actual_num * bound_den
    rhs = bound_num * actual_den
    verified_in_exact_int = bool(all_in_unit_triangle and lhs >= rhs)

    defs_lean = (
        "-- Lean-DAG-RSI v4 Static Formal Specification (Zero sorryAx, Exact Int/Rat)\n"
        "namespace LeanDAGCert\n\n"
        "def absInt (x : Int) : Int := if x < 0 then -x else x\n\n"
        "def unitTriangleNormAreaScaled (p1 p2 p3 : Int × Int) : Int :=\n"
        "  absInt (p1.1 * (p2.2 - p3.2) + p2.1 * (p3.2 - p1.2) + p3.1 * (p1.2 - p2.2))\n\n"
        "def inUnitTriangleScaled (scale : Int) (p : Int × Int) : Bool :=\n"
        "  decide (0 <= p.1 ∧ 0 <= p.2 ∧ p.1 + p.2 <= scale)\n\n"
        "def allInUnitTriangleScaled (scale : Int) (pts : List (Int × Int)) : Bool :=\n"
        "  pts.all (inUnitTriangleScaled scale)\n\n"
        "def pairWithThird (p1 p2 : Int × Int) (rest : List (Int × Int)) (boundNum boundDen scaleSq : Int) : Bool :=\n"
        "  match rest with\n"
        "  | [] => true\n"
        "  | p3 :: tl =>\n"
        "      decide (unitTriangleNormAreaScaled p1 p2 p3 * boundDen >= boundNum * scaleSq) &&\n"
        "      pairWithThird p1 p2 tl boundNum boundDen scaleSq\n\n"
        "def firstWithPairs (p1 : Int × Int) (rest : List (Int × Int)) (boundNum boundDen scaleSq : Int) : Bool :=\n"
        "  match rest with\n"
        "  | [] => true\n"
        "  | p2 :: tl =>\n"
        "      pairWithThird p1 p2 tl boundNum boundDen scaleSq &&\n"
        "      firstWithPairs p1 tl boundNum boundDen scaleSq\n\n"
        "def allTriplesMeetBound (pts : List (Int × Int)) (scale boundNum boundDen : Int) : Bool :=\n"
        "  let scaleSq := scale * scale\n"
        "  let rec go : List (Int × Int) -> Bool\n"
        "    | [] => true\n"
        "    | p1 :: tl => firstWithPairs p1 tl boundNum boundDen scaleSq && go tl\n"
        "  go pts\n\n"
        "def heilbronnCertificateValid (pts : List (Int × Int)) (nExpected : Nat) (scale boundNum boundDen : Int) : Bool :=\n"
        "  decide (pts.length == nExpected) &&\n"
        "  allInUnitTriangleScaled scale pts &&\n"
        "  allTriplesMeetBound pts scale boundNum boundDen\n\n"
        "end LeanDAGCert\n"
    )
    pts_Initializer = ", ".join(f"({x}, {y})" for x, y in points_num_den)
    cert_lean = (
        "import LeanDAGCert.Defs\n"
        "open LeanDAGCert\n\n"
        f"def pts_{theorem_name} : List (Int × Int) := [{pts_Initializer}]\n\n"
        f"-- Certifies all {n_pts} points lie in the scaled unit triangle and every triple satisfies\n"
        f"-- Scale^2 * Delta_n >= {actual_num} (i.e. Delta_n >= {bound_num} / {bound_den})\n"
        f"theorem {theorem_name}_valid :\n"
        f"    heilbronnCertificateValid pts_{theorem_name} {n_pts} {scale_denom} {bound_num} {bound_den} = true := by\n"
        "  native_decide\n"
    )
    return {
        "theorem_name": theorem_name,
        "n_points": n_pts,
        "all_in_unit_triangle": all_in_unit_triangle,
        "verified_exact_int": verified_in_exact_int,
        "min_det_scaled": actual_num,
        "defs_lean_code": defs_lean,
        "cert_lean_code": cert_lean,
        "has_sorry": ("sorry" in cert_lean),
    }

# ---------------------------------------------------------------------------
# 18. SLEEP-DAG-RSI v5, v6, v7 & v8 Parametric Continual Learning Exports
# ---------------------------------------------------------------------------
try:
    if __package__:
        from .sleep_dag_rsi import (  # type: ignore
        AstPolicySafetyGate,  # noqa: F401
        CounterfactualDreamingEngine,  # noqa: F401
        DAGKnowledgeSeedingConsolidator,  # noqa: F401
        DeltaRuleFastMemory,  # noqa: F401
        ExpandableMoEMLP,  # noqa: F401
        ExpertFingerprintMeta,  # noqa: F401
        FeedbackConditionedSelfTeacher,  # noqa: F401
        LibraryPrimitive,  # noqa: F401
        LoRALinearWrapper,  # noqa: F401
        LowRankExpert,  # noqa: F401
        NeuroSymbolicDistiller,  # noqa: F401
        SleepDAGConfig,  # noqa: F401
        SleepDAGRSIOrchestrator,  # noqa: F401
        SleepLanguageModel,  # noqa: F401
        SymbolicLibrary,  # noqa: F401
        UniversalNeuralSleepAdapter,  # noqa: F401
        attach_sleep_dag_adapters,  # noqa: F401
        compute_r_abs,  # noqa: F401
        compute_r_sem_numpy,  # noqa: F401
        cross_entropy_loss_and_grad,  # noqa: F401
        generalized_jsd_loss_and_grad,  # noqa: F401
        levenshtein_distance,  # noqa: F401
        numpy_lasso_coordinate_descent,  # noqa: F401
        softmax_np,  # noqa: F401
        )
    else:
        from sleep_dag_rsi import (  # type: ignore
        AstPolicySafetyGate,  # noqa: F401
        CounterfactualDreamingEngine,  # noqa: F401
        DAGKnowledgeSeedingConsolidator,  # noqa: F401
        DeltaRuleFastMemory,  # noqa: F401
        ExpandableMoEMLP,  # noqa: F401
        ExpertFingerprintMeta,  # noqa: F401
        FeedbackConditionedSelfTeacher,  # noqa: F401
        LibraryPrimitive,  # noqa: F401
        LoRALinearWrapper,  # noqa: F401
        LowRankExpert,  # noqa: F401
        NeuroSymbolicDistiller,  # noqa: F401
        SleepDAGConfig,  # noqa: F401
        SleepDAGRSIOrchestrator,  # noqa: F401
        SleepLanguageModel,  # noqa: F401
        SymbolicLibrary,  # noqa: F401
        UniversalNeuralSleepAdapter,  # noqa: F401
        attach_sleep_dag_adapters,  # noqa: F401
        compute_r_abs,  # noqa: F401
        compute_r_sem_numpy,  # noqa: F401
        cross_entropy_loss_and_grad,  # noqa: F401
        generalized_jsd_loss_and_grad,  # noqa: F401
        levenshtein_distance,  # noqa: F401
        numpy_lasso_coordinate_descent,  # noqa: F401
        softmax_np,  # noqa: F401
        )
except ImportError:
    pass

__all__ = [
    "Problem",
    "Node",
    "GridPlan",
    "GridPlanningContext",
    "BranchTrajectory",
    "DiscoveryTree",
    "default_pool_dir",
    "save_tree",
    "load_pool",
    "compute_tukey_cap",
    "compute_counterfactual_step",
    "compute_error_fingerprint",
    "BackwardSubGoalDecomposer",
    "decompose_dead_buckets",
    "MutableSkillState",
    "SentinelSlice",
    "WaldMicroSentinel",
    "prune_epistatic_gauss_newton",
    "compute_spectral_diagnostics",
    "FrameTransform",
    "EigenRotationTransform",
    "KktSlackTransform",
    "DyadicHomotopyTransform",
    "OrientationFlipTransform",
    "SpectralMetaAtlas",
    "SpectralFrameLifter",
    "compute_hyper_crossover",
    "predict_bucket_jepa",
    "AstCodeSplicer",
    "ActiveBoundarySynthesizer",
    "World",
    "LeanDAGWorld",
    "reconstruct_trajectories",
    "Policy",
    "DynamicPortfolio",
    "OptimalPolicy",
    "compute_max_tilted_objective",
    "LeanDAGPolicy",
    "LeanDAGPortfolio",
    "DeepestFirst",
    "WidestFirst",
    "POLICY_KINDS",
    "build_policy",
    "policy_spec",
    "replay",
    "replay_over_history",
    "select_policy",
    "sweep_beta",
    "pareto_sweep",
    "evaluate_flat_plateau",
    "prune_tunable_params",
    "profile_callable_lines",
    "ideate_over_history",
    "validate_hypothesis_contract",
    "diagnose_harness_failures",
    "compute_provenance_credit",
    "export_masked_sft_dataset",
    "accept_joint_2x2",
    "export_dag_dpo_pairs",
    "export_lean4_certificate",
]
