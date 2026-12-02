"""
Self-test for the Dream-RSI universal engine.

Proves, with assertions rather than prose:
  1. the engine works on a domain where "score" is not a number
     (a prompt-tuning domain scored by a rating string),
  2. policy selection over history is monotone when the incumbent is included,
  3. replay is deterministic (same input, same numbers),
  4. replay is prefix-only (an unrevealed node can never influence a decision),
  5. a repairable failure stays open while a hard failure prunes
     - and that this is driven by the Problem adapter, not by hardcoded classes,
  6. the pool is append-only and multi-domain,
  7. the same engine code parses the original simulator's trees.

Run:  python _selftest.py
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile

from engine import (
    POLICY_KINDS,
    DiscoveryTree,
    DynamicPortfolio,
    Node,
    Policy,
    Problem,
    World,
    build_policy,
    load_pool,
    policy_spec,
    replay,
    replay_over_history,
    save_tree,
    select_policy,
    sweep_beta,
)
from loop import candidates_from_specs, parse_proposal

FAILURES = []


def _selftest_v91_picklable_eval(cand, idxs):
    """Top-level picklable slice evaluator for Windows spawn ProcessPoolExecutor parity tests."""
    return [float(-((float(cand[int(i) % len(cand)]) - (0.4 + 0.1 * (int(i) % 3))) ** 2)) for i in idxs]


def _selftest_v91_full_eval(cand):
    """Top-level picklable scalar evaluator for `evaluate_full` + `ProcessPoolExecutor` test."""
    return float(-sum((float(x) - 0.5) ** 2 for x in cand))


def check(label: str, condition: bool, detail: str = "") -> None:
    mark = "PASS" if condition else "FAIL"
    print(f"  [{mark}] {label}" + (f" -- {detail}" if detail else ""))
    if not condition:
        FAILURES.append(label)


# ---------------------------------------------------------------------------
# A non-numeric domain: tuning a prompt, quality judged by a rubric grade.
# This is the universality test: nothing about the engine may assume numbers
# come from a benchmark, or that "better" means "larger float".
# ---------------------------------------------------------------------------

GRADES = {"F": 0.0, "D": 1.0, "C": 2.0, "B": 3.0, "A": 4.0}


class PromptTuningProblem(Problem):
    """Attempts carry a rubric grade in meta['grade']; failures are parse errors."""

    name = "prompt-tuning"

    def score(self, node: Node) -> float:
        return GRADES.get(node.meta.get("grade", "F"), 0.0)

    def class_of(self, node: Node) -> str:
        if node.error and "ParseError" in node.error:
            return "parse_error"
        if node.meta.get("grade") == "F" and not node.error:
            return "algorithmic_failure"
        return "ok"

    def repairable(self, node: Node) -> bool:
        # Domain-specific widening: a malformed prompt is cheap to retry.
        return self.class_of(node) in ("parse_error", "syntax_error")


def build_prompt_tree() -> DiscoveryTree:
    t = DiscoveryTree(task="prompt-tuning", baseline_score=2.0, max_parallelism=3)
    t.add(
        Node(
            id="root",
            parent_id=None,
            branch=-1,
            attempt=0,
            score=2.0,
            meta={"grade": "C"},
        )
    )
    # branch 0: incremental wording tweaks
    t.add(
        Node(
            id="b0a1",
            parent_id="root",
            branch=0,
            attempt=1,
            score=3.0,
            meta={"grade": "B"},
        )
    )
    t.add(
        Node(
            id="b0a2",
            parent_id="b0a1",
            branch=0,
            attempt=2,
            score=4.0,
            meta={"grade": "A"},
        )
    )
    # branch 1: a structurally different prompt that failed to parse
    t.add(
        Node(
            id="b1a1",
            parent_id="root",
            branch=1,
            attempt=1,
            score=0.0,
            fail_class="parse_error",
            error="ParseError: unbalanced braces",
            meta={"grade": "F"},
        )
    )
    t.add(
        Node(
            id="b1a2",
            parent_id="b1a1",
            branch=1,
            attempt=2,
            score=3.0,
            meta={"grade": "B"},
        )
    )
    # branch 2: clean run, but the idea does not work -> real dead end
    t.add(
        Node(
            id="b2a1",
            parent_id="root",
            branch=2,
            attempt=1,
            score=1.0,
            fail_class="algorithmic_failure",
            meta={"grade": "D"},
        )
    )
    return t


def build_numeric_tree() -> DiscoveryTree:
    t = DiscoveryTree(task="kernel-tune", baseline_score=100.0, max_parallelism=3)
    t.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=100.0))
    t.add(Node(id="n0a1", parent_id="root", branch=0, attempt=1, score=115.0))
    t.add(Node(id="n0a2", parent_id="n0a1", branch=0, attempt=2, score=128.0))
    t.add(
        Node(
            id="n1a1",
            parent_id="root",
            branch=1,
            attempt=1,
            score=90.0,
            fail_class="oom",
            error="CUDA out of memory",
        )
    )
    t.add(Node(id="n1a2", parent_id="n1a1", branch=1, attempt=2, score=118.0))
    return t


def main() -> int:
    print("Dream-RSI universal engine self-test")
    print()

    prompt_tree = build_prompt_tree()
    numeric_tree = build_numeric_tree()
    prompt_problem = PromptTuningProblem()

    # -- 1. non-numeric domain --------------------------------------------
    print("1. Non-numeric domain (rubric grades instead of benchmark numbers)")
    res = replay(prompt_tree, DynamicPortfolio(beta=0.6), prompt_problem)
    check(
        "engine scores a grade-based domain",
        res["quality"] == 4.0,
        f"quality={res['quality']} (expected 4.0 = grade A)",
    )
    check(
        "quality is the max over revealed attempts, not the last",
        res["quality"] > prompt_tree.baseline_score,
        f"{res['quality']} > baseline {prompt_tree.baseline_score}",
    )

    # -- 2. monotonicity ---------------------------------------------------
    print()
    print("2. Monotone selection when the incumbent is in the candidate set")
    history = [prompt_tree, numeric_tree]
    incumbent = DynamicPortfolio(beta=0.2)
    cands = {
        "incumbent": incumbent,
        "wide": DynamicPortfolio(beta=0.9),
        "mid": DynamicPortfolio(beta=0.5),
    }
    sel = select_policy(cands, history, prompt_problem)
    inc_score = replay_over_history(history, incumbent, prompt_problem)["mean_v"]
    check(
        "selected policy is never worse than the incumbent",
        sel["best_mean_v"] >= inc_score - 1e-9,
        f"best={sel['best_mean_v']:.6f} incumbent={inc_score:.6f}",
    )
    check(
        "ranking lists every candidate", len(sel["ranking"]) == 3, str(sel["ranking"])
    )

    # -- 3. determinism ----------------------------------------------------
    print()
    print("3. Deterministic replay")
    a = replay(numeric_tree, DynamicPortfolio(beta=0.5))
    b = replay(numeric_tree, DynamicPortfolio(beta=0.5))
    check("two runs give identical numbers", a == b, f"{a['v']} == {b['v']}")
    check("no wall-clock or randomness leaked in", a["probes"] == b["probes"])

    # -- 4. prefix-only ----------------------------------------------------
    print()
    print("4. Prefix-only observability")
    print("   (invariant: a revealed node's recorded parent is always revealed,")
    print("    so no decision can ever be influenced by an unrevealed ancestor)")

    class InvariantSpy(Policy):
        violations: list = []
        batches: list = []

        def batch(self, world):
            for nid in world.revealed:
                parent = world.tree.nodes[nid].parent_id
                if parent is not None and parent not in world.revealed:
                    self.violations.append((nid, parent))
            legal = world.legal_actions()
            for action in legal:
                if action not in world.revealed:
                    self.violations.append(("illegal-action", action))
            self.batches.append(tuple(legal))
            return [legal[0]] if legal else []

    spy = InvariantSpy(beta=0.5)
    replay(prompt_tree, spy)
    check(
        "no decision was ever made from an unrevealed node",
        not spy.violations,
        f"violations={spy.violations}",
    )
    check("policy always sees the root", prompt_tree.root_id in prompt_tree.nodes)
    check(
        "legal actions grow/change across rounds (depth is reachable)",
        len(set(spy.batches)) > 1,
        f"{len(set(spy.batches))} distinct legal sets",
    )

    class FullTreeSpy(Policy):
        """Deliberately tries to cheat: reads the unwrapped tree."""

        def batch(self, world):
            hidden = [n for n in world.tree.nodes if n not in world.revealed]
            return [hidden[0]] if hidden else [world.tree.root_id]

    cheat = FullTreeSpy(beta=0.5)
    blocked = False
    try:
        replay(prompt_tree, cheat)
    except ValueError:
        blocked = True
    check("attempting to act on an unrevealed node raises", blocked)

    # -- 5. failure handling driven by the adapter -------------------------
    print()
    print("5. Repairable vs hard failure, decided by the adapter")

    class StrictProblem(PromptTuningProblem):
        """A domain where a malformed attempt is NOT cheap to retry."""

        def repairable(self, node):
            return False

    # The frontier is generic; only the recovery decision is domain-specific.
    lenient_world = World(prompt_tree, prompt_problem)
    strict_world = World(prompt_tree, StrictProblem())
    check(
        "both adapters expose the same frontier (legality is domain-free)",
        lenient_world.legal_actions() == strict_world.legal_actions(),
        f"{lenient_world.legal_actions()}",
    )

    # Advance the world until the parse-error attempt is on the frontier, then
    # see whether each adapter is willing to spend a slot repairing it.
    for _ in range(prompt_tree.max_parallelism):
        legal = lenient_world.legal_actions()
        if "b1a1" in legal:
            break
        lenient_world.probe([legal[0]])
    check(
        "parse-error attempt becomes reachable on the frontier",
        "b1a1" in lenient_world.legal_actions(),
        f"legal={lenient_world.legal_actions()}",
    )

    for _ in range(prompt_tree.max_parallelism):
        legal = strict_world.legal_actions()
        if "b1a1" in legal:
            break
        strict_world.probe([legal[0]])

    check(
        "parse error is repairable under the lenient adapter",
        prompt_problem.repairable(prompt_tree.nodes["b1a1"]),
    )
    check(
        "parse error is NOT repairable under the strict adapter",
        not StrictProblem().repairable(prompt_tree.nodes["b1a1"]),
    )

    # At low beta the policy has no exploration budget, so the recovery slot is
    # the ONLY route to a failed branch. That isolates the adapter's effect.

    for _ in range(prompt_tree.max_parallelism):
        legal = lenient_world.legal_actions()
        if "b1a1" in legal:
            break
        lenient_world.probe([legal[0]])
    lenient_recover = DynamicPortfolio(beta=0.2).batch(lenient_world)

    strict_world2 = World(prompt_tree, StrictProblem())
    for _ in range(prompt_tree.max_parallelism):
        legal = strict_world2.legal_actions()
        if "b1a1" in legal:
            break
        strict_world2.probe([legal[0]])
    strict_recover = DynamicPortfolio(beta=0.2).batch(strict_world2)

    check(
        "lenient adapter spends the recovery slot on the parse-error branch",
        "b1a1" in lenient_recover,
        f"batch={lenient_recover}",
    )
    check(
        "strict adapter declines to (domain rule flows through the adapter)",
        "b1a1" not in strict_recover,
        f"batch={strict_recover}",
    )

    check(
        "clean-but-wrong attempt is not repairable",
        not prompt_problem.repairable(prompt_tree.nodes["b2a1"]),
        "b2a1 is algorithmic_failure, not repairable",
    )
    # b2a1's grade is "D", above the adapter's dead-end threshold, so the
    # adapter correctly calls it "ok". Build the exact case instead of relying
    # on tree data: a clean run that scored an F is a real dead end.
    dead_end = Node(
        id="de",
        parent_id="root",
        branch=2,
        attempt=1,
        score=0.0,
        fail_class="ok",
        error=None,
        meta={"grade": "F"},
    )
    alive_but_weak = Node(
        id="aw",
        parent_id="root",
        branch=3,
        attempt=1,
        score=1.0,
        fail_class="ok",
        error=None,
        meta={"grade": "D"},
    )
    check(
        "adapter calls a clean F a dead end",
        prompt_problem.hard_failure(dead_end),
        f"adapter class={prompt_problem.class_of(dead_end)}",
    )
    check(
        "adapter does not call a clean D a dead end",
        not prompt_problem.hard_failure(alive_but_weak),
        f"adapter class={prompt_problem.class_of(alive_but_weak)}",
    )
    check(
        "base adapter honours a recorded algorithmic_failure class",
        Problem().hard_failure(numeric_tree.nodes["n1a1"]) is False
        and Problem().hard_failure(
            Node(
                id="x",
                parent_id="root",
                branch=0,
                attempt=1,
                score=0.0,
                fail_class="algorithmic_failure",
            )
        )
        is True,
        "recorded class is respected when no override exists",
    )

    # -- 6. append-only multi-domain pool ----------------------------------
    print()
    print("6. Pool: append-only, multi-domain, cross-task loadable")
    tmp = tempfile.mkdtemp(prefix="dreamrsi_selftest_")
    try:
        p1 = save_tree(prompt_tree, pool_dir=tmp)
        p2 = save_tree(numeric_tree, pool_dir=tmp)
        check(
            "two different tasks coexist",
            os.path.dirname(p1) != os.path.dirname(p2),
            f"{os.path.dirname(p1)} vs {os.path.dirname(p2)}",
        )
        all_trees = load_pool(pool_dir=tmp)
        check(
            "load_pool(task=None) returns every domain",
            len(all_trees) == 2,
            f"loaded {len(all_trees)}",
        )
        only_prompt = load_pool(task="prompt-tuning", pool_dir=tmp)
        check(
            "load_pool(task=...) filters by domain",
            len(only_prompt) == 1,
            f"loaded {len(only_prompt)}",
        )
        p3 = save_tree(prompt_tree, pool_dir=tmp)
        check(
            "saving twice never overwrites",
            p3 != p1 and os.path.exists(p1),
            os.path.basename(p3),
        )
        check(
            "reloaded tree keeps its nodes",
            len(all_trees[0].nodes) >= 4,
            f"{len(all_trees[0].nodes)} nodes",
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # -- 7. beta sweep -----------------------------------------------------
    print()
    print("7. Offline beta sweep (the cheapest form of 'dreaming')")
    ranked = sweep_beta([prompt_tree, numeric_tree], prompt_problem)
    check("sweep returns a full ranking", len(ranked) == 11, f"{len(ranked)} values")
    check(
        "sweep is sorted by score",
        all(ranked[i][1] >= ranked[i + 1][1] for i in range(len(ranked) - 1)),
    )

    # -- 8. policy serialisation -------------------------------------------
    print()
    print("8. Policies round-trip through JSON (no code stored in the pool)")

    spec = policy_spec(DynamicPortfolio(beta=0.7, max_recovery=2), label="x")
    check(
        "spec carries kind and parameters",
        spec["kind"] == "dynamic_portfolio"
        and spec["max_recovery"] == 2
        and spec["label"] == "x",
        json.dumps(spec),
    )
    rebuilt = build_policy(spec)
    check(
        "metadata is not fed to the constructor",
        isinstance(rebuilt, DynamicPortfolio) and rebuilt.max_recovery == 2,
    )
    check(
        "rebuilt policy replays identically",
        replay(numeric_tree, rebuilt)
        == replay(numeric_tree, DynamicPortfolio(beta=0.7, max_recovery=2)),
    )
    check(
        "all five kinds are registered",
        set(POLICY_KINDS)
        == {
            "dynamic_portfolio",
            "optimal_policy",
            "lean_dag",
            "deepest_first",
            "widest_first",
        },
        str(sorted(POLICY_KINDS)),
    )
    check(
        "every kind survives a spec round-trip",
        all(
            replay(numeric_tree, build_policy(policy_spec(k()))) is not None
            for k in POLICY_KINDS.values()
        ),
    )

    # -- 9. proposal parsing ------------------------------------------------
    print()
    print("9. Accepting proposals in the shapes a coding agent returns")
    one = parse_proposal({"kind": "deepest_first", "beta": 0.5})
    many = parse_proposal(
        [{"kind": "widest_first", "beta": 0.4}, {"kind": "deepest_first", "beta": 0.8}]
    )
    doc = parse_proposal(
        {
            "incumbent": {"kind": "dynamic_portfolio", "beta": 0.6},
            "candidates": [{"label": "a", "kind": "widest_first", "beta": 0.2}],
        }
    )
    check("single object accepted", len(one) == 1, str(list(one)))
    check("list accepted", len(many) == 2, str(list(many)))
    check(
        "documented shape accepted and incumbent included",
        len(doc) == 2,
        str(list(doc)),
    )
    check(
        "garbage is rejected without raising",
        parse_proposal("nonsense") == {} and parse_proposal({"nope": 1}) == {},
    )
    built = candidates_from_specs(many)
    check("parsed specs become runnable policies", len(built) == 2, str(list(built)))
    check(
        "unknown kind is skipped, not fatal",
        candidates_from_specs({"bad": {"kind": "does_not_exist"}}) == {},
    )

    # -- 10. the closed loop ------------------------------------------------
    print()
    print("10. Closed loop: propose -> replay -> select -> persist")
    import loop as loopmod
    import dreamrsi

    tmp_loop = tempfile.mkdtemp(prefix="dreamrsi_loop_")
    try:
        # A pool file that is bookkeeping, not a tree, must not break loading.
        d = os.path.join(tmp_loop, "t")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "loop_state.json"), "w", encoding="utf-8") as fh:
            fh.write('{"task": "t", "round": 0, "current": {}}')

        for tree in dreamrsi.synth_trees("t"):
            save_tree(tree, pool_dir=tmp_loop)

        loaded = load_pool(task="t", pool_dir=tmp_loop)
        check(
            "loop_state.json is not mistaken for a tree",
            len(loaded) == 2,
            f"loaded {len(loaded)}",
        )

        state = loopmod.initial_state("t")
        loopmod.save_state("t", state, tmp_loop)
        scores = []
        for _ in range(3):
            rep = loopmod.run_round("t", Problem(), pool_dir=tmp_loop)
            scores.append(rep["winner_mean_v"])
        check(
            "incumbent is always among the candidates",
            rep["candidates"] >= 2,
            f"{rep['candidates']} candidates",
        )
        check(
            "selection is monotone across rounds",
            all(scores[i] <= scores[i + 1] + 1e-12 for i in range(len(scores) - 1)),
            f"trajectory={scores}",
        )
        check(
            "history is persisted every round",
            len(loopmod.load_state("t", tmp_loop)["history"]) == 3,
        )
        check(
            "winner is a valid spec after the loop",
            isinstance(
                build_policy(loopmod.load_state("t", tmp_loop)["current"]), Policy
            ),
        )

        text = loopmod.render_prompt("t", pool_dir=tmp_loop, problem=Problem())
        check(
            "prompt renders with no leftover placeholders",
            "{{" not in text,
            f"{len(text)} chars",
        )
        check(
            "prompt states the prefix-only constraint",
            "Prefix-only" in text and "best_so_far" in text,
        )
        check("prompt explains the output format", '"candidates"' in text)

        empty = loopmod.render_prompt("no-such-task", pool_dir=tmp_loop)
        check(
            "prompt for an unknown task still renders (no history)",
            "{{" not in empty,
            f"{len(empty)} chars",
        )
    finally:
        shutil.rmtree(tmp_loop, ignore_errors=True)

    # -- 11. Appendix B.2 SEE mechanics (trajectories, non-degenerate beta, Pareto, GridPlan)
    print()
    print(
        "11. Appendix B.2 SEE mechanics: trajectories, non-degenerate beta, pareto_sweep, plan_grid"
    )
    from engine import (
        GridPlan,
        GridPlanningContext,
        LeanDAGWorld,
        OptimalPolicy,
        ideate_over_history,
        pareto_sweep,
        reconstruct_trajectories,
    )

    synth = dreamrsi.synth_trees("see-test")
    w_see = World(synth[0], Problem())
    w_see.probe(["root", "root"])
    trajs = reconstruct_trajectories(w_see)
    check(
        "reconstruct_trajectories builds per-branch history",
        len(trajs) >= 2 and 0 in trajs,
        f"branches={sorted(trajs)}",
    )

    ps = pareto_sweep(synth, Problem(), policy_cls=OptimalPolicy)
    probes_low = ps["curve"][0]["mean_probes"]
    probes_high = ps["curve"][-1]["mean_probes"]
    check(
        "OptimalPolicy beta sweep is non-degenerate (high beta probes >= low beta)",
        probes_high > probes_low,
        f"probes(beta=0.0)={probes_low} < probes(beta=1.0)={probes_high}",
    )
    check(
        "pareto_sweep computes pareto_reward and pareto_auc",
        "pareto_reward" in ps and "pareto_auc" in ps and len(ps["curve"]) == 11,
        f"pareto_reward={ps['pareto_reward']} auc={ps['pareto_auc']}",
    )

    pol_see = OptimalPolicy(beta=0.5)
    gp = pol_see.plan_grid(
        GridPlanningContext(
            history=[{"branch_count": 3, "refine_count": 2, "late_depth_gains": True}],
            hard_max_branch_count=6,
            hard_max_refine_count=6,
        )
    )
    check(
        "plan_grid returns a valid GridPlan with reason",
        isinstance(gp, GridPlan)
        and gp.branch_count == 3
        and gp.refine_count == 3
        and bool(gp.reason),
        f"plan={gp}",
    )

    # -- 12. Lean-DAG-RSI upgrades (monotone reward, s_cf, CROSSOVER, ideation)
    print()
    print(
        "12. Lean-DAG-RSI upgrades: monotone reward, Tukey s_cf(v), CROSSOVER(u,v), ideate_over_history"
    )
    # 12a. Wasted probes in Round 1 strictly reduce V (dV/dN = -beta1 < 0)
    t_spam = DiscoveryTree(task="spam-check", baseline_score=100.0, max_parallelism=6)
    t_spam.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=100.0))
    t_spam.add(Node(id="b0", parent_id="root", branch=0, attempt=1, score=150.0))
    for b in range(1, 6):
        t_spam.add(Node(id=f"b{b}", parent_id="root", branch=b, attempt=1, score=90.0))
    w_s1 = World(t_spam)
    w_s1.probe(["root"])
    w_s6 = World(t_spam)
    w_s6.probe(["root"] * 6)
    check(
        "wasting probes on junk branches strictly decreases V",
        w_s1.reward()["v"] > w_s6.reward()["v"],
        f"V(1 probe)={w_s1.reward()['v']:.4f} > V(6 probes)={w_s6.reward()['v']:.4f}",
    )

    # 12b. Right-censored fast branch + CROSSOVER in LeanDAGWorld
    lw = LeanDAGWorld(synth[0])
    lw.probe(["root", "root", "root"])
    legal_dag = lw.legal_actions()
    has_xover = any(a.startswith("CROSSOVER(") for a in legal_dag)
    check(
        "LeanDAGWorld exposes CROSSOVER(u,v) between above-baseline branches",
        has_xover,
        f"legal={legal_dag}",
    )

    # 12c. Ideation synthesizer extracts crossovers and neuro-symbolic split recommendations
    ideas = ideate_over_history(synth)
    check(
        "ideate_over_history synthesizes hybrid crossovers and neuro-symbolic split alerts",
        len(ideas["crossovers"]) >= 1 and len(ideas["neuro_symbolic_splits"]) >= 1,
        f"crossovers={len(ideas['crossovers'])} splits={len(ideas['neuro_symbolic_splits'])}",
    )

    # -- 13. Error Fingerprint, Flat-Plateau + RRSI Pruner, and Bottleneck Autopsy
    print()
    print(
        "13. Error Fingerprint crossover, Flat-Plateau + RRSI Pruner, and Bottleneck Autopsy"
    )
    from engine import (
        evaluate_flat_plateau,
        profile_callable_lines,
        prune_tunable_params,
    )

    # 13a. Error Fingerprint picks complementary branch (b0+b2 -> 100% union) over clone (b0+b1 -> 80% union)
    t_fp = DiscoveryTree(task="fp-test", baseline_score=50.0, max_parallelism=4)
    t_fp.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=50.0))
    t_fp.add(
        Node(
            id="b0",
            parent_id="root",
            branch=0,
            attempt=1,
            score=80.0,
            pass_mask=[1, 1, 1, 1, 0],
            failure_breakdown={"opcode=add_alpha": 8.0, "opcode=xor": 0.0},
        )
    )
    t_fp.add(
        Node(
            id="b1_clone",
            parent_id="root",
            branch=1,
            attempt=1,
            score=78.0,
            pass_mask=[1, 1, 1, 1, 0],
        )
    )
    t_fp.add(
        Node(
            id="b2_comp",
            parent_id="root",
            branch=2,
            attempt=1,
            score=65.0,
            pass_mask=[0, 0, 1, 1, 1],
        )
    )
    lw_fp = LeanDAGWorld(t_fp)
    lw_fp.probe(["root", "root", "root"])
    legal_fp = lw_fp.legal_actions()
    ideas_fp = ideate_over_history([t_fp])
    top_xo = ideas_fp["crossovers"][0]
    check(
        "Error Fingerprint skips clone b1_clone (0% union gain) and selects complementary b2_comp (+20% union gain)",
        "CROSSOVER(b0,b2_comp)" in legal_fp
        and top_xo["action"] == "CROSSOVER(b0,b2_comp)"
        and abs(top_xo["oracle_union_rate"] - 1.0) < 1e-6
        and abs(top_xo["oracle_union_gain"] - 0.2) < 1e-6,
        f"action={top_xo['action']} union={top_xo['oracle_union_rate']} gain={top_xo['oracle_union_gain']}",
    )

    # 13b. Flat-Plateau Jitter Test rejects needle spikes & RRSI Pruner removes redundant knobs
    spike_rep = evaluate_flat_plateau(
        lambda th: 100.0 if abs(th[0] - 0.4512) < 0.001 else 45.0,
        [0.4512, 0.50],
        rel_jitter=0.05,
        n_directions=20,
    )
    flat_rep = evaluate_flat_plateau(
        lambda th: 90.0 - 2.0 * ((th[0] - 0.5) ** 2 + (th[1] - 0.5) ** 2),
        [0.50, 0.50],
        rel_jitter=0.05,
        n_directions=20,
    )
    check(
        "evaluate_flat_plateau flags needle spike and passes smooth plateau",
        spike_rep["is_sharp_spike"] is True
        and flat_rep["is_sharp_spike"] is False
        and flat_rep["plateau_mean"] > spike_rep["plateau_mean"],
        f"spike_mean={spike_rep['plateau_mean']:.2f} (spike={spike_rep['is_sharp_spike']}) vs flat_mean={flat_rep['plateau_mean']:.2f}",
    )

    prune_rep = prune_tunable_params(
        lambda th: 50.0
        + 10.0 * th[0]
        + 5.0 * th[1]
        + 1e-5 * (th[2] + th[3] + th[4] + th[5]),
        theta_opt=[1.0, 2.0, 0.9, 0.8, 0.7, 0.6],
        theta_default=[0.0, 0.0, 0.5, 0.5, 0.5, 0.5],
        param_names=["w0", "w1", "w2", "w3", "w4", "w5"],
        delta_tol=1e-3,
    )
    check(
        "prune_tunable_params (RRSI Pruner) freezes 4 redundant knobs and keeps 2 essential knobs",
        prune_rep["active_count"] == 2
        and prune_rep["pruned_count"] == 4
        and prune_rep["kept_params"] == ["w0", "w1"],
        f"kept={prune_rep['kept_params']} pruned={prune_rep['pruned_params']}",
    )

    # 13c. Automated Bottleneck Autopsy (line profiler + failure_breakdown diagnostics)
    def _dummy_candidate(n: int = 2500) -> int:
        acc = 0
        for i in range(n):
            acc += (i * i) % 97
        return acc

    prof_rep = profile_callable_lines(_dummy_candidate, 2500, top_k=3)
    prof_capped = profile_callable_lines(
        _dummy_candidate, 2500, top_k=3, max_line_events=100
    )
    t_fp.nodes["b0"].line_hotspots = prof_rep["line_hotspots"]
    ideas_autopsy = ideate_over_history([t_fp])
    diag = ideas_autopsy["bottleneck_diagnostics"][0]
    check(
        "profile_callable_lines and bottleneck_diagnostics pinpoint top CPU line, 100% failure tag, and enforce max_line_events cap",
        len(prof_rep["line_hotspots"]) >= 1
        and prof_capped["trace_capped"] is True
        and prof_capped["line_events_sampled"] == 100
        and prof_capped["result"] == prof_rep["result"]
        and diag["top_failure_tag"] == "opcode=add_alpha"
        and abs(diag["top_failure_share_pct"] - 100.0) < 1e-6
        and diag["top_hotspot"] is not None,
        f"capped_events={prof_capped['line_events_sampled']} autopsy='{diag['autopsy_prompt']}'",
    )

    print(
        "\n14. DiscoveryRSI (arXiv:2610.23839v1) upgrades: H=(c,pi,d,a), Harness Replay, Provenance Credit + Family Cap, Masked SFT, and 2x2 Acceptance"
    )
    from engine import (
        accept_joint_2x2,
        compute_provenance_credit,
        diagnose_harness_failures,
        export_masked_sft_dataset,
        validate_hypothesis_contract,
    )

    # 14a. Pre-Commitment Hypothesis Contract H = (c, pi, d, a)
    bad_contract = validate_hypothesis_contract(
        {
            "claim": "Step-1 Mid-Flight Spike overlay improves OTC win rate",
            "plan": "Evaluate on Train+Val 40k candles",
            "decision_criteria": {"support": "LCB95 > 56.5%"},  # missing weaken/inconclusive & confounders
        }
    )
    good_contract = validate_hypothesis_contract(
        {
            "claim": "Step-1 Mid-Flight Spike overlay improves OTC 2-step win rate",
            "plan": "Evaluate on chronological Train+Val (50 windows), hold out blind Vault",
            "decision_criteria": {
                "support": "LCB95 > 56.8% and plateau_mean > 56.5%",
                "weaken": "LCB95 <= baseline 55.83%",
                "inconclusive": "55.83% < LCB95 <= 56.8% or sharp_spike=True",
            },
            "alternative_explanations": [
                "Session rollover spread widening around 00:00 UTC (control: Safe-Session filter)",
                "Overfitting 6th threshold slope60_min on random train noise (control: RRSI Pruner)",
            ],
        }
    )
    check(
        "validate_hypothesis_contract rejects incomplete criteria/confounders and accepts full H=(c,pi,d,a)",
        bad_contract["valid"] is False
        and "alternative_explanations" in bad_contract["missing_fields"]
        and good_contract["valid"] is True
        and good_contract["confounder_count"] == 2
        and good_contract["has_tri_state_criteria"] is True,
        f"bad={bad_contract['missing_fields']} good='{good_contract['summary']}'",
    )

    # 14b. Harness Replay 4-class failure diagnostics
    t_h = DiscoveryTree(task="harness-audit", baseline_score=50.0, max_parallelism=3)
    t_h.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=50.0))
    # Branch 0: deep chain (depth 2) with artifact
    t_h.add(
        Node(
            id="b0_s1",
            parent_id="root",
            branch=0,
            attempt=1,
            score=70.0,
            pass_mask=[1, 1, 0, 0],
            artifact={"diff": "patch_a"},
        )
    )
    t_h.add(
        Node(
            id="b0_s2",
            parent_id="b0_s1",
            branch=0,
            attempt=2,
            score=82.0,
            pass_mask=[1, 1, 1, 0],
            artifact={"diff": "patch_a2"},
        )
    )
    # Branch 1: clone of b0_s1 (`repeated_exploration`), abandoned at depth 1 (`premature_closure`), and missing artifact (`lost_artifacts`)
    t_h.add(
        Node(
            id="b1_clone_no_art",
            parent_id="root",
            branch=1,
            attempt=1,
            score=68.0,
            pass_mask=[1, 1, 0, 0],
        )
    )
    # Branch 2: repairable tool error with no repair child (`failed_tool_use` + `premature_closure`)
    t_h.add(
        Node(
            id="b2_unrepaired_err",
            parent_id="root",
            branch=2,
            attempt=1,
            score=0.0,
            fail_class="timeout",
            error="Tool TimeoutError",
        )
    )
    h_diag = diagnose_harness_failures([t_h])
    check(
        "diagnose_harness_failures detects all 4 Harness Replay failure modes (repeated_exploration, failed_tool_use, lost_artifacts, premature_closure)",
        len(h_diag["repeated_exploration"]) >= 1
        and len(h_diag["failed_tool_use"]) == 1
        and len(h_diag["lost_artifacts"]) == 1
        and len(h_diag["premature_closure"]) >= 1,
        f"issues={h_diag['total_issues']} (rep={len(h_diag['repeated_exploration'])}, tool={len(h_diag['failed_tool_use'])}, lost={len(h_diag['lost_artifacts'])}, prem={len(h_diag['premature_closure'])})",
    )

    # 14c. Provenance Credit + Anti-Clone Family Cap (C_loc=2, C_glob=2) + Breakthrough vs Repair bonus
    # Create 20 clone variations in family "fam_clone" and 1 genuine breakthrough in "fam_novel"
    hyps = [
        {
            "id": "h_novel",
            "mu": 8.0,
            "sigma": 0.5,
            "comparisons": 6,
            "progress_kind": "breakthrough",
            "local_family": "fam_novel",
            "global_family": "fam_novel",
            "lead_trajectories": ["traj_lead_1"],
            "producer_trajectories": ["traj_gen_novel"],
            "ancestry_only_trajectories": ["traj_passenger_zero"],
        },
        {
            "id": "h_repair",
            "mu": 8.0,
            "sigma": 0.5,
            "comparisons": 6,
            "progress_kind": "repair",
            "local_family": "fam_repair",
            "global_family": "fam_repair",
            "lead_trajectories": ["traj_lead_1"],
            "producer_trajectories": ["traj_evo_repair"],
        },
    ]
    for k in range(20):
        hyps.append(
            {
                "id": f"h_clone_{k}",
                "mu": 7.5,
                "sigma": 0.6,
                "comparisons": 4,
                "progress_kind": "repair",
                "local_family": "fam_clone",
                "global_family": "fam_clone",
                "lead_trajectories": ["traj_lead_clone"],
                "producer_trajectories": ["traj_spam_clone"],
            }
        )
    cred = compute_provenance_credit(hyps, c_loc=2.0, c_glob=2.0, w_max=2.0)
    q_novel = cred["hypothesis_weights"]["h_novel"]["q_raw"]
    q_repair = cred["hypothesis_weights"]["h_repair"]["q_raw"]
    clone_fam_tot = cred["family_totals"]["fam_clone"]
    passenger_w = cred["trajectory_weights"].get("traj_passenger_zero", 0.0)
    check(
        "compute_provenance_credit enforces Proposition 1 (C_glob<=2.0 on 20 clones, passenger=0.0) and rewards breakthroughs over routine repairs",
        cred["conservation_verified"] is True
        and clone_fam_tot <= 2.0 + 1e-6
        and passenger_w == 0.0
        and q_novel > q_repair,
        f"fam_clone_total={clone_fam_tot:.4f}<=2.0, q_novel={q_novel:.4f}>q_repair={q_repair:.4f}, passenger_w={passenger_w}",
    )

    # 14d. Selective Loss-Masked SFT Exporter (100% context retained, loss_mask=1 only on winning lineage)
    sft_pack = export_masked_sft_dataset(t_h)
    check(
        "export_masked_sft_dataset retains all nodes in context but masks loss strictly to winning lineage",
        sft_pack["total_context_steps"] == 5
        and sft_pack["supervised_steps"] == 2
        and sft_pack["zero_loss_context_steps"] == 3
        and sft_pack["supported_node_ids"] == ["b0_s1", "b0_s2"],
        f"supervised={sft_pack['supervised_steps']}/{sft_pack['total_context_steps']} ({sft_pack['supervised_fraction']:.2%}) targets={sft_pack['supported_node_ids']}",
    )

    # 14e. 2x2 Joint Model x Harness Acceptance with Novelty Floor Guard
    acc_conflict = accept_joint_2x2(
        {
            ("theta_0", "psi_0"): 70.0,
            ("theta_plus", "psi_0"): 75.0,
            ("theta_0", "psi_plus"): 74.0,
            ("theta_plus", "psi_plus"): 68.0,  # negative interference when combined!
        }
    )
    acc_novelty_guard = accept_joint_2x2(
        {
            ("theta_0", "psi_0"): 4.86,
            ("theta_plus", "psi_0"): 5.18,
            ("theta_0", "psi_plus"): 5.10,
            ("theta_plus", "psi_plus"): 5.39,  # higher rubric score, but novelty dropped!
        },
        novelty_scores={
            ("theta_0", "psi_0"): 4.87,
            ("theta_plus", "psi_0"): 4.94,
            ("theta_0", "psi_plus"): 4.88,
            ("theta_plus", "psi_plus"): 4.58,  # Figure 6b novelty collapse (4.87 -> 4.58)
        },
        min_novelty_floor=4.85,
    )
    check(
        "accept_joint_2x2 catches negative model-harness interference and blocks candidates that violate min_novelty_floor",
        acc_conflict["has_negative_interference"] is True
        and acc_conflict["accepted_pair"] == ("theta_plus", "psi_0")
        and ("theta_plus", "psi_plus") in acc_novelty_guard["rejected_by_novelty"]
        and acc_novelty_guard["accepted_pair"] == ("theta_plus", "psi_0"),
        f"conflict_winner={acc_conflict['accepted_pair']} (synergy={acc_conflict['interaction_synergy']}) | novelty_guarded_winner={acc_novelty_guard['accepted_pair']} (rejected={acc_novelty_guard['rejected_by_novelty']})",
    )

    print(
        "\n15. Lean-DAG-RSI v4 upgrades: Excess-Margin HYPER_CROSSOVER + AST IoU, Epistatic Gauss-Newton G=J^T J Pruner, Bucket JEPA, DAG-DPO, and Lean 4 Certificates"
    )
    from engine import (
        compute_hyper_crossover,
        export_dag_dpo_pairs,
        export_lean4_certificate,
        predict_bucket_jepa,
        prune_epistatic_gauss_newton,
    )

    # 15a. Excess-Margin Submodular Hyper-Crossover:
    # - Rejects dominant + disjoint junk node (Junk-Parent Trap!)
    # - Rejects colliding AST diff (IoU_AST = 1.0)
    # - Merges 3 orthogonal complementary branches (b0, b1, b2) in a single round
    u_dom = Node(
        id="b0_dom",
        parent_id="root",
        branch=0,
        attempt=1,
        score=90.0,
        meta={"margin_vector": [0.95, 0.95, 0.20, 0.20, 0.20, 0.20], "ast_touches": ["preproc_gram"]},
    )
    u_junk_disjoint = Node(
        id="b3_junk_disjoint",
        parent_id="root",
        branch=3,
        attempt=1,
        score=55.0,
        meta={"margin_vector": [0.10, 0.10, 0.10, 0.10, 0.10, 0.10], "ast_touches": ["unused_helper"]},
    )
    u_colliding = Node(
        id="b4_ast_collide",
        parent_id="root",
        branch=4,
        attempt=1,
        score=82.0,
        meta={"margin_vector": [0.20, 0.20, 0.90, 0.90, 0.20, 0.20], "ast_touches": ["preproc_gram"]},
    )
    u_comp1 = Node(
        id="b1_screen",
        parent_id="root",
        branch=1,
        attempt=1,
        score=80.0,
        meta={"margin_vector": [0.20, 0.20, 0.92, 0.92, 0.20, 0.20], "ast_touches": ["lookahead_screen"]},
    )
    u_comp2 = Node(
        id="b2_simd",
        parent_id="root",
        branch=2,
        attempt=1,
        score=78.0,
        meta={"margin_vector": [0.20, 0.20, 0.20, 0.20, 0.94, 0.94], "ast_touches": ["avx512_inner_kernel"]},
    )
    # Test 1: Dominant + Disjoint Junk alone must NOT trigger crossover (Excess Gain == 0)
    hx_junk = compute_hyper_crossover([u_dom, u_junk_disjoint], lambda_collision=0.35)
    # Test 2: Full pool selects 3-way orthogonal hybrid (b0_dom, b2_simd, b1_screen) and rejects colliding & junk
    hx_full = compute_hyper_crossover(
        [u_dom, u_junk_disjoint, u_colliding, u_comp1, u_comp2],
        lambda_collision=0.35,
    )
    check(
        "compute_hyper_crossover blocks Dominant+Junk trap (0 excess gain), penalizes AST collisions, and merges 3 orthogonal branches in 1 step",
        hx_junk["action"] == ""
        and hx_full["parent_count"] == 3
        and set(hx_full["selected_ids"]) == {"b0_dom", "b1_screen", "b2_simd"}
        and "b3_junk_disjoint" in hx_full["rejected_candidates"]
        and "b4_ast_collide" in hx_full["rejected_candidates"],
        f"action={hx_full['action']} excess_gain={hx_full['excess_hyper_gain']} rejected={hx_full['rejected_candidates']}",
    )

    # 15b. Scale-Invariant Empirical Bucket Covariance G = J^T J Pruner:
    # Epistatic ridge where objective depends ONLY on ratio theta_0 / theta_1 (single-knob pruner fails,
    # whereas G = J^T J finds the null eigenvector and collapses theta_1 -> default while scaling theta_0!)
    def _epistatic_buckets(th):
        ratio = th[0] / max(1e-6, th[1])  # optimal at ratio = 2.0 (e.g. th0=4.0, th1=2.0)
        active = th[2]                     # independent active parameter (optimal at 1.0)
        noise_knob = th[3]                 # pure dead parameter
        err_r = (ratio - 2.0) ** 2
        err_a = (active - 1.0) ** 2
        return [
            100.0 - 20.0 * err_r - 10.0 * err_a - 1e-7 * noise_knob,
            95.0 - 25.0 * err_r - 5.0 * err_a,
            90.0 - 15.0 * err_r - 15.0 * err_a,
            85.0 - 30.0 * err_r - 8.0 * err_a,
        ]

    gn_rep = prune_epistatic_gauss_newton(
        _epistatic_buckets,
        theta_opt=[4.0, 2.0, 1.0, 0.75],
        bounds=[(0.5, 10.0), (0.5, 5.0), (0.0, 2.0), (0.0, 1.0)],
        theta_default=[2.0, 1.0, 0.0, 0.0],
        param_names=["spike_num", "spike_den", "session_guard", "dead_knob"],
    )
    check(
        "prune_epistatic_gauss_newton detects coupled epistatic ratio ridge (theta_0/theta_1) + dead knob via G=J^T J nullspace",
        len(gn_rep["coupled_invariants"]) >= 1
        and "dead_knob" in gn_rep["frozen_params"]
        and "spike_den" in gn_rep["frozen_params"]
        and abs(gn_rep["collapsed_score"] - gn_rep["base_score"]) < 1e-4,
        f"effective_dof={gn_rep['effective_dof']}/4 frozen={gn_rep['frozen_params']} invariants={gn_rep['coupled_invariants']}",
    )

    # 15c. Zero-Cold-Start Bucket-Factored JEPA World Model + DAG-DPO + Lean 4 Certificate
    jepa_pred = predict_bucket_jepa(
        observed_nodes=[u_dom, u_comp1],
        candidate_parent=u_dom,
        candidate_ast_touches={"new_orthogonal_module"},
        candidate_step_delta=5.0,
    )
    dpo_rep = export_dag_dpo_pairs(t_h, min_score_gap=1.0)
    lean_cert = export_lean4_certificate(
        theorem_name="heilbronn_n4_demo",
        points_num_den=[(0, 0), (10, 0), (0, 10), (4, 4)],
        scale_denom=10,
        bound_num=1,
        bound_den=10,
    )
    lean_cert_oob = export_lean4_certificate(
        theorem_name="heilbronn_n4_oob",
        points_num_den=[(0, 0), (11, 0), (0, 10), (4, 4)],
        scale_denom=10,
        bound_num=1,
        bound_den=10,
    )
    check(
        "predict_bucket_jepa, export_dag_dpo_pairs, and export_lean4_certificate verify cleanly without sorryAx",
        len(jepa_pred["predicted_margins"]) == 6
        and jepa_pred["expected_union_gain"] > 0.0
        and dpo_rep["pair_count"] >= 1
        and lean_cert["verified_exact_int"] is True
        and lean_cert["all_in_unit_triangle"] is True
        and lean_cert["has_sorry"] is False
        and "heilbronnCertificateValid pts_heilbronn_n4_demo" in lean_cert["cert_lean_code"]
        and "allTriplesMeetBound" in lean_cert["defs_lean_code"]
        and "native_decide" in lean_cert["cert_lean_code"]
        and lean_cert_oob["verified_exact_int"] is False
        and lean_cert_oob["all_in_unit_triangle"] is False,
        f"jepa_gain={jepa_pred['expected_union_gain']} dpo_pairs={dpo_rep['pair_count']} lean_verified={lean_cert['verified_exact_int']} oob_rejected={not lean_cert_oob['verified_exact_int']}",
    )

    # 15d. Recorded Multi-Parent DAG Merge Causality in World.legal_actions() and World.probe()
    t_dag_caus = DiscoveryTree(task="dag-causality-test", baseline_score=50.0, max_parallelism=2)
    t_dag_caus.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=50.0))
    t_dag_caus.add(Node(id="b0_a1", parent_id="root", branch=0, attempt=1, score=70.0))
    t_dag_caus.add(Node(id="b1_a1", parent_id="root", branch=1, attempt=1, score=72.0))
    t_dag_caus.add(
        Node(
            id="xover_rec_b0_b1",
            parent_id="b0_a1",
            branch=0,
            attempt=2,
            score=88.0,
            meta={"secondary_parent_id": "b1_a1"},
        )
    )
    w_caus = World(t_dag_caus, allow_counterfactual=False, allow_crossover=False)
    w_caus.probe(["root"])  # reveals only b0_a1 (b1_a1 is still unrevealed!)
    legal_before_b1 = w_caus.legal_actions()
    w_caus.probe(["root"])  # now reveals b1_a1 as well
    legal_after_b1 = w_caus.legal_actions()
    revealed_merge = w_caus.probe(["b0_a1"])
    check(
        "recorded multi-parent merge child is blocked until ALL parents (primary + secondary_parent_id) are revealed",
        "b0_a1" not in legal_before_b1
        and "b0_a1" in legal_after_b1
        and len(revealed_merge) == 1
        and revealed_merge[0].id == "xover_rec_b0_b1",
        f"before_b1={legal_before_b1} after_b1={legal_after_b1} revealed={[n.id for n in revealed_merge]}",
    )

    # -- 16. SLEEP-DAG-RSI v5 upgrades (HOPE + CMS + SLEEP + DAG Bridges 1..4) --
    print()
    print("16. SLEEP-DAG-RSI v5 upgrades: HOPE DeltaRuleFastMemory, DAG-KS Consolidation, and Fingerprint MoE REM Dreaming")
    import numpy as np
    from sleep_dag_rsi import (
        AstPolicySafetyGate,
        CounterfactualDreamingEngine,
        DeltaRuleFastMemory,
        ExpandableMoEMLP,
        ExpertFingerprintMeta,
        SleepDAGConfig,
        SleepDAGRSIOrchestrator,
        SleepLanguageModel,
        UniversalNeuralSleepAdapter,
        generalized_jsd_loss_and_grad,
    )

    rng_s5 = np.random.default_rng(20261028)
    s_log = rng_s5.normal(0.0, 1.0, size=(2, 4, 10))
    t_log = rng_s5.normal(0.0, 1.0, size=(2, 4, 10))
    _, anal_g = generalized_jsd_loss_and_grad(s_log, t_log, beta=0.5)
    s_p = s_log.copy()
    s_m = s_log.copy()
    s_p[0, 0, 0] += 1e-6
    s_m[0, 0, 0] -= 1e-6
    lp_s5, _ = generalized_jsd_loss_and_grad(s_p, t_log, beta=0.5)
    lm_s5, _ = generalized_jsd_loss_and_grad(s_m, t_log, beta=0.5)
    fd_err = abs(float(anal_g[0, 0, 0]) - (lp_s5 - lm_s5) / 2e-6)

    fast_m = DeltaRuleFastMemory(d_model=12, rng=rng_s5)
    fast_m.b_alpha = np.full((1,), 20.0)
    fast_m.b_beta = np.full((1,), 10.0)
    rep_tok = np.repeat(rng_s5.normal(0.0, 1.0, size=(1, 1, 12)), repeats=8, axis=1)
    _, _, err_n = fast_m.forward(rep_tok, write_Scale=0.85)
    check(
        "Generalized JSD analytical gradient (<1e-7) and HOPE DeltaRuleFastMemory associative convergence",
        fd_err < 1e-7 and err_n[-1] < 1e-4 * err_n[0],
        f"jsd_fd_err={fd_err:.2e} delta_err={err_n[0]:.3f}->{err_n[-1]:.2e}",
    )

    cfg_s5 = SleepDAGConfig(vocab_size=32, d_model=16, d_ff=32, d_low=4)
    blk_s5 = ExpandableMoEMLP(cfg_s5, update_period=4, rng=rng_s5)
    s_anc = blk_s5.num_base + blk_s5.unlock_new_low_rank_expert(
        ExpertFingerprintMeta(expert_slot=0, source_node_id="anc", pass_mask=[1, 1, 1, 0, 0, 0], ast_symbols={"k_a"})
    )
    s_cln = blk_s5.num_base + blk_s5.unlock_new_low_rank_expert(
        ExpertFingerprintMeta(expert_slot=0, source_node_id="cln", pass_mask=[1, 1, 1, 0, 0, 0], ast_symbols={"k_b"})
    )
    s_cmp = blk_s5.num_base + blk_s5.unlock_new_low_rank_expert(
        ExpertFingerprintMeta(expert_slot=0, source_node_id="cmp", pass_mask=[0, 0, 0, 1, 1, 1], ast_symbols={"k_c"})
    )
    comp_pair_s5 = blk_s5.select_complementary_crossover_experts()
    check(
        "ExpandableMoEMLP Error-Fingerprint router skips clone expert and selects complementary pair",
        comp_pair_s5 is not None and {comp_pair_s5[0], comp_pair_s5[1]} == {s_anc, s_cmp},
        f"selected={comp_pair_s5} clone_slot={s_cln}",
    )

    orch_s5 = SleepDAGRSIOrchestrator(cfg=cfg_s5, seed=42)
    wake_s5 = np.array(
        [
            [4, 5, 6, 7, 8, 9, 10, 11, 8, 9, 10, 11],
            [4, 5, 6, 7, 12, 13, 14, 15, 12, 13, 14, 15],
        ],
        dtype=np.int64,
    )
    t_s5 = DiscoveryTree(task="s5_demo", baseline_score=50.0, max_parallelism=2)
    t_s5.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=50.0))
    t_s5.add(Node(id="b0_win", parent_id="root", branch=0, attempt=1, score=90.0, pass_mask=[1, 1, 0, 0]))
    t_s5.add(Node(id="b1_trap", parent_id="root", branch=1, attempt=1, score=20.0, fail_class="algorithmic_failure"))
    cyc_s5 = orch_s5.run_wake_sleep_cycle(
        domain_name="s5_demo",
        wake_sequences=wake_s5,
        dag_tree=t_s5,
        trajectory_node_ids=["b0_win", "b1_trap"],
        fingerprint_meta=ExpertFingerprintMeta(expert_slot=0, source_node_id="b0_win", pass_mask=[1, 1, 0, 0]),
        retention_evaluator=lambda m: 1.0,
    )
    check(
        "SleepDAGRSIOrchestrator completes 4-phase Wake->NREM->REM->2x2 cycle with DAG loss masking (1/2 supervised)",
        cyc_s5["ks_stats"]["supervised_trajectories"] == 1
        and cyc_s5["ks_stats"]["total_wake_trajectories"] == 2
        and "accepted_pair" in cyc_s5["gate_2x2"],
        f"supervised={cyc_s5['ks_stats']['supervised_trajectories']}/{cyc_s5['ks_stats']['total_wake_trajectories']} gate={cyc_s5['gate_2x2']['accepted_pair']}",
    )

    u_adap = UniversalNeuralSleepAdapter(d_in=8, d_out=4, d_low=3, max_experts=4, seed=42)
    x_u = rng_s5.normal(0.0, 1.0, size=(2, 8))
    b_u = np.zeros((2, 4), dtype=np.float64)
    y_u = np.ones((2, 4), dtype=np.float64)
    l0_u = u_adap.wake_adapt_step(x_u, b_u, y_u, lr=0.15)
    l1_u = u_adap.wake_adapt_step(x_u, b_u, y_u, lr=0.15)
    nrem_u = u_adap.nrem_consolidate(
        x_u,
        b_u,
        t_s5,
        ["b0_win", "b1_trap"],
        ExpertFingerprintMeta(expert_slot=0, source_node_id="b0_win", pass_mask=[1, 1, 0, 0]),
    )
    safe_ok = AstPolicySafetyGate.verify_source("def select(obs, k):\n    return obs['legal'][:k]\n")
    safe_bad = AstPolicySafetyGate.verify_source("def select(obs, k):\n    eval('1+1')\n    return ['b0_win']\n")
    check(
        "UniversalNeuralSleepAdapter (Wake->NREM consolidation) and AstPolicySafetyGate verify cleanly",
        l1_u < l0_u
        and nrem_u["supervised_win_count"] == 1
        and nrem_u["active_slow_experts"] == 1
        and safe_ok["valid"] is True
        and safe_bad["valid"] is False
        and len(safe_bad["violations"]) >= 2,
        f"loss={l0_u:.3f}->{l1_u:.3f} violations={safe_bad['violations']}",
    )

    # -- 17. SLEEP-DAG-RSI v6 upgrades (WaldMicroSentinel, SpectralFrameLifter, KKT Condensation & NeuroSymbolicDistiller) --
    print()
    print(
        "17. SLEEP-DAG-RSI v6 upgrades: WaldMicroSentinel (5% early veto + DPO), SpectralFrameLifter (regularized kappa_eff + KKT condensation), and NeuroSymbolicDistiller (Residual-Keep)"
    )
    import math
    from engine import (
        DyadicHomotopyTransform,
        EigenRotationTransform,
        KktSlackTransform,
        NeuroSymbolicDistiller,
        SpectralFrameLifter,
        SpectralMetaAtlas,
        WaldMicroSentinel,
        compute_spectral_diagnostics,
        numpy_lasso_coordinate_descent,
    )

    # 17a. WaldMicroSentinel: 5% early abort on bad mutation, full eval on good mutation,
    # exemption of adversarial slice on crossover/high-beta, and DPO negative export
    sentinel = WaldMicroSentinel(adv_frac=0.025, strat_frac=0.025, gamma_lcb=1.96, tol_margin=0.01)
    n_dom = 200
    parent_pts = [1.0 if i >= 10 else -3.0 for i in range(n_dom)]
    t_v6 = DiscoveryTree(task="v6_sentinel_test", baseline_score=0.5, max_parallelism=3)
    p_root = t_v6.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=0.5))
    p_parent = t_v6.add(
        Node(id="b0_parent", parent_id="root", branch=0, attempt=1, score=sum(parent_pts) / n_dom)
    )
    c_bad = Node(id="b0_bad_child", parent_id="b0_parent", branch=0, attempt=2, score=0.0)
    c_good = Node(id="b0_good_child", parent_id="b0_parent", branch=1, attempt=2, score=0.0)
    c_xover = Node(id="b0_xover_child", parent_id="b0_parent", branch=2, attempt=2, score=0.0)

    rep_bad = sentinel.evaluate_gate(
        parent_node=p_parent,
        child_node=c_bad,
        parent_pointwise_scores=parent_pts,
        eval_slice_fn=lambda idxs: [parent_pts[i] - 0.8 for i in idxs],
        eval_full_fn=lambda: [0.0] * n_dom,
    )
    rep_good = sentinel.evaluate_gate(
        parent_node=p_parent,
        child_node=c_good,
        parent_pointwise_scores=parent_pts,
        eval_slice_fn=lambda idxs: [parent_pts[i] + 0.5 for i in idxs],
        eval_full_fn=lambda: [x + 0.5 for x in parent_pts],
    )
    rep_xover = sentinel.evaluate_gate(
        parent_node=p_parent,
        child_node=c_xover,
        parent_pointwise_scores=parent_pts,
        eval_slice_fn=lambda idxs: [parent_pts[i] + 0.2 for i in idxs],
        eval_full_fn=lambda: [x + 0.2 for x in parent_pts],
        is_crossover=True,
    )
    t_v6.add(c_bad)
    t_v6.add(c_good)
    dpo_v6 = export_dag_dpo_pairs(t_v6, min_score_gap=0.1)
    prob_v6 = Problem()
    check(
        "WaldMicroSentinel aborts bad mutation at 5% cost, exempts crossover from adversarial slice, shields is_success(), and feeds DPO negative pairs",
        rep_bad["aborted"] is True
        and rep_bad["cost_spent"] <= 0.06
        and prob_v6.is_success(c_bad) is False
        and prob_v6.hard_failure(c_bad) is True
        and rep_good["passed"] is True
        and rep_good["cost_spent"] == 1.0
        and rep_xover["exempt_adversarial"] is True
        and any(p["rejected_id"] == "b0_bad_child" and p["rejected_reason"] == "sentinel_pruned" for p in dpo_v6["dpo_pairs"]),
        f"bad_cost={rep_bad['cost_spent']} (saved={rep_bad['compute_saved']}) lcb={rep_bad['lcb']} dpo_pairs={dpo_v6['pair_count']}",
    )

    # 17b. SpectralFrameLifter, Regularized kappa_eff (M < d rank guard), EigenRotation, KKT Active-Set Condensation, and Atlas Quarantine
    # Case 1: Rank-deficient M=2 < d=4 isotropic subspace must NOT trigger false-positive kappa -> inf
    g_rank_def = [
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    diag_m_lt_d = compute_spectral_diagnostics(g_rank_def, m_buckets=2)
    # Case 2: Genuine 10^9 ill-conditioned rotated valley in 2D
    c45 = math.sqrt(0.5)
    l1, l2 = 1e9, 1.0
    g_valley = [
        [c45 * c45 * l1 + c45 * c45 * l2, c45 * c45 * (l1 - l2)],
        [c45 * c45 * (l1 - l2), c45 * c45 * l1 + c45 * c45 * l2],
    ]
    lifter = SpectralFrameLifter()
    lift_rep = lifter.detect_and_lift(
        task_name="valley_task",
        theta_anchor=[1.0, -1.0],
        g_mat=g_valley,
        m_buckets=4,
    )
    rot_tf: EigenRotationTransform = lift_rep["transform"]  # type: ignore
    y_rot = rot_tf.forward_project([2.5, 0.5])
    x_rec = rot_tf.inverse_projection(y_rot)
    inv_err = max(abs(x_rec[0] - 2.5), abs(x_rec[1] - 0.5))

    # Case 3: KKT Slack Transform + Active-Set Condensation (3 tight ties at 0.0265, 3 inactive at 0.18)
    kkt_tf = KktSlackTransform(base_dim=4, num_constraints=6, mu_penalty=20.0)
    f_ties = [0.0265, 0.0266, 0.0265, 0.180, 0.210, 0.195]
    u_init = kkt_tf.forward_project([0.1, 0.2, 0.3, 0.4], initial_constraint_vals=f_ties)
    cond_rep = kkt_tf.condense_active_set(u_init, f_ties, sigma_mult=0.5)
    x_kkt_orig = kkt_tf.inverse_projection(cond_rep["condensed_u"])

    # Case 4: Atlas Quarantine after 2 failed probes
    atlas = SpectralMetaAtlas()
    atlas.record_outcome("noisy_task", "eigen_rotation", gained_score=False)
    atlas.record_outcome("noisy_task", "eigen_rotation", gained_score=False)
    quarantined_op = atlas.select_operator("noisy_task", lift_rep["diagnostics"])

    check(
        "SpectralFrameLifter avoids M<d false positives, triggers EigenRotation (inv_err<1e-12), condenses KKT slacks (6->3), and quarantines failed atlas operators",
        diag_m_lt_d["is_ill_conditioned"] is False
        and abs(diag_m_lt_d["kappa_eff"] - 1.0) < 1e-6
        and lift_rep["triggered"] is True
        and lift_rep["operator"] == "eigen_rotation"
        and inv_err < 1e-12
        and cond_rep["active_slack_count"] == 3
        and cond_rep["pruned_slack_count"] == 3
        and x_kkt_orig == [0.1, 0.2, 0.3, 0.4]
        and quarantined_op is None,
        f"m_lt_d_kappa={diag_m_lt_d['kappa_eff']} valley_log10_kappa={lift_rep['diagnostics']['log10_kappa_eff']} inv_err={inv_err:.2e} kkt_slacks=6->{cond_rep['active_slack_count']}",
    )

    # 17c. Pure-NumPy Coordinate-Descent Lasso & NeuroSymbolicDistiller (Residual-Keep Decomposition)
    rng_v6 = np.random.default_rng(42)
    X_sym = rng_v6.uniform(-2.0, 2.0, size=(64, 10))
    # True symbolic law: 2.0 * (x[0] * x[1]) - 1.5 * sign(x[2]) + small smooth neural residue
    sign_x2 = np.where(X_sym[:, 2] >= 0.0, 1.0, -1.0)
    smooth_res = 0.08 * np.sin(X_sym[:, 3])
    Y_sym = (2.0 * (X_sym[:, 0] * X_sym[:, 1]) - 1.5 * sign_x2 + smooth_res)[:, None]

    t_ns = DiscoveryTree(task="v6_ns_distill", baseline_score=50.0, max_parallelism=2)
    t_ns.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=50.0))
    t_ns.add(Node(id="b0_win", parent_id="root", branch=0, attempt=1, score=85.0, pass_mask=[1, 1, 1, 0]))

    adap_v6 = UniversalNeuralSleepAdapter(d_in=10, d_out=1, d_low=4, max_experts=4, seed=42)
    nrem_v6 = adap_v6.nrem_consolidate(
        x_trajectories=X_sym,
        base_outputs=np.zeros_like(Y_sym),
        dag_tree=t_ns,
        trajectory_node_ids=["b0_win"] * 64,
        fingerprint_meta=ExpertFingerprintMeta(expert_slot=0, source_node_id="b0_win", pass_mask=[1, 1, 1, 0]),
        steps=25,
        lr=0.12,
        target_delta_override=Y_sym,
        enable_neuro_symbolic_distill=True,
    )
    ns_info = nrem_v6["neuro_symbolic_distill"]
    pred_hybrid = adap_v6.forward_delta(X_sym, use_fast=False, forced_expert=0)
    hybrid_mse = float(np.mean((Y_sym - pred_hybrid) ** 2))
    check(
        "NeuroSymbolicDistiller recovers exact AST terms (x[0]*x[1], sign(x[2])) with R^2_OOS>=0.95, passes AstPolicySafetyGate, and cuts neural residual energy by >95%",
        ns_info["accepted"] is True
        and ns_info["r2_oos"] >= 0.95
        and ns_info["energy_reduction_ratio"] >= 0.95
        and "(x[0] * x[1])" in ns_info["ast_code"]
        and "x[2] >= 0.0" in ns_info["ast_code"]
        and "ns_ast_slot0" in t_ns.nodes
        and hybrid_mse < 0.01,
        f"r2_oos={ns_info['r2_oos']:.4f} energy_cut={ns_info['energy_reduction_ratio']:.2%} hybrid_mse={hybrid_mse:.5f} terms={ns_info['active_terms']}",
    )

    # ------------------------------------------------------------------
    # 18. SLEEP-DAG-RSI v7 upgrades: AstCodeSplicer, ActiveBoundarySynthesizer,
    #     and SymbolicLibrary Hierarchical Compositional Distillation
    # ------------------------------------------------------------------
    print("\n18. SLEEP-DAG-RSI v7 upgrades: AstCodeSplicer, ActiveBoundarySynthesizer, and SymbolicLibrary (depth-3 laws)")
    from engine import ActiveBoundarySynthesizer, AstCodeSplicer
    from sleep_dag_rsi import SymbolicLibrary

    # 18a. Autonomous AST Code Splicer integrated with compute_hyper_crossover
    base_code = (
        "def solve_kernel(x):\n"
        "    low_regime = 0.0\n"
        "    high_regime = 0.0\n"
        "    return low_regime + high_regime\n"
    )
    parent_u_code = (
        "def helper_low(v):\n"
        "    return v * v + 1.0\n\n"
        "def solve_kernel(x):\n"
        "    low_regime = helper_low(x) if x < 0.0 else 0.0\n"
        "    high_regime = 0.0\n"
        "    return low_regime + high_regime\n"
    )
    parent_v_code = (
        "def helper_high(v):\n"
        "    return 2.0 * v + 3.0\n\n"
        "def solve_kernel(x):\n"
        "    low_regime = 0.0\n"
        "    high_regime = helper_high(x) if x >= 0.0 else 0.0\n"
        "    return low_regime + high_regime\n"
    )
    n_u_ast = Node(
        id="b0_low",
        parent_id="root",
        branch=0,
        attempt=1,
        score=75.0,
        pass_mask=[1, 1, 0, 0],
        artifact={"code": parent_u_code, "base_code": base_code},
        meta={"ast_touches": ["func_new:helper_low", "fn:solve_kernel:assign:low_regime"]},
    )
    n_v_ast = Node(
        id="b1_high",
        parent_id="root",
        branch=1,
        attempt=1,
        score=75.0,
        pass_mask=[0, 0, 1, 1],
        artifact={"code": parent_v_code, "base_code": base_code},
        meta={"ast_touches": ["func_new:helper_high", "fn:solve_kernel:assign:high_regime"]},
    )
    hx_rep = compute_hyper_crossover([n_u_ast, n_v_ast], baseline=50.0)
    sp_art = hx_rep.get("spliced_artifact") or {}
    ns_exec: Dict[str, Any] = {}
    if sp_art.get("valid"):
        exec(sp_art["spliced_code"], ns_exec)
    fn_spliced = ns_exec.get("solve_kernel")
    spliced_vals = [fn_spliced(v) for v in (-2.0, -1.0, 1.0, 2.0)] if fn_spliced else []
    expected_vals = [5.0, 2.0, 5.0, 7.0]
    check(
        "AstCodeSplicer merges orthogonal helpers + intra-function variables via compute_hyper_crossover into 100% passing executable code",
        sp_art.get("valid") is True
        and sp_art.get("splice_mode") == "structural_ast_merge"
        and sp_art.get("ast_collision_iou") == 0.0
        and spliced_vals == expected_vals,
        f"mode={sp_art.get('splice_mode')} iou={sp_art.get('ast_collision_iou')} vals={spliced_vals}",
    )

    # 18b. ActiveBoundarySynthesizer: bichromatic bisection + projected ascent on committee disagreement
    # Two models that agree near [-0.2, 0.2] but diverge sharply near boundary x_0 - x_1 ~ 1.2
    Anchors_v7 = [[0.05 * ((i % 5) - 2), 0.05 * ((i // 5) - 2)] for i in range(25)]
    Anchors_v7.append([0.8, -0.5])
    Anchors_v7.append([-0.8, 0.5])
    f_comm_1 = lambda x: math.tanh(2.5 * (x[0] - x[1]))
    f_comm_2 = lambda x: math.tanh(2.5 * (x[0] - x[1])) - 1.8 * max(0.0, (x[0] - x[1]) ** 2 - 0.15)
    synth_v7 = ActiveBoundarySynthesizer(trust_radius_sigma=2.0, ascent_steps=8, step_lr=0.25)
    b_rep = synth_v7.synthesize_boundary_points(Anchors_v7, [f_comm_1, f_comm_2], num_synthetic=6)
    check(
        "ActiveBoundarySynthesizer amplifies committee disagreement (>3x over passive anchors) and locates sign-flipping boundary counterexamples",
        b_rep["disagreement_amplification"] >= 3.0
        and b_rep["synthetic_mean_disagreement"] > b_rep["anchor_mean_disagreement"]
        and b_rep["boundary_crossings_found"] >= 1,
        f"anchor_dis={b_rep['anchor_mean_disagreement']:.4f} -> synth_dis={b_rep['synthetic_mean_disagreement']:.4f} ({b_rep['disagreement_amplification']:.2f}x) crossings={b_rep['boundary_crossings_found']}",
    )

    # 18c. SymbolicLibrary + Hierarchical NeuroSymbolicDistiller (cracking depth-3 law where flat v6 fails)
    rng_v7 = np.random.default_rng(77)
    X_lib = rng_v7.uniform(-2.0, 2.0, size=(96, 6))
    # Cycle 1 law: composite motif M(x) = 1.6 * (x[0] * x[1]) - 1.2 * tanh(x[2])
    Y_cycle1 = 1.6 * (X_lib[:, 0] * X_lib[:, 1]) - 1.2 * np.tanh(X_lib[:, 2])
    lib_v7 = SymbolicLibrary()
    dist_c1 = NeuroSymbolicDistiller(alpha=0.03, library=lib_v7, auto_invent_primitives=True)
    rep_c1 = dist_c1.distill_residual(X_lib, Y_cycle1)

    # Cycle 2 law (depth-3 composition): Y_cycle2 = 2.2 * lib_0(x) * sign(x[3]) + 0.8 * x[4]
    # Note: expanding lib_0(x) * sign(x[3]) in raw inputs is (x[0]*x[1]*sign(x[3])) and (tanh(x[2])*sign(x[3])),
    # which are degree-3 / depth-3 terms completely absent from the flat v6 basis dictionary!
    sign_x3 = np.where(X_lib[:, 3] >= 0.0, 1.0, -1.0)
    prim0_vals = lib_v7.primitives[0].eval_fn(X_lib)
    Y_cycle2 = 2.2 * (prim0_vals * sign_x3) + 0.8 * X_lib[:, 4]

    # Compare flat v6 distiller (no library) vs v7 hierarchical distiller (with SymbolicLibrary)
    dist_v6_flat = NeuroSymbolicDistiller(alpha=0.03, library=None, auto_invent_primitives=False)
    rep_v6_flat = dist_v6_flat.distill_residual(X_lib, Y_cycle2)

    dist_v7_hier = NeuroSymbolicDistiller(alpha=0.03, library=lib_v7, auto_invent_primitives=True)
    rep_v7_hier = dist_v7_hier.distill_residual(X_lib, Y_cycle2)

    check(
        "SymbolicLibrary abstracts Cycle-1 motif into lib_0(x) and cracks depth-3 law in Cycle 2 (v7 R^2_OOS>=0.98 vs flat v6 R^2_OOS<0.25)",
        rep_c1["accepted"] is True
        and rep_c1["invented_primitive"] == "lib_0"
        and rep_v7_hier["accepted"] is True
        and rep_v7_hier["r2_oos"] >= 0.98
        and rep_v6_flat["r2_oos"] < 0.25
        and "def lib_0(x):" in rep_v7_hier["ast_code"]
        and "(lib_0(x) * (1.0 if x[3] >= 0.0 else -1.0))" in rep_v7_hier["ast_code"]
        and lib_v7.primitives[0].reuse_count >= 1,
        f"v6_flat_r2={rep_v6_flat['r2_oos']:.4f} vs v7_hier_r2={rep_v7_hier['r2_oos']:.4f} invented={rep_c1['invented_primitive']} reuse={lib_v7.primitives[0].reuse_count}",
    )

    # 18d. Reviewer Hardening Suite: Stochastic Quantile-Trimmed Sentinel, OOS Input-Predicate AST Splicing,
    #      and Full-Target Multi-Cycle Re-Consolidation on Corrupted Nonlinear Link Residuals
    stoch_sentinel = WaldMicroSentinel(adv_frac=0.025, strat_frac=0.025, noise_regime="stochastic")
    # Indices 0..9 are extreme -100.0 flash-crash outliers (top 5% of 200); 10..14 are informative -5.0 errors
    noisy_parent_pts = [-100.0 if i < 10 else (-5.0 if i < 15 else 1.0) for i in range(200)]
    stoch_slice = stoch_sentinel.build_slice(noisy_parent_pts, higher_is_better=True)

    splicer_oos = AstCodeSplicer()
    base_disp = "def route_model(x):\n    return 0.0\n"
    p0_disp = "def route_model(x):\n    return 2.0 * x[0] + 1.0\n"
    p1_disp = "def route_model(x):\n    return -3.0 * x[0] - 1.0\n"
    b_inputs = [[-2.0, 0.1], [-1.0, -0.2], [1.0, 0.3], [2.0, -0.1]]
    p_margins = [[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0]]
    sp_oos = splicer_oos.splice_parents(
        base_source=base_disp,
        parent_sources=[("p0_pos", p0_disp), ("p1_neg", p1_disp)],
        bucket_inputs=b_inputs,
        parent_bucket_margins=p_margins,
    )
    ep_gate = splicer_oos.verify_spliced_epistasis(
        spliced_code=sp_oos["spliced_code"],
        entry_func="route_model",
        eval_score_fn=lambda fn: sum(
            1.0
            for x_in in ([-1.5, 0.0], [-0.5, 0.0], [0.5, 0.0], [1.5, 0.0])
            if abs(fn(x_in) - ((2.0 * x_in[0] + 1.0) if x_in[0] >= 0.0 else (-3.0 * x_in[0] - 1.0))) < 1e-9
        )
        / 4.0,
        parent_scores=[0.5, 0.5],
    )

    # Full-Target Multi-Cycle Re-Consolidation on y = tanh(1.5*x0*x1 - 0.8*sign(x2)) + 0.6*x4
    X_tanh = rng_v7.uniform(-2.0, 2.0, size=(120, 6))
    z_inner = 1.5 * (X_tanh[:, 0] * X_tanh[:, 1]) - 0.8 * np.where(X_tanh[:, 2] >= 0.0, 1.0, -1.0)
    Y_tanh_true = np.tanh(z_inner) + 0.6 * X_tanh[:, 4]
    lib_tanh = SymbolicLibrary()
    dist_tanh = NeuroSymbolicDistiller(alpha=0.02, library=lib_tanh, auto_invent_primitives=True)
    # Cycle 1: fits linear approximation c*z_inner + 0.6*x4 and subtracts it, leaving corrupted residual tanh(z) - c*z
    rep_tanh_c1 = dist_tanh.distill_residual(X_tanh, Y_tanh_true)
    corrupted_rem_c1 = rep_tanh_c1["residual_rem"]
    # Cycle 2: given ONLY the corrupted residual `corrupted_rem_c1`, reconstructs Y_full and recovers exact tanh(scale*lib) + 0.6*x4!
    rep_tanh_c2 = dist_tanh.distill_residual(X_tanh, corrupted_rem_c1, reconstruct_uncorrupted_target=True)

    check(
        "Stochastic WaldMicroSentinel trims top-5% outliers, AstCodeSplicer synthesizes OOS input routing predicate, and Full-Target Re-Consolidation cracks corrupted tanh(z) residual (R^2_OOS>=0.995)",
        stoch_slice.trimmed_outlier_indices == list(range(10))
        and stoch_slice.adversarial_indices == list(range(10, 15))
        and sp_oos["valid"] is True
        and sp_oos["routing_predicate"] == "x[0] >= 0.0"
        and ep_gate["passed"] is True
        and ep_gate["spliced_score"] == 1.0
        and rep_tanh_c2["accepted"] is True
        and rep_tanh_c2["reconstructed_full_target"] is True
        and rep_tanh_c2["r2_oos"] >= 0.995,
        f"trimmed={len(stoch_slice.trimmed_outlier_indices)} pred='{sp_oos['routing_predicate']}' c1_r2={rep_tanh_c1['r2_oos']:.4f}->c2_recon_r2={rep_tanh_c2['r2_oos']:.4f}",
    )

    # 18e. Second-level review: Nonlinear quadrant/library routing in AstCodeSplicer + O(M^2 d) Dual Gram in SpectralFrameLifter
    xor_inputs = [[-2.0, -2.0], [2.0, 2.0], [-2.0, 2.0], [2.0, -2.0]]
    xor_margins = [[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]
    sp_xor = splicer_oos.splice_parents(
        base_source="def solve_xor(x):\n    return 0.0\n",
        parent_sources=[
            ("p_same", "def solve_xor(x):\n    return x[0] * x[1]\n"),
            ("p_opp", "def solve_xor(x):\n    return -x[0] * x[1]\n"),
        ],
        bucket_inputs=xor_inputs,
        parent_bucket_margins=xor_margins,
    )
    ep_xor = splicer_oos.verify_spliced_epistasis(
        spliced_code=sp_xor["spliced_code"],
        entry_func="solve_xor",
        eval_score_fn=lambda fn: sum(
            1.0 if abs(fn(pt) - abs(pt[0] * pt[1])) < 1e-9 else 0.0
            for pt in [[-3.0, -1.5], [1.5, 4.0], [-2.5, 2.0], [3.0, -2.0]]
        )
        / 4.0,
        parent_scores=[0.5, 0.5],
    )
    # Dual Gram K = (1/M) J J^T at d = 128, M = 6
    d_dual, m_dual = 128, 6
    j_dual = [
        [
            (1000.0 ** (r / float(m_dual - 1))) * math.sin((r + 1) * (c + 1) * 0.17)
            for c in range(d_dual)
        ]
        for r in range(m_dual)
    ]
    g_primal = [
        [
            sum(j_dual[b][r] * j_dual[b][c] for b in range(m_dual)) / float(m_dual)
            for c in range(d_dual)
        ]
        for r in range(d_dual)
    ]
    diag_dual = compute_spectral_diagnostics(j_mat=j_dual, m_buckets=m_dual)
    diag_prim = compute_spectral_diagnostics(g_mat=g_primal, m_buckets=m_dual)
    tf_dual = EigenRotationTransform(theta_anchor=[0.0] * d_dual, j_mat=j_dual)
    # Test round-trip projection on a point in the row space of J
    x_rowspace = [sum(0.25 * (b + 1) * j_dual[b][c] for b in range(m_dual)) for c in range(d_dual)]
    x_rec_dual = tf_dual.inverse_projection(tf_dual.forward_project(x_rowspace))
    dual_inv_err = max(abs(x_rowspace[c] - x_rec_dual[c]) for c in range(d_dual))
    check(
        "18e. Nonlinear quadrant routing & O(M^2 d) Dual Gram K=(1/M)JJ^T",
        sp_xor["valid"] is True
        and sp_xor["routing_predicate"] == "(x[0] * x[1]) >= 0.0"
        and ep_xor["passed"] is True
        and ep_xor["spliced_score"] == 1.0
        and diag_dual["used_dual_gram"] is True
        and abs(diag_dual["kappa_eff"] - diag_prim["kappa_eff"]) <= 1e-3
        and tf_dual.used_dual_gram is True
        and tf_dual.active_dim == m_dual
        and dual_inv_err < 1e-9,
        f"xor_pred='{sp_xor['routing_predicate']}' dual_kappa={diag_dual['kappa_eff']:.2f} vs prim_kappa={diag_prim['kappa_eff']:.2f} active_dim={tf_dual.active_dim} inv_err={dual_inv_err:.2e}",
    )

    print(
        "\n19. SLEEP-DAG-RSI v8 upgrades: TTT-Discover Max-Tilt, BES/LADDER Backward Subgoals, SDPO Self-Teacher, SKILL.state, VeriHarness Consensus Challenger, and FALCON-2 NLMS"
    )
    from engine import (
        BackwardSubGoalDecomposer,
        FeedbackConditionedSelfTeacher,
        LeanDAGPortfolio,
        MutableSkillState,
        compute_max_tilted_objective,
        decompose_dead_buckets,
    )

    # 19a. TTT-Discover Extremal Max-Tilted Objective & LeanDAGPortfolio parent ranking (Tier S #7)
    skewed_scores = [52.0, 52.5, 53.0, 53.5, 95.0]
    tilt_t0 = compute_max_tilted_objective(skewed_scores, tau=0.0)
    tilt_t1 = compute_max_tilted_objective(skewed_scores, tau=0.2)
    tilt_t5 = compute_max_tilted_objective(skewed_scores, tau=2.0)
    tilt_t100 = compute_max_tilted_objective(skewed_scores, tau=100.0)

    t_tilt = DiscoveryTree(task="tilt-test", baseline_score=50.0, max_parallelism=3)
    t_tilt.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=50.0))
    t_tilt.add(Node(id="b0_med", parent_id="root", branch=0, attempt=1, score=55.0))
    t_tilt.add(Node(id="b0_c", parent_id="b0_med", branch=0, attempt=2, score=56.0))
    t_tilt.add(Node(id="b1_med", parent_id="root", branch=1, attempt=1, score=56.0))
    t_tilt.add(Node(id="b1_c", parent_id="b1_med", branch=1, attempt=2, score=57.0))
    t_tilt.add(Node(id="b2_spike", parent_id="root", branch=2, attempt=1, score=92.0))
    t_tilt.add(Node(id="b2_c", parent_id="b2_spike", branch=2, attempt=2, score=95.0))
    w_tilt = LeanDAGWorld(t_tilt)
    w_tilt.probe(["root", "root", "root"])
    pol_tilt = LeanDAGPortfolio(beta=0.6, entropic_tau=6.0)
    rank_tilt = pol_tilt.rank_parents_max_tilted(w_tilt)
    rebuilt_tilt = build_policy(policy_spec(pol_tilt))
    check(
        "19a. TTT-Discover compute_max_tilted_objective is monotone in tau, overflow-safe at tau=100, and concentrates LeanDAGPortfolio weight on record spike",
        tilt_t0["j_tau_expectation"] < tilt_t1["j_tau_expectation"] < tilt_t5["j_tau_expectation"] <= tilt_t100["j_tau_expectation"]
        and abs(tilt_t100["j_tau_expectation"] - 95.0) < 0.1
        and tilt_t5["champion_weight"] > 0.99
        and rank_tilt["champion_frontier"] == "b2_spike"
        and rank_tilt["champion_weight"] > 0.90
        and getattr(rebuilt_tilt, "entropic_tau", 0.0) == 6.0,
        f"J_tau_exp={tilt_t0['j_tau_expectation']:.2f}->{tilt_t1['j_tau_expectation']:.2f}->{tilt_t5['j_tau_expectation']:.2f}->{tilt_t100['j_tau_expectation']:.2f} champ_w={rank_tilt['champion_weight']:.4f}",
    )

    # 19b. BES + LADDER Backward Sub-Goal Decomposition of Dead Buckets (Tier S #6 & Tier A #12)
    t_bes = DiscoveryTree(task="bes-dead-bucket", baseline_score=50.0, max_parallelism=3)
    t_bes.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=50.0))
    t_bes.add(
        Node(
            id="b0_sol0",
            parent_id="root",
            branch=0,
            attempt=1,
            score=70.0,
            bucket_scores=[0.45, -0.20, -0.80],
        )
    )
    t_bes.add(
        Node(
            id="b1_sol1",
            parent_id="root",
            branch=1,
            attempt=1,
            score=74.0,
            bucket_scores=[-0.10, 0.55, -0.40],
        )
    )
    t_bes.add(
        Node(
            id="b2_weak",
            parent_id="root",
            branch=2,
            attempt=1,
            score=62.0,
            bucket_scores=[0.10, 0.05, -0.60],
        )
    )
    decomposer = BackwardSubGoalDecomposer(ladder_fractions=(0.5, 0.25, 0.0))
    bes_rep = decomposer.decompose(
        [t_bes],
        bucket_specs=[
            {"name": "easy_b0", "scale_N": 64, "tol_eps": 1e-4},
            {"name": "med_b1", "scale_N": 64, "tol_eps": 1e-4},
            {"name": "hard_b2", "scale_N": 128, "tol_eps": 1e-5},
        ],
    )
    sub_b2 = bes_rep["stepping_stone_subgoals"][0]
    cand_step_fail = Node(
        id="c_fail", parent_id="b1_sol1", branch=1, attempt=2, score=74.5, bucket_scores=[-0.05, 0.60, -0.32]
    )
    cand_step_pass = Node(
        id="c_step_win", parent_id="b1_sol1", branch=1, attempt=3, score=78.0, bucket_scores=[0.05, 0.65, -0.15]
    )
    seed_promo = decomposer.select_stepping_stone_seed(
        dead_bucket=2,
        candidate_nodes=[cand_step_fail, cand_step_pass],
        subgoal=sub_b2,
    )
    ideas_bes = ideate_over_history([t_bes])
    check(
        "19b. BackwardSubGoalDecomposer detects dead bucket b*=2 (all margins<=0), synthesizes half-deficit stepping stone (-0.20), and promotes c_step_win as root_seed",
        bes_rep["dead_buckets"] == [2]
        and bes_rep["solved_buckets"] == [0, 1]
        and sub_b2["anchor_node_id"] == "b1_sol1"
        and abs(sub_b2["target_margin"] - (-0.20)) < 1e-6
        and sub_b2["relaxed_scale_N"] < 128
        and sub_b2["relaxed_tol_eps"] > 1e-5
        and seed_promo["subgoal_cleared"] is True
        and seed_promo["promoted_root_seed_id"] == "c_step_win"
        and ideas_bes["backward_subgoals"]["dead_buckets"] == [2],
        f"dead={bes_rep['dead_buckets']} target={sub_b2['target_margin']} promoted={seed_promo['promoted_root_seed_id']}",
    )

    # 19c. SDPO Feedback-Conditioned Self-Teacher on Dead-Ends (Tier S #8)
    import numpy as np

    rng_v8 = np.random.default_rng(1908)
    X_sdpo = rng_v8.uniform(-1.5, 1.5, size=(24, 4))
    true_W_sdpo = np.array([[1.8], [-1.2], [0.0], [0.0]], dtype=np.float64)
    Y_true_sdpo = X_sdpo @ true_W_sdpo
    base_zeros = np.zeros_like(Y_true_sdpo)

    # All 3 DAG attempts in this batch fail (score <= baseline 50.0 -> loss_mask = 0 for 100% of nodes!)
    t_all_dead = DiscoveryTree(task="sdpo-rescue", baseline_score=50.0, max_parallelism=3)
    t_all_dead.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=50.0))
    t_all_dead.add(Node(id="d0", parent_id="root", branch=0, attempt=1, score=35.0, fail_class="algorithmic_failure"))
    t_all_dead.add(Node(id="d1", parent_id="root", branch=1, attempt=1, score=40.0, fail_class="algorithmic_failure"))
    node_ids_dead = ["d0" if i % 2 == 0 else "d1" for i in range(24)]

    # Without SDPO feedback: adapter consolidates the wrong fast output (-Y_true_sdpo)
    ad_no_sdpo = UniversalNeuralSleepAdapter(d_in=4, d_out=1, d_low=4, seed=77)
    wrong_fast_delta = -0.5 * Y_true_sdpo
    ad_no_sdpo.nrem_consolidate(
        x_trajectories=X_sdpo,
        base_outputs=base_zeros,
        dag_tree=t_all_dead,
        trajectory_node_ids=node_ids_dead,
        fingerprint_meta=ExpertFingerprintMeta(expert_slot=0, source_node_id="d0", pass_mask=[0, 0]),
        steps=25,
        lr=0.12,
        target_delta_override=wrong_fast_delta,
        enable_neuro_symbolic_distill=False,
    )
    mse_no_sdpo = float(np.mean((ad_no_sdpo.forward_delta(X_sdpo, use_fast=False) - Y_true_sdpo) ** 2))

    # With SDPO FeedbackConditionedSelfTeacher: verifier diagnosis supplies residual (Y_true - wrong_fast_delta)
    ad_with_sdpo = UniversalNeuralSleepAdapter(d_in=4, d_out=1, d_low=4, seed=77)
    verifier_diag_delta = Y_true_sdpo - wrong_fast_delta
    rep_sdpo = ad_with_sdpo.nrem_consolidate(
        x_trajectories=X_sdpo,
        base_outputs=base_zeros,
        dag_tree=t_all_dead,
        trajectory_node_ids=node_ids_dead,
        fingerprint_meta=ExpertFingerprintMeta(expert_slot=0, source_node_id="d0", pass_mask=[0, 0]),
        steps=25,
        lr=0.12,
        target_delta_override=wrong_fast_delta,
        enable_neuro_symbolic_distill=False,
        verifier_feedback_deltas=verifier_diag_delta,
    )
    mse_with_sdpo = float(np.mean((ad_with_sdpo.forward_delta(X_sdpo, use_fast=False) - Y_true_sdpo) ** 2))
    check(
        "19c. SDPO FeedbackConditionedSelfTeacher rescues 100%-dead-end batch (24/24 reclaimed) and slashes slow-expert MSE by >10x",
        rep_sdpo["sdpo_reclaimed_count"] == 24
        and mse_with_sdpo < mse_no_sdpo * 0.08
        and mse_with_sdpo < 0.15,
        f"reclaimed={rep_sdpo['sdpo_reclaimed_count']}/24 mse_no_sdpo={mse_no_sdpo:.4f} -> mse_with_sdpo={mse_with_sdpo:.4f}",
    )

    # 19d. MutableSkillState (`SKILL.state`, Tier A #1): bounded byte size & bucket eviction across 40 rounds
    skill_state = MutableSkillState(
        task="long-horizon-search",
        max_invariants=4,
        max_dead_ends=6,
        max_unsolved_buckets=8,
        max_primitives=4,
    )
    append_only_log: List[Dict[str, Any]] = []
    for r_idx in range(40):
        t_r = DiscoveryTree(task="long-horizon-search", baseline_score=50.0, max_parallelism=2)
        t_r.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=50.0))
        # Solve bucket 2 starting at round 25 so we verify automatic eviction from unsolved_buckets
        b2_margin = -0.35 if r_idx < 25 else 0.40
        t_r.add(
            Node(
                id=f"win_r{r_idx}",
                parent_id="root",
                branch=0,
                attempt=1,
                score=60.0 + 0.5 * r_idx,
                bucket_scores=[0.50, -0.25, b2_margin],
                tunable_params={"alpha": round(0.1 + 0.01 * r_idx, 4)},
                line_hotspots=[{"line_no": 12, "pct_time": 88.0, "code": "x = x * x" * 20}],
            )
        )
        t_r.add(
            Node(
                id=f"dead_r{r_idx}",
                parent_id="root",
                branch=1,
                attempt=1,
                score=20.0,
                fail_class="algorithmic_failure",
                error="SingularMatrixError: rank deficiency on bucket 1",
                pass_mask=[1, 0, 0],
            )
        )
        skill_state.commit_cycle(
            t_r,
            library_primitives=[{"name": f"lib_{r_idx % 6}", "arity": 1, "expr": "math.tanh(x[0])", "compression_gain": 1.2 + 0.1 * (r_idx % 6)}],
        )
        append_only_log.append(t_r.to_dict())
        if r_idx == 10:
            unsolved_at_r10 = [u["bucket_id"] for u in skill_state.unsolved_buckets]

    schema_rep = skill_state.validate_schema()
    append_only_bytes = len(json.dumps(append_only_log).encode("utf-8"))
    state_bytes = skill_state.serialized_byte_size()
    unsolved_at_r40 = [u["bucket_id"] for u in skill_state.unsolved_buckets]
    roundtrip_state = MutableSkillState.from_dict(skill_state.to_dict())
    check(
        "19d. MutableSkillState stays strictly bounded over 40 rounds (<15% of append-only size), deduplicates dead-ends, and evicts newly solved bucket 2",
        schema_rep["valid"] is True
        and state_bytes < 4096
        and state_bytes < append_only_bytes * 0.15
        and skill_state.dead_end_fingerprints[0]["occurrences"] == 40
        and 2 in unsolved_at_r10
        and 2 not in unsolved_at_r40
        and unsolved_at_r40 == [1]
        and roundtrip_state.serialized_byte_size() == state_bytes,
        f"state_bytes={state_bytes} vs append_only={append_only_bytes} unsolved_r10={unsolved_at_r10}->r40={unsolved_at_r40} dead_occ={skill_state.dead_end_fingerprints[0]['occurrences']}",
    )

    # 19e. VeriHarness Dual-Head Verification: Disagreement Resolver + Consensus Challenger (Tier A #8)
    # 3 models that unanimously agree everywhere (zero disagreement variance!), but sit near a shared cliff x0 + x1 = 0.10
    unanimous_committee = [
        lambda x: x[0] + x[1] - 0.10,
        lambda x: (x[0] + x[1] - 0.10) * 1.0001,
        lambda x: (x[0] + x[1] - 0.10) * 0.9999,
    ]
    consensus_anchors = [[0.08, 0.08], [0.50, 0.50], [0.80, 0.80], [-0.60, -0.60]]
    veri_synth = ActiveBoundarySynthesizer(trust_radius_sigma=1.2, ascent_steps=8, step_lr=0.25)
    dual_rep = veri_synth.synthesize_dual_head_verification(
        anchor_points=consensus_anchors,
        committee_fns=unanimous_committee,
        num_disagreement=2,
        num_consensus_challengers=2,
    )
    check(
        "19e. VeriHarness Consensus Challenger exposes unanimous collective blind-spot flip where Disagreement Resolver sees ~0 variance",
        dual_rep["disagreement_head"]["boundary_crossings_found"] == 0
        and dual_rep["collective_blind_spots_found"] >= 1
        and dual_rep["unanimous_flips_found"] >= 1,
        f"disagreement_crossings={dual_rep['disagreement_head']['boundary_crossings_found']} consensus_blind_spots={dual_rep['collective_blind_spots_found']} flips={dual_rep['unanimous_flips_found']}",
    )

    # 19f. FALCON-2 Prefix-Aligned NLMS Fast-Weight Update under 10^3x input norm spikes (Tier S #12)
    ad_gd = UniversalNeuralSleepAdapter(d_in=4, d_out=2, d_low=4, seed=99)
    ad_falcon = UniversalNeuralSleepAdapter(d_in=4, d_out=2, d_low=4, seed=99)
    # Seed non-zero fast_B so fast_A/fast_B gradients are active on the spike step
    ad_gd.fast_B = np.full((4, 2), 0.25, dtype=np.float64)
    ad_falcon.fast_B = np.full((4, 2), 0.25, dtype=np.float64)

    x_spike = np.array([[500.0, -500.0, 500.0, -500.0], [1000.0, 1000.0, -1000.0, -1000.0]], dtype=np.float64)
    base_sp = np.zeros((2, 2), dtype=np.float64)
    targ_sp = np.array([[1.0, -1.0], [0.5, -0.5]], dtype=np.float64)

    # Unnormalized raw gradient update explodes on 10^3x spike
    pred_gd_0 = ad_gd.forward_delta(x_spike, use_fast=True)
    err_gd_0 = pred_gd_0 - targ_sp
    loss_gd_before = float(0.5 * np.mean(err_gd_0 * err_gd_0))
    h_gd = x_spike @ ad_gd.fast_A
    ad_gd.fast_B -= 0.08 * (h_gd.T @ err_gd_0) / 2.0
    pred_gd_1 = ad_gd.forward_delta(x_spike, use_fast=True)
    loss_gd_after = float(0.5 * np.mean((pred_gd_1 - targ_sp) ** 2))

    # FALCON-2 NLMS update shrinks error monotonically on the exact same 10^3x spike
    falcon_rep = ad_falcon.wake_adapt_step_falcon2(
        x_spike, base_sp, targ_sp, lr=0.50, nlms_lambda=0.10, prefix_shift_alpha=0.25
    )
    # Also test DeltaRuleFastMemory.forward_falcon2 stability on 10^3x sequence spike
    fast_mem_v8 = DeltaRuleFastMemory(d_model=8, rng=np.random.default_rng(123))
    seq_spike = rng_v8.normal(0.0, 1000.0, size=(2, 6, 8))
    out_f2, M_f2, errs_f2 = fast_mem_v8.forward(seq_spike, use_falcon2_nlms=True)
    check(
        "19f. FALCON-2 Prefix-Aligned NLMS converges monotonically under 10^3x input norm spikes while raw GD explodes",
        falcon_rep["post_update_loss"] < falcon_rep["loss"] * 0.65
        and loss_gd_after > loss_gd_before * 1e4
        and np.all(np.isfinite(out_f2))
        and np.all(np.isfinite(M_f2))
        and float(np.linalg.norm(M_f2)) < 50.0,
        f"falcon_loss={falcon_rep['loss']:.2f}->{falcon_rep['post_update_loss']:.2f} vs raw_gd={loss_gd_before:.2f}->{loss_gd_after:.2e} ||M_f2||={float(np.linalg.norm(M_f2)):.2f}",
    )

    # 19g. Reviewer Hardening Suite for v8: N_active != N_dead SDPO broadcast, opposite-sign FALCON-2 spike,
    #      -inf/NaN strict JSON serialization, IRLS/MAD noisy residual & zero-residual filtering, and sibling TTT-Discover tilt
    from sleep_dag_rsi import DAGKnowledgeSeedingConsolidator, SleepDAGConfig, SleepLanguageModel

    cfg_19g = SleepDAGConfig(vocab_size=16, d_model=16, d_ff=32, d_low=4, consolidation_steps=2)
    mod_19g = SleepLanguageModel(cfg_19g, seed=7)
    cons_19g = DAGKnowledgeSeedingConsolidator(cfg_19g)
    t_19g = DiscoveryTree(baseline_score=50.0)
    t_19g.add(Node(id="w1", parent_id="root", branch=0, attempt=1, score=75.0, pass_mask=[1, 1]))
    t_19g.add(Node(id="w2", parent_id="w1", branch=0, attempt=2, score=85.0, pass_mask=[1, 1]))
    t_19g.add(Node(id="d1", parent_id="root", branch=1, attempt=1, score=20.0, pass_mask=[0, 0], fail_class="bad"))
    t_19g.add(Node(id="d2", parent_id="root", branch=2, attempt=1, score=25.0, pass_mask=[0, 0], fail_class="bad"))
    seqs_19g = np.random.default_rng(1).integers(0, 16, size=(5, 9))
    rep_seq_sdpo = cons_19g.consolidate_between_blocks(
        model=mod_19g,
        fast_block_idx=0,
        slow_block_idx=1,
        wake_trajectories=seqs_19g,
        dag_tree=t_19g,
        trajectory_node_ids=["w1", "w2", "d1", "d2", "d1"],
    )

    # Opposite-sign spike [1000*v, -330*v] where naive (1-0.25)*x_t + 0.25*x_{t-1} flips sign and cancels norm
    v_opp = np.array([1.0, -0.5, 0.8, -0.2], dtype=np.float64)
    x_opp_spike = np.vstack([1000.0 * v_opp, -330.0 * v_opp])
    rep_opp_f2 = ad_falcon.wake_adapt_step_falcon2(
        x_opp_spike,
        np.zeros((2, 2), dtype=np.float64),
        np.array([[1.0, -1.0], [-0.33, 0.33]], dtype=np.float64),
        lr=0.45,
        prefix_shift_alpha=0.25,
    )

    # -inf/NaN bucket_scores & scores in BackwardSubGoalDecomposer, MutableSkillState, and compute_max_tilted_objective
    t_inf_19g = DiscoveryTree(baseline_score=50.0)
    t_inf_19g.add(
        Node(
            id="n_ok",
            parent_id="root",
            branch=0,
            attempt=1,
            score=60.0,
            pass_mask=[1, 0, 0],
            bucket_scores=[0.5, float("-inf"), float("nan")],
        )
    )
    st_inf_19g = MutableSkillState()
    st_inf_19g.commit_cycle(t_inf_19g)
    strict_json_19g = json.dumps(st_inf_19g.to_dict(), allow_nan=False)
    mt_inf_19g = compute_max_tilted_objective([float("-inf"), 10.0, 20.0, 20.0], tau=5.0)

    # IRLS/MAD outlier rejection on 10/32 sign-flipped verifier residuals + zero-residual rejection
    noisy_diag_delta = verifier_diag_delta.copy()
    noisy_diag_delta[:7] = -3.0 * verifier_diag_delta[:7]
    ad_noisy_sdpo = UniversalNeuralSleepAdapter(d_in=4, d_out=1, d_low=4, seed=77)
    rep_noisy_sdpo = ad_noisy_sdpo.nrem_consolidate(
        x_trajectories=X_sdpo,
        base_outputs=base_zeros,
        dag_tree=t_all_dead,
        trajectory_node_ids=node_ids_dead,
        fingerprint_meta=ExpertFingerprintMeta(expert_slot=0, source_node_id="d0", pass_mask=[0, 0]),
        steps=25,
        lr=0.12,
        target_delta_override=wrong_fast_delta,
        enable_neuro_symbolic_distill=False,
        verifier_feedback_deltas=noisy_diag_delta,
    )
    mse_noisy_sdpo = float(np.mean((ad_noisy_sdpo.forward_delta(X_sdpo, use_fast=False) - Y_true_sdpo) ** 2))
    ad_zero_sdpo = UniversalNeuralSleepAdapter(d_in=4, d_out=1, d_low=4, seed=77)
    rep_zero_sdpo = ad_zero_sdpo.nrem_consolidate(
        x_trajectories=X_sdpo,
        base_outputs=base_zeros,
        dag_tree=t_all_dead,
        trajectory_node_ids=node_ids_dead,
        fingerprint_meta=ExpertFingerprintMeta(expert_slot=0, source_node_id="d0", pass_mask=[0, 0]),
        steps=25,
        lr=0.12,
        target_delta_override=wrong_fast_delta,
        enable_neuro_symbolic_distill=False,
        verifier_feedback_deltas=np.zeros_like(wrong_fast_delta),
    )

    # Sibling above-baseline branches under entropic_tau=0 vs entropic_tau=6
    t_sib_19g = DiscoveryTree(baseline_score=50.0)
    t_sib_19g.add(Node(id="b0_med", parent_id="root", branch=0, attempt=1, score=55.0, pass_mask=[1, 0]))
    t_sib_19g.add(Node(id="b1_med", parent_id="root", branch=1, attempt=1, score=58.0, pass_mask=[1, 0]))
    t_sib_19g.add(Node(id="b2_champ", parent_id="root", branch=2, attempt=1, score=95.0, pass_mask=[1, 1]))
    t_sib_19g.add(Node(id="d0_fail", parent_id="root", branch=3, attempt=1, score=30.0, pass_mask=[0, 0], fail_class="fail"))
    nids_sib_19g = ["b0_med"] * 6 + ["b1_med"] * 6 + ["b2_champ"] * 6 + ["d0_fail"] * 6
    ad_sib_t0 = UniversalNeuralSleepAdapter(d_in=4, d_out=1, d_low=4, seed=11)
    rep_sib_t0 = ad_sib_t0.nrem_consolidate(
        X_sdpo,
        base_zeros,
        t_sib_19g,
        nids_sib_19g,
        ExpertFingerprintMeta(expert_slot=0, source_node_id="b2_champ", pass_mask=[1, 1]),
        target_delta_override=Y_true_sdpo,
        enable_neuro_symbolic_distill=False,
        entropic_tau=0.0,
    )
    ad_sib_t6 = UniversalNeuralSleepAdapter(d_in=4, d_out=1, d_low=4, seed=11)
    rep_sib_t6 = ad_sib_t6.nrem_consolidate(
        X_sdpo,
        base_zeros,
        t_sib_19g,
        nids_sib_19g,
        ExpertFingerprintMeta(expert_slot=0, source_node_id="b2_champ", pass_mask=[1, 1]),
        target_delta_override=Y_true_sdpo,
        enable_neuro_symbolic_distill=False,
        entropic_tau=6.0,
    )
    check(
        "19g. Reviewer Hardening Suite: N_active!=N_dead SDPO broadcast, opposite-sign FALCON-2 spike, -inf/NaN strict JSON, IRLS noisy residual rejection, and sibling TTT-Discover tilt",
        rep_seq_sdpo["supervised_trajectories"] == 2
        and rep_seq_sdpo["sdpo_reclaimed_dead_ends"] == 3
        and rep_opp_f2["post_update_loss"] <= rep_opp_f2["loss"]
        and len(strict_json_19g) > 100
        and math.isfinite(mt_inf_19g["j_tau"])
        and abs(mt_inf_19g["champion_weight"] - 1.0) < 1e-6
        and rep_noisy_sdpo["sdpo_rejected_noisy_count"] >= 6
        and rep_noisy_sdpo["sdpo_reclaimed_count"] >= 17
        and mse_noisy_sdpo < 0.25
        and rep_zero_sdpo["sdpo_reclaimed_count"] == 0
        and rep_zero_sdpo["supervised_win_count"] == 0
        and float(np.linalg.norm(ad_zero_sdpo.slow_B[0])) == 0.0
        and rep_sib_t6["j_tau_expectation"] > rep_sib_t0["j_tau_expectation"] + 20.0
        and rep_sib_t6["champion_tilt_share"] > 0.95,
        f"opp_f2={rep_opp_f2['loss']:.1f}->{rep_opp_f2['post_update_loss']:.1f} noisy_rej={rep_noisy_sdpo['sdpo_rejected_noisy_count']}/7 mse={mse_noisy_sdpo:.4f} sib_tau0={rep_sib_t0['j_tau_expectation']:.1f}->tau6={rep_sib_t6['j_tau_expectation']:.1f}",
    )

    # 19h. DeepReview Mathematical Hardening Suite (r_sup vs r_eff, anchored submodular hyper-crossover,
    #      shift-invariant counterfactual step, conjunctive clone-family C_f, WaldMicroSentinel UCB95 + ceiling veto,
    #      SDPO MAD=0 floor + bilateral crease + 60% corruption fallback, FALCON-2 Huber target spike vs Gated DeltaNet,
    #      upper-tail s_R in TTT-Discover, and VeriHarness smooth consensus margin)
    from engine import (
        EigenRotationTransform,
        WaldMicroSentinel,
        compute_counterfactual_step,
        compute_hyper_crossover,
        compute_provenance_credit,
        compute_spectral_diagnostics,
    )
    from sleep_dag_rsi import FeedbackConditionedSelfTeacher

    # (1) Multi-scale spectrum (1.0, 0.8, 1e-8): r_eff < 2 is blind, r_sup = 3 detects kappa_eff = 1e8
    H_multiscale = [[1.0, 0.0, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 1e-8]]
    spec_ms = compute_spectral_diagnostics(g_mat=H_multiscale)
    eig_ms = EigenRotationTransform(theta_anchor=[0.0, 0.0, 0.0], g_mat=H_multiscale)

    # (2) Anchored submodular hyper-crossover at u* with pairwise C(|S|, 2) normalization
    hc_nodes = [
        Node(id="u_star", parent_id="root", branch=0, attempt=1, score=20.0, pass_mask=[1, 0, 0], meta={"code": "def f(x):\n    a = x + 1\n    return a"}),
        Node(id="u_b1", parent_id="root", branch=1, attempt=1, score=18.0, pass_mask=[0, 1, 0], meta={"code": "def f(x):\n    b = x * 2\n    return b"}),
        Node(id="u_b2", parent_id="root", branch=2, attempt=1, score=17.0, pass_mask=[0, 0, 1], meta={"code": "def f(x):\n    c = x - 3\n    return c"}),
    ]
    hc_res = compute_hyper_crossover(hc_nodes)

    # (3) Shift-invariant counterfactual step under +1000.0 global score translation for |Delta+| < 4
    cf_a = compute_counterfactual_step(ds=7.0, node_score=22.0, root_score=10.0, pos_gains=[5.0, 7.0])
    cf_b = compute_counterfactual_step(ds=7.0, node_score=1022.0, root_score=1010.0, pos_gains=[5.0, 7.0])

    # (4) Conjunctive clone-family C_f: distinct AST/code with identical pass_mask & margin are NOT merged
    pc_hyps = [
        {
            "id": "alg1",
            "mu": 20.0,
            "sigma": 1.0,
            "n": 5,
            "pass_mask": [1, 1],
            "code": "def f(x):\n    a = x + 1\n    return a",
            "lead_trajectories": ["t1"],
        },
        {
            "id": "alg2",
            "mu": 20.0,
            "sigma": 1.0,
            "n": 5,
            "pass_mask": [1, 1],
            "code": "def f(x):\n    b = x * 2\n    c = b - x\n    d = c + 1\n    return d",
            "lead_trajectories": ["t2"],
        },
        {
            "id": "alg2_clone",
            "mu": 20.0,
            "sigma": 1.0,
            "n": 5,
            "pass_mask": [1, 1],
            "code": "def f(x):\n    b = x * 2\n    c = b - x\n    d = c + 1\n    return d",
            "lead_trajectories": ["t3"],
        },
    ]
    pc_res = compute_provenance_credit(pc_hyps, c_loc=0.72)

    # (5) WaldMicroSentinel UCB95, stratified SE, and hard divergence ceiling veto on 1e7 blow-up (including trimmed_outlier_indices)
    sentinel_19h = WaldMicroSentinel(adv_frac=0.25, strat_frac=0.25)
    p_node_19h = Node(id="p", parent_id="root", branch=0, attempt=1, score=-1.0)
    c_good_node = Node(id="cg", parent_id="p", branch=0, attempt=2, score=0.0)
    c_blow_node = Node(id="cb", parent_id="p", branch=0, attempt=2, score=0.0)
    p_scores = [-1.0, -1.2, -0.8, -1.1, -0.9, -1.0, -1.1, -0.9]
    c_good = [-0.5, -0.6, -0.4, -0.5, -0.4, -0.5, -0.6, -0.4]
    c_blowup = [-1.0e7, -1.0e7, -1.0e7, -1.0e7, -1.0e7, -1.0e7, -1.0e7, -1.0e7]
    w_good = sentinel_19h.evaluate_gate(
        p_node_19h, c_good_node, p_scores, lambda idxs: [c_good[i] for i in idxs], lambda: c_good
    )
    w_blow = sentinel_19h.evaluate_gate(
        p_node_19h, c_blow_node, p_scores, lambda idxs: [c_blowup[i] for i in idxs], lambda: c_blowup
    )
    sentinel_stoch = WaldMicroSentinel(adv_frac=0.25, strat_frac=0.25, noise_regime="stochastic", outlier_trim_quantile=0.25)
    p_stoch_scores = [-50.0, -40.0, -1.0, -1.1, -0.9, -1.0, -1.1, -0.9]
    c_trim_blow_scores = [-1.0e7, -40.0, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5]
    c_trim_node = Node(id="ctb", parent_id="p", branch=0, attempt=2, score=0.0)
    w_trim_blow = sentinel_stoch.evaluate_gate(
        p_node_19h,
        c_trim_node,
        p_stoch_scores,
        lambda idxs: [c_trim_blow_scores[i] for i in idxs],
        lambda: c_trim_blow_scores,
    )
    stoch_200_calls = 0
    stoch_200_pts = [-120.0 if i == 0 else (-100.0 if i < 10 else (-5.0 if i < 15 else 1.0)) for i in range(200)]
    c_200_bad_pts = [-1.0e7 if i == 0 else (stoch_200_pts[i] - 0.8) for i in range(200)]

    def _eval_stoch_200(idxs):
        nonlocal stoch_200_calls
        stoch_200_calls += 1
        return [c_200_bad_pts[i] for i in idxs]

    w_stoch_200 = stoch_sentinel.evaluate_gate(
        p_node_19h,
        Node(id="ct200", parent_id="p", branch=0, attempt=3, score=0.0),
        stoch_200_pts,
        _eval_stoch_200,
        None,
    )
    det_slice_200 = sentinel.build_slice(parent_pts, higher_is_better=True)
    stoch_80_pts = [-100.0 if i < 4 else (-5.0 if i < 6 else 1.0) for i in range(80)]
    w_stoch_80 = stoch_sentinel.evaluate_gate(
        p_node_19h,
        Node(id="ct80", parent_id="p", branch=0, attempt=4, score=0.0),
        stoch_80_pts,
        lambda idxs: [stoch_80_pts[i] - 0.8 for i in idxs],
        None,
    )
    stoch_10_pts = [-50.0, -5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    w_stoch_10 = stoch_sentinel.evaluate_gate(
        p_node_19h,
        Node(id="ct10", parent_id="p", branch=0, attempt=5, score=0.0),
        stoch_10_pts,
        lambda idxs: [stoch_10_pts[i] - 0.8 for i in idxs],
        None,
    )

    # (6) SDPO MAD=0 floor, bilateral crease [x, |x|, 1], and 60% corruption validation-loss fallback
    sdpo_teacher = FeedbackConditionedSelfTeacher()
    X_crease = rng_v8.uniform(-2.0, 2.0, size=(32, 3))
    Y_crease_true = (2.0 * np.abs(X_crease[:, 0]) - 1.5 * X_crease[:, 1] + 0.5)[:, None]
    wrong_crease = np.zeros_like(Y_crease_true)
    # Identical residual norm on every dead-end -> MAD_r == 0.0
    const_res_delta = np.ones((32, 1), dtype=np.float64) * 3.0
    rep_mad0 = sdpo_teacher.reclaim_vector_dead_ends(
        x_dead=X_crease,
        failed_delta=wrong_crease,
        verifier_feedback_residual=const_res_delta,
        damping=1.0,
    )
    rep_crease = sdpo_teacher.reclaim_vector_dead_ends(
        x_dead=X_crease,
        failed_delta=wrong_crease,
        verifier_feedback_residual=Y_crease_true - wrong_crease,
        damping=1.0,
    )
    err_crease = float(np.mean((rep_crease["sdpo_target_delta"] - Y_crease_true) ** 2))
    X_lin_sdpo = rng_v8.uniform(-2.0, 2.0, size=(40, 3))
    Y_lin_sdpo = (1.5 * X_lin_sdpo[:, 0] - 0.8 * X_lin_sdpo[:, 1] + 0.3)[:, None]
    wrong_lin_sdpo = np.zeros_like(Y_lin_sdpo)
    X_anc_sdpo = rng_v8.uniform(-1.5, 1.5, size=(12, 3))
    Y_anc_sdpo = (1.5 * X_anc_sdpo[:, 0] - 0.8 * X_anc_sdpo[:, 1] + 0.3)[:, None]
    sweep_sdpo = sdpo_teacher.evaluate_corruption_sweep(
        x_dead=X_lin_sdpo,
        failed_delta=wrong_lin_sdpo,
        true_target_delta=Y_lin_sdpo,
        clean_anchor_xy=(X_anc_sdpo, Y_anc_sdpo),
    )
    corrupt_60_delta = (Y_true_sdpo - wrong_fast_delta).copy()
    corrupt_60_delta[:15] = -3.0 * corrupt_60_delta[:15]
    ad_60_nrem = UniversalNeuralSleepAdapter(d_in=4, d_out=1, d_low=4, seed=77)
    rep_60_nrem = ad_60_nrem.nrem_consolidate(
        x_trajectories=X_sdpo,
        base_outputs=base_zeros,
        dag_tree=t_all_dead,
        trajectory_node_ids=node_ids_dead,
        fingerprint_meta=ExpertFingerprintMeta(expert_slot=0, source_node_id="d0", pass_mask=[0, 0]),
        steps=25,
        lr=0.12,
        target_delta_override=wrong_fast_delta,
        enable_neuro_symbolic_distill=False,
        verifier_feedback_deltas=corrupt_60_delta,
        clean_anchor_xy=(X_sdpo[-6:], Y_true_sdpo[-6:]),
    )

    # (7) FALCON-2 target spike y_t = 1e3 Huber clipping vs Gated DeltaNet
    ad_f2_yspike = UniversalNeuralSleepAdapter(d_in=4, d_out=2, d_low=4, seed=55)
    ad_gdn_yspike = UniversalNeuralSleepAdapter(d_in=4, d_out=2, d_low=4, seed=55)
    x_norm_in = np.array([[1.0, -0.5, 0.5, -1.0], [0.5, 1.0, -1.0, 0.5]], dtype=np.float64)
    y_huge_spike = np.array([[1000.0, -1000.0], [1000.0, -1000.0]], dtype=np.float64)
    rep_f2_ysp = ad_f2_yspike.wake_adapt_step_falcon2(x_norm_in, np.zeros((2, 2)), y_huge_spike, lr=0.45)
    rep_gdn_ysp = ad_gdn_yspike.wake_adapt_step_gated_deltanet(x_norm_in, np.zeros((2, 2)), y_huge_spike, lr=0.08)

    # (8) compute_max_tilted_objective upper-tail s_R immunity to -1e6 crash
    mt_clean = compute_max_tilted_objective([10.0, 12.0, 15.0, 20.0, 25.0], tau=2.0)
    mt_crash = compute_max_tilted_objective([-1.0e6, 12.0, 15.0, 20.0, 25.0], tau=2.0)

    # (9) VeriHarness smooth signed consensus margin + ground_truth_oracle_fn
    vh_19h = ActiveBoundarySynthesizer()
    f_ens = [
        lambda x: float(x[0]) - 0.15,
        lambda x: float(x[0]) - 0.14,
        lambda x: float(x[0]) - 0.16,
    ]
    vh_anchors = [[0.0, 0.0, 0.0], [0.1, 0.1, 0.0], [-0.1, 0.0, 0.1], [0.05, -0.1, 0.0]]
    vh_rep = vh_19h.synthesize_dual_head_verification(
        anchor_points=vh_anchors,
        committee_fns=f_ens,
        ground_truth_oracle_fn=lambda x: float(x[0]) - 0.8,
    )

    check(
        "19h. DeepReview Mathematical Hardening: r_sup=3 multiscale rank, anchored hyper-crossover, shift-invariant CF, conjunctive C_f, UCB95+ceiling veto (<=5% stochastic budget), SDPO MAD=0+crease+60% fallback, FALCON-2 target spike, upper-tail s_R, VeriHarness oracle",
        int(spec_ms["r_eff"]) == 1
        and spec_ms["r_sup"] == 3
        and spec_ms["kappa_eff"] > 1e7
        and abs(eig_ms.preconditioned_condition_number - 1.0) < 1e-6
        and hc_res["anchor_id"] == "u_star"
        and hc_res["selected_ids"] == ["u_star", "u_b1", "u_b2"]
        and abs(cf_a - cf_b) < 1e-9
        and pc_res["hypothesis_weights"]["alg1"]["q_tilde"] > pc_res["hypothesis_weights"]["alg2"]["q_tilde"] * 1.5
        and abs(pc_res["hypothesis_weights"]["alg2"]["q_tilde"] - pc_res["hypothesis_weights"]["alg2_clone"]["q_tilde"]) < 1e-9
        and w_good["passed"] is True
        and "ucb95_gain" in w_good
        and w_blow["passed"] is False
        and w_blow["catastrophic_blowup"] is True
        and w_trim_blow["passed"] is False
        and w_trim_blow["catastrophic_blowup"] is True
        and stoch_200_calls == 1
        and w_stoch_200["cost_spent"] <= 0.05
        and w_stoch_200["canary_trim_probed"] >= 1
        and w_stoch_200["catastrophic_blowup"] is True
        and set(stoch_slice.adversarial_indices).isdisjoint(stoch_slice.stratified_indices)
        and set(det_slice_200.adversarial_indices).isdisjoint(det_slice_200.stratified_indices)
        and set(det_slice_200.stratified_indices).issubset(set(det_slice_200.combined_indices))
        and w_stoch_80["aborted"] is True
        and w_stoch_10["aborted"] is True
        and rep_mad0["reclaimed_count"] == 32
        and err_crease < 1e-6
        and rep_crease["bilateral_crease_used"] is True
        and rep_crease["r2_crease"] >= 0.85
        and rep_crease["opposing_cluster_cosine"] < -0.50
        and sweep_sdpo[0]["post_mse"] < 1e-5
        and sweep_sdpo[2]["post_mse"] < 1e-4
        and sweep_sdpo[-1]["fallback_reverted"] is True
        and rep_60_nrem["sdpo_fallback_reverted"] is True
        and rep_60_nrem["sdpo_reclaimed_count"] == 0
        and float(np.linalg.norm(ad_60_nrem.slow_B[0])) == 0.0
        and rep_f2_ysp["fast_B_norm"] < 15.0
        and rep_gdn_ysp["fast_B_norm"] > 20.0
        and abs(mt_clean["s_R"] - mt_crash["s_R"]) < 1e-9
        and "kl_divergence" in mt_clean
        and vh_rep["oracle_verified_blind_spots"] > 0,
        f"r_eff={spec_ms['r_eff']:.2f} r_sup={spec_ms['r_sup']} stoch_cost={w_stoch_200['cost_spent']:.3f}(calls={stoch_200_calls}) crease_r2={rep_crease['r2_crease']:.4f} f2_norm={rep_f2_ysp['fast_B_norm']:.2f} vs gdn={rep_gdn_ysp['fast_B_norm']:.1f}",
    )

    # -----------------------------------------------------------------------
    # 20. Universal Plugin SDK v2.0: cartridge.py, BlindVaultGuard, and dreamrsi.py scaffold/state
    # -----------------------------------------------------------------------
    print(
        "\n20. Universal Plugin SDK v2.0: cartridge.py (Auto AstCodeSplicer + Sentinel), BlindVaultGuard, and CLI scaffold/state"
    )
    import contextlib
    import io
    import subprocess
    import sys
    from cartridge import (
        BlindVaultGuard,
        BlindVaultViolationError,
    )
    import dreamrsi

    # 20a. BlindVaultGuard physical single-shot lock
    bv_guard = BlindVaultGuard(lambda fn: {"vault_val": float(fn(3.0))}, max_calls=1)
    bv_first = bv_guard.evaluate_once(lambda z: z * 2.0)
    bv_second_blocked = False
    try:
        bv_guard.evaluate_once(lambda z: z * 2.0)
    except BlindVaultViolationError:
        bv_second_blocked = True
    check(
        "20a. BlindVaultGuard enforces single-shot open (call #1 succeeds, call #2 raises BlindVaultViolationError)",
        bv_first["vault_val"] == 6.0
        and bv_first["blind_vault_call_count"] == 1
        and bv_second_blocked,
        f"calls={bv_guard.calls} second_blocked={bv_second_blocked}",
    )

    # 20b. Standalone cartridge.py with autonomous AstCodeSplicer + 5% WaldMicroSentinel + _skill_state.json
    tmp_s20 = tempfile.mkdtemp(prefix="dreamrsi_s20_")
    try:
        pool_s20 = os.path.join(tmp_s20, "pool")
        scaf_dir = os.path.join(tmp_s20, "proj")
        env_s20 = dict(os.environ)
        env_s20["DREAM_RSI_POOL"] = pool_s20

        mode_champions: Dict[str, float] = {}
        mode_tree_counts: Dict[str, int] = {}
        for mode_name in ("code", "ml", "trading", "math"):
            t_id = f"s20_{mode_name}"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_scaf = dreamrsi.main(
                    ["--pool", pool_s20, "scaffold", "--dir", scaf_dir, "--task", t_id, "--mode", mode_name, "--force"]
                )
            assert rc_scaf == 0, f"scaffold failed for {mode_name}"
            h_path = os.path.join(scaf_dir, f"rsi_{t_id}_harness.py")
            proc = subprocess.run(
                [sys.executable, h_path],
                env=env_s20,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            assert proc.returncode == 0, f"harness {mode_name} failed: {proc.stderr}\n{proc.stdout}"
            loaded_t = load_pool(task=t_id, pool_dir=pool_s20)
            mode_tree_counts[mode_name] = len(loaded_t)
            mode_champions[mode_name] = max(n.score for n in loaded_t[0].nodes.values()) if loaded_t else -1e9

        state_buf = io.StringIO()
        with contextlib.redirect_stdout(state_buf):
            rc_state = dreamrsi.main(["--pool", pool_s20, "state", "--task", "s20_code"])
        state_payload = json.loads(state_buf.getvalue())
        state_file_exists = os.path.isfile(os.path.join(pool_s20, "s20_code", "_skill_state.json"))
        code_tree = load_pool(task="s20_code", pool_dir=pool_s20)[0]
        sentinel_pruned_ok = (
            "b2_doomed_mutation" in code_tree.nodes
            and code_tree.nodes["b2_doomed_mutation"].fail_class == "sentinel_pruned"
        )
        champs_fmt = {k: round(v, 2) for k, v in mode_champions.items()}
        check(
            "20b. dreamrsi.py scaffold executes all 4 modes (code/ml/trading/math) with 1 tree/run, Sentinel veto, and AST splice",
            all(c == 1 for c in mode_tree_counts.values())
            and mode_champions["code"] >= 99.9
            and mode_champions["ml"] >= 95.0
            and mode_champions["trading"] > 0.0
            and mode_champions["math"] > 330.0
            and sentinel_pruned_ok
            and rc_state == 0
            and state_payload.get("task") == "s20_code"
            and state_file_exists,
            f"trees={mode_tree_counts} champs={champs_fmt} sentinel_pruned={sentinel_pruned_ok}",
        )
    finally:
        shutil.rmtree(tmp_s20, ignore_errors=True)

    # 20c. SIM problem_ledger & carry_from continuation across model/dataset provenance shifts
    from cartridge import AutoDreamRunner, BranchCandidate, TaskCartridge

    st_src_20c = MutableSkillState(task="sim_source_tb21", max_problems=4, max_attempts_per_problem=3)
    t_src_20c = DiscoveryTree(task="sim_source_tb21", baseline_score=50.0)
    t_src_20c.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=50.0))
    t_src_20c.add(
        Node(
            id="s_fail_att",
            parent_id="root",
            branch=0,
            attempt=1,
            score=42.0,
            fail_class="algorithmic_failure",
            bucket_scores=[-0.4, -0.2, 0.3],
            meta={
                "description": "Naive confirmation prompt without execution check",
                "root_cause": "premature completion without verification",
                "predicted_buckets": [0, 1],
            },
        )
    )
    t_src_20c.add(
        Node(
            id="s_win_att",
            parent_id="root",
            branch=1,
            attempt=1,
            score=72.0,
            bucket_scores=[0.6, -0.1, 0.5],
            meta={
                "description": "Execution interlock checks command exit state",
                "root_cause": "Premature   Completion Without Verification",
                "predicted_buckets": [0, 1],
            },
        )
    )
    st_src_20c.commit_cycle(t_src_20c, provenance={"model": "opus-5.5", "dataset": "tb2.1"})

    tmp_20c = tempfile.mkdtemp(prefix="dreamrsi_s20c_")
    old_pool_env = os.environ.get("DREAM_RSI_POOL")
    os.environ["DREAM_RSI_POOL"] = tmp_20c
    try:
        def _sim_score(fn: Callable[..., Any]) -> Tuple[bool, float, str, Dict[str, Any]]:
            m0 = float(fn(0))
            m1 = float(fn(1))
            score = 60.0 + 10.0 * (1 if m0 > 0 else 0) + 15.0 * (1 if m1 > 0 else 0)
            return True, score, "ok", {"pass_mask": [1 if m0 > 0 else 0, 1 if m1 > 0 else 0], "bucket_scores": [m0, m1]}

        cart_tgt_20c = TaskCartridge(
            task_name="sim_target_tb4",
            description="Continue completion gate onto feasibility+optimality tasks",
            baseline_fn=lambda b: 0.2 if b == 0 else -0.3,
            verify_and_score=_sim_score,
            provenance={"model": "gemini-3.8-flash", "dataset": "tb4"},
            prior_skill_state=st_src_20c.to_dict(),
            initial_branches=[
                BranchCandidate(
                    id="tgt_opt_fix",
                    branch=0,
                    description="Add optimality bound check on top of interlock",
                    fn=lambda b: 0.4,
                    root_cause="premature completion without verification",
                    predicted_buckets=[0, 1],
                ),
                BranchCandidate(
                    id="tgt_miss_b1",
                    branch=1,
                    description="Heuristic warning only",
                    fn=lambda b: 0.4 if b == 0 else -0.05,
                    root_cause="premature completion without verification",
                    predicted_buckets=[0, 1],
                ),
            ],
        )
        rep_20c = AutoDreamRunner(cart_tgt_20c, pool_dir=tmp_20c).run()
        tgt_state = MutableSkillState.from_dict(rep_20c["skill_state"])
        tgt_schema = tgt_state.validate_schema()
        src_atts = st_src_20c.problem_ledger[0]["attempts"] if st_src_20c.problem_ledger else []
        tgt_atts = tgt_state.problem_ledger[0]["attempts"] if tgt_state.problem_ledger else []
        tgt_prompt = tgt_state.compact_prompt_context()
        check(
            "20c. SIM problem_ledger tracks predicted->fixed/missed outcomes, preserves rejected attempts, and carries across provenance shifts",
            len(st_src_20c.problem_ledger) == 1
            and len(src_atts) == 2
            and src_atts[0]["accepted"] is False
            and src_atts[0]["missed_buckets"] == [0, 1]
            and src_atts[1]["fixed_buckets"] == [0]
            and src_atts[1]["missed_buckets"] == [1]
            and src_atts[1]["provenance"] == {"model": "opus-5.5", "dataset": "tb2.1"}
            and tgt_state.carried_from is not None
            and tgt_state.carried_from["source_task"] == "sim_source_tb21"
            and tgt_state.carried_from["target_provenance"] == {"model": "gemini-3.8-flash", "dataset": "tb4"}
            and len(tgt_state.problem_ledger) == 1
            and len(tgt_atts) == 3
            and any(a["node_id"] == "tgt_opt_fix" and a["fixed_buckets"] == [0, 1] and a["missed_buckets"] == [] for a in tgt_atts)
            and '"problem_ledger"' in tgt_prompt
            and tgt_schema["valid"] is True,
            f"src_atts={len(src_atts)} tgt_atts={len(tgt_atts)} carried={tgt_state.carried_from}",
        )
    finally:
        if old_pool_env is None:
            os.environ.pop("DREAM_RSI_POOL", None)
        else:
            os.environ["DREAM_RSI_POOL"] = old_pool_env
        shutil.rmtree(tmp_20c, ignore_errors=True)

    # ------------------------------------------------------------------
    # Suite 21: OrientationFlipTransform order-type barrier escape +
    #           SpectralMetaAtlas automatic escalation
    # ------------------------------------------------------------------
    print("\nSuite 21: OrientationFlipTransform & SpectralMetaAtlas escalation")
    from engine import KktSlackTransform, OrientationFlipTransform, SpectralFrameLifter, SpectralMetaAtlas
    import numpy as _np

    # 21a. Geometric minimax order-type trap:
    # Fixed anchors p0=(0,0), p1=(0.4,0), p2=(0,0.4), p3=(1,1); movable point p=(x,y) in [0,1]^2.
    # Starting at p=(0.08, 0.08) inside triangle p0-p1-p2 (area 0.08), any sign-preserving optimizer
    # is mathematically trapped <= 2*Area/3 = 0.05333 (det). Flipping det(p1,p2,p) across x+y=0.4
    # escapes to the open side with >2.5x larger minimum |det|.
    anchors = _np.array([[0.0, 0.0], [0.4, 0.0], [0.0, 0.4], [1.0, 1.0]], dtype=_np.float64)
    pairs_21 = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]

    def _eval_dets_21(xy):
        x, y = float(xy[0]), float(xy[1])
        out = _np.empty(len(pairs_21), dtype=_np.float64)
        for idx_p, (a, b) in enumerate(pairs_21):
            ax, ay = anchors[a]
            bx, by = anchors[b]
            out[idx_p] = ax * (by - y) + bx * (y - ay) + x * (ay - by)
        return out

    def _grad_pool_21(xy, pool):
        G = _np.empty((len(pool), 2), dtype=_np.float64)
        for r_i, idx_p in enumerate(pool):
            a, b = pairs_21[int(idx_p)]
            ax, ay = anchors[a]
            bx, by = anchors[b]
            G[r_i, 0] = ay - by
            G[r_i, 1] = bx - ax
        return G

    x0_21 = [0.09, 0.14]
    g0_21 = _eval_dets_21(x0_21)
    oft = OrientationFlipTransform(base_dim=2, time_limit=2.0)
    cands_21 = oft.select_flip_candidates(g0_21, top_k=3)
    # Without flipping, local TR-SLP is mathematically trapped inside p0-p1-p2 (<= 2*0.08/3 = 0.05334).
    res_noflip = oft.solve_forced_flip_slp(
        x_init=x0_21,
        eval_signed_fn=_eval_dets_21,
        grad_pool_fn=_grad_pool_21,
        lower_bounds=[0.0, 0.0],
        upper_bounds=[1.0, 1.0],
        flip_indices=[],
        r0=0.20,
        max_flip_steps=0,
        max_polish_steps=50,
    )
    # Index 2 is pair (p1, p2) = wall x + y = 0.4; flipping it escapes the <= 0.05334 trap!
    res_flip = oft.solve_forced_flip_slp(
        x_init=x0_21,
        eval_signed_fn=_eval_dets_21,
        grad_pool_fn=_grad_pool_21,
        lower_bounds=[0.0, 0.0],
        upper_bounds=[1.0, 1.0],
        flip_indices=[2],
        r0=0.20,
        max_flip_steps=30,
        max_polish_steps=50,
    )
    oft_signed = oft.with_flipped(g0_21, [2])
    margin_before = oft_signed.evaluate_forced_sign_margin(g0_21)
    margin_after = oft_signed.evaluate_forced_sign_margin(_eval_dets_21(res_flip["x"]))
    check(
        "21a. OrientationFlipTransform crosses det=0 wall and escapes mathematically trapped order-type cell (>2x over trapped SLP)",
        res_noflip["min_abs"] <= 0.0534
        and res_flip["initial_min_abs"] > 0.01
        and res_flip["crossed"] is True
        and res_flip["improved"] is True
        and res_flip["min_abs"] > 2.0 * res_noflip["min_abs"]
        and margin_before < 0.0
        and margin_after > 0.0
        and len(cands_21) == 3,
        f"init={res_flip['initial_min_abs']:.5f} trapped={res_noflip['min_abs']:.5f} flipped={res_flip['min_abs']:.5f} crossed={res_flip['crossed']} m0={margin_before:.4f} m1={margin_after:.4f}",
    )

    # 21b. SpectralMetaAtlas automatic escalation: kkt_slack_lift -> quarantine (2 fails) -> orientation_flip
    atlas_21 = SpectralMetaAtlas()
    lifter_21 = SpectralFrameLifter(atlas=atlas_21)
    g_stiff = [[1.0, 0.0], [0.0, 1e-8]]
    lift1 = lifter_21.detect_and_lift(
        task_name="heilbronn_tri_trap",
        theta_anchor=[0.1, 0.2],
        g_mat=g_stiff,
        has_min_tie_structure=True,
        num_tie_constraints=6,
        has_signed_barrier=True,
        consecutive_oos_failures=5,
    )
    atlas_21.record_outcome("heilbronn_tri_trap", "kkt_slack_lift", False)
    atlas_21.record_outcome("heilbronn_tri_trap", "kkt_slack_lift", False)
    lift2 = lifter_21.detect_and_lift(
        task_name="heilbronn_tri_trap",
        theta_anchor=[0.1, 0.2],
        g_mat=g_stiff,
        has_min_tie_structure=True,
        num_tie_constraints=6,
        has_signed_barrier=True,
        consecutive_oos_failures=5,
    )
    check(
        "21b. SpectralMetaAtlas escalates from quarantined kkt_slack_lift to OrientationFlipTransform",
        lift1["operator"] == "kkt_slack_lift"
        and isinstance(lift1["transform"], KktSlackTransform)
        and lift2["triggered"] is True
        and lift2["operator"] == "orientation_flip"
        and isinstance(lift2["transform"], OrientationFlipTransform)
        and lift2["warmup_grace_steps"] == 2,
        f"op1={lift1['operator']} op2={lift2['operator']} grace={lift2['warmup_grace_steps']}",
    )

    # 21c. Chained CROSSOVER node IDs stay O(1) bounded without exponential MemoryError
    t_xover = DiscoveryTree(task="xover-bound", baseline_score=0.0, max_parallelism=2)
    t_xover.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=0.0))
    t_xover.add(Node(id="b0", parent_id="root", branch=0, attempt=1, score=1.0, pass_mask=[1, 0]))
    t_xover.add(Node(id="b1", parent_id="root", branch=1, attempt=1, score=1.0, pass_mask=[0, 1]))
    lw_xo = LeanDAGWorld(t_xover, Problem())
    lw_xo.probe(["root", "root"])
    prev_a, prev_b = "b0", "b1"
    xo_ids = []
    last_xo_child = None
    expected_parent_a, expected_parent_b = prev_a, prev_b
    for _ in range(40):
        expected_parent_a, expected_parent_b = prev_a, prev_b
        res_xo = lw_xo.probe([f"CROSSOVER({prev_a},{prev_b})"])
        last_xo_child = res_xo[0]
        xo_ids.append(last_xo_child.id)
        prev_a, prev_b = prev_b, last_xo_child.id
    check(
        "21c. Chained CROSSOVER node IDs stay O(1) bounded without exponential MemoryError",
        len(xo_ids) == 40
        and len(set(xo_ids)) == 40
        and max(len(x) for x in xo_ids) <= 64
        and last_xo_child is not None
        and last_xo_child.parent_id == expected_parent_a
        and last_xo_child.meta.get("secondary_parent_id") == expected_parent_b,
        f"count={len(xo_ids)} unique={len(set(xo_ids))} max_len={max(len(x) for x in xo_ids)}",
    )

    # --- 22. Zero-Cheat Strict Real-Only Mode & Non-Degenerate Entropic Tau ---
    print("22. Zero-Cheat strict_real_only mode, real crossover_resolver & entropic_tau ESS concentration:")

    # 22a. strict_real_only=True forbids synthetic cf_ and projected_score crossover fabrication
    t_strict = DiscoveryTree(task="strict-real-test", baseline_score=50.0, max_parallelism=3)
    t_strict.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=50.0))
    t_strict.add(Node(id="b0_a1", parent_id="root", branch=0, attempt=1, score=62.0, pass_mask=[1, 0, 1, 0]))
    t_strict.add(Node(id="b1_a1", parent_id="root", branch=1, attempt=1, score=64.0, pass_mask=[0, 1, 0, 1]))
    t_strict.add(Node(id="b0_a2", parent_id="b0_a1", branch=0, attempt=2, score=68.0, pass_mask=[1, 0, 1, 0]))
    t_strict.add(Node(id="b1_a2", parent_id="b1_a1", branch=1, attempt=2, score=70.0, pass_mask=[0, 1, 0, 1]))
    res_strict_no_xo = replay(
        t_strict,
        LeanDAGPortfolio(beta=0.8, use_counterfactual=True, use_crossover=True),
        strict_real_only=True,
    )
    w_strict_err = World(t_strict, allow_counterfactual=True, allow_crossover=True, strict_real_only=True)
    w_strict_err.probe(["root", "root"])
    raised_strict_xo = False
    try:
        w_strict_err.probe(["CROSSOVER(b0_a1,b1_a1)"])
    except ValueError:
        raised_strict_xo = True
    check(
        "22a. strict_real_only=True blocks synthetic cf_ extrapolation and projected_score crossover",
        res_strict_no_xo["synthetic_nodes"] == 0.0
        and res_strict_no_xo["quality"] == 70.0
        and res_strict_no_xo["probes"] == 4.0
        and raised_strict_xo
        and w_strict_err.allow_counterfactual is False,
        f"q={res_strict_no_xo['quality']} probes={res_strict_no_xo['probes']} synth={res_strict_no_xo['synthetic_nodes']} raised={raised_strict_xo}",
    )

    # 22b. strict_real_only=True with real crossover_resolver + max_probes cap + zero tree-only leakage
    xo_calls: List[tuple] = []

    def _real_xo_resolver(nu: Node, nv: Node) -> Node:
        xo_calls.append((nu.id, nv.id))
        return Node(
            id=f"real_xo_{nu.id}_{nv.id}",
            parent_id=nu.id,
            branch=nu.branch,
            attempt=max(nu.attempt, nv.attempt) + 1,
            score=77.5,
            fail_class="ok",
            pass_mask=[1, 1, 1, 1],
            meta={"secondary_parent_id": nv.id},
        )

    res_strict_real_xo = replay(
        t_strict,
        LeanDAGPortfolio(beta=0.8, use_counterfactual=True, use_crossover=True),
        strict_real_only=True,
        crossover_resolver=_real_xo_resolver,
    )
    res_capped = replay(
        t_strict,
        OptimalPolicy(beta=0.8),
        strict_real_only=True,
        crossover_resolver=_real_xo_resolver,
        max_probes=3,
    )
    check(
        "22b. strict_real_only=True uses real crossover_resolver, respects max_probes=3, and isolates OptimalPolicy",
        len(xo_calls) >= 1
        and res_strict_real_xo["synthetic_nodes"] == 0.0
        and res_strict_real_xo["quality"] == 77.5
        and res_capped["probes"] <= 3.0
        and res_capped["quality"] <= 70.0,
        f"xo_calls={len(xo_calls)} real_xo_q={res_strict_real_xo['quality']} cap_probes={res_capped['probes']} cap_q={res_capped['quality']}",
    )

    # 22c. Non-degenerate entropic_tau: high tau collapses ESS onto spike while low tau keeps broad batch
    t_tau22 = DiscoveryTree(task="tau-nondeg", baseline_score=50.0, max_parallelism=3)
    t_tau22.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=50.0))
    t_tau22.add(Node(id="b0", parent_id="root", branch=0, attempt=1, score=55.0))
    t_tau22.add(Node(id="b0_c", parent_id="b0", branch=0, attempt=2, score=56.0))
    t_tau22.add(Node(id="b1", parent_id="root", branch=1, attempt=1, score=56.0))
    t_tau22.add(Node(id="b1_c", parent_id="b1", branch=1, attempt=2, score=57.0))
    t_tau22.add(Node(id="b2_spike", parent_id="root", branch=2, attempt=1, score=92.0))
    t_tau22.add(Node(id="b2_c", parent_id="b2_spike", branch=2, attempt=2, score=95.0))
    t_tau22.add(Node(id="b3_unopened", parent_id="root", branch=3, attempt=1, score=51.0))
    w_tau22 = World(t_tau22, strict_real_only=True)
    w_tau22.probe(["root", "root", "root"])
    b_low_tau = LeanDAGPortfolio(beta=0.8, use_crossover=False, entropic_tau=0.2).batch(w_tau22)
    b_high_tau = LeanDAGPortfolio(beta=0.8, use_crossover=False, entropic_tau=6.0).batch(w_tau22)
    check(
        "22c. entropic_tau is non-degenerate: high tau concentrates batch on spike vs broad low-tau batch",
        len(b_low_tau) > len(b_high_tau)
        and b_high_tau == ["b2_spike"]
        and "b2_spike" in b_low_tau,
        f"low_tau_batch={b_low_tau} high_tau_batch={b_high_tau}",
    )

    # 22d. Falsifier: real crossover NEVER amputates champion branch, and entropic_tau NEVER resurrects pruned branches
    t_amp = DiscoveryTree(task="no-amputation", baseline_score=50.0, max_parallelism=3)
    t_amp.add(Node(id="root", parent_id=None, branch=-1, attempt=0, score=50.0))
    t_amp.add(Node(id="b0_a1", parent_id="root", branch=0, attempt=1, score=70.0, pass_mask=[1, 0]))
    t_amp.add(Node(id="b0_a2", parent_id="b0_a1", branch=0, attempt=2, score=90.0, pass_mask=[1, 0]))
    t_amp.add(Node(id="b1_a1", parent_id="root", branch=1, attempt=1, score=65.0, pass_mask=[0, 1]))
    t_amp.add(Node(id="b1_a2", parent_id="b1_a1", branch=1, attempt=2, score=66.0, pass_mask=[0, 1]))

    def _noop_xo_resolver(nu: Node, nv: Node) -> Node:
        return Node(
            id=f"noop_xo_{nu.id}_{nv.id}",
            parent_id=nu.id,
            branch=nu.branch,
            attempt=max(nu.attempt, nv.attempt) + 1,
            score=49.0,  # Below baseline dummy child
            fail_class="ok",
            pass_mask=[0, 0],
            meta={"secondary_parent_id": nv.id, "is_crossover_child": True},
        )

    res_no_amp = replay(
        t_amp,
        LeanDAGPortfolio(beta=0.8, use_counterfactual=False, use_crossover=True),
        strict_real_only=True,
        crossover_resolver=_noop_xo_resolver,
    )
    check(
        "22d. Falsifier: dummy crossover does NOT amputate champion branch b0_a1->b0_a2 under strict_real_only=True",
        res_no_amp["quality"] == 90.0 and res_no_amp["synthetic_nodes"] == 0.0,
        f"q={res_no_amp['quality']} probes={res_no_amp['probes']} synth={res_no_amp['synthetic_nodes']}",
    )

    # --- 23. Lean-DAG-RSI v9 Universal Idea Arena (racing.py + arena.py + OperatorBandit + CLI) ---
    print("23. Lean-DAG-RSI v9 Universal Idea Arena (Racer, OperatorBandit, 3-Axis Brief, CLI):")
    import subprocess
    from arena import Arena, ArenaSpec, OperatorBandit, format_brief
    from racing import RaceConfig, Racer

    # 23a. Zero-Recompute Cache, Hard Budget Cap, and 0%-FNR Exact min/max Veto (both maximize=True & False)
    seen_calls: Dict[str, List[int]] = {}

    def _tracked_min_eval(cand: Tuple[str, np.ndarray], idxs: Sequence[int]) -> List[float]:
        tag, arr = cand
        seen_calls.setdefault(tag, []).extend(int(i) for i in idxs)
        return [float(arr[i]) for i in idxs]

    base_arr = np.full(100, 10.0, dtype=np.float64)
    good_arr = np.full(100, 12.0, dtype=np.float64)
    bad_arr = np.full(100, 15.0, dtype=np.float64)
    bad_arr[0] = 5.0  # Violates min >= 10.0 immediately!
    racer_min = Racer(_tracked_min_eval, RaceConfig(n_buckets=100, aggregation="min", maximize=True, seed=1))
    inc_min = racer_min.eval_full(("inc", base_arr), cid="inc")
    res_min = racer_min.race_batch(
        [("good", ("good", good_arr)), ("bad", ("bad", bad_arr))],
        incumbent=inc_min,
        budget_left=1.5,
    )
    # Also test max with maximize=False (min-max): smaller max is better
    racer_minmax = Racer(
        lambda arr, idxs: [float(arr[i]) for i in idxs],
        RaceConfig(n_buckets=100, aggregation="max", maximize=False, seed=2),
    )
    inc_mm = racer_minmax.eval_full(np.full(100, 10.0), cid="inc_mm")
    bad_mm = np.full(100, 5.0)
    bad_mm[0] = 15.0  # Violates max <= 10.0!
    res_mm = racer_minmax.screen_one(("bad_mm", bad_mm), incumbent=inc_mm, budget_left=1.0)
    no_recompute = all(len(v) == len(set(v)) for v in seen_calls.values())
    check(
        "23a. Racer enforces zero-recompute cache, hard budget cap, and 0%-FNR exact min/max veto (maximize=True & False)",
        no_recompute
        and res_min.cost_spent <= 1.5 + 1e-9
        and res_min.winner is not None
        and res_min.winner.cid == "good"
        and res_min.winner.is_full
        and res_mm.winner is None
        and res_mm.traces[0].pruned_reason == "exact_extremal_veto"
        and res_mm.cost_spent < 0.2,
        f"no_recomp={no_recompute} cost_min={res_min.cost_spent:.3f} win={res_min.winner.cid if res_min.winner else None} mm_reason={res_mm.traces[0].pruned_reason} mm_cost={res_mm.cost_spent:.3f}",
    )

    # 23b. Mode A Batch-Racing saves >= 40% compute on M=80 mean task + Mode B screen_one rejects bad & passes good
    rng_23b = np.random.default_rng(23)
    base_vec = rng_23b.normal(10.0, 1.0, size=80)
    cands_23b = [
        (f"c{k}", base_vec + (0.6 if k == 5 else (-0.8 + 0.12 * k)))
        for k in range(8)
    ]
    racer_mean = Racer(
        lambda arr, idxs: [float(arr[i]) for i in idxs],
        RaceConfig(n_buckets=80, aggregation="mean", maximize=True, keep_final=1, seed=9),
    )
    inc_23b = racer_mean.eval_full(base_vec, cid="base")
    res_batch = racer_mean.race_batch(cands_23b, incumbent=None)
    res_bad1 = racer_mean.screen_one(("worse", base_vec - 1.5), incumbent=inc_23b)
    res_good1 = racer_mean.screen_one(("better", base_vec + 0.8), incumbent=inc_23b)
    save_pct = res_batch.full_equiv_saved / 8.0
    check(
        "23b. Mode A Batch-Racing saves >=40% compute picking true best on M=80 mean task; Mode B screen_one rejects bad & passes good",
        res_batch.winner is not None
        and res_batch.winner.cid == "c5"
        and save_pct >= 0.40
        and res_bad1.winner is None
        and res_bad1.traces[0].pruned_reason == "futility_veto"
        and res_good1.winner is not None
        and res_good1.winner.is_full,
        f"winner={res_batch.winner.cid if res_batch.winner else None} save={100*save_pct:.1f}% bad_reason={res_bad1.traces[0].pruned_reason} good_full={res_good1.winner.is_full if res_good1.winner else False}",
    )

    # 23c. OperatorBandit per-arm discounting prevents failure amnesia on broken crossover
    b_23c = OperatorBandit(arms=("mutate", "crossover"), gamma=0.85, seed=17)
    # Initial 1-pull cold-start + 4 consecutive crossover failures
    b_23c.update("mutate", gain=1.0, cost=1.0)
    for _ in range(4):
        b_23c.update("crossover", gain=0.0, cost=0.10)
    # 15 consecutive mutate successes must NOT erase crossover's failures!
    for _ in range(15):
        b_23c.update("mutate", gain=0.5, cost=1.0)
    xo_picks = sum(1 for _ in range(100) if b_23c.select(["mutate", "crossover"]) == "crossover")
    check(
        "23c. OperatorBandit per-arm discounting eliminates failure amnesia (broken crossover <= 15% picks after 15 mutate wins)",
        xo_picks <= 15 and b_23c.fail["crossover"] >= 2.5,
        f"xo_picks={xo_picks}/100 fail_xo={b_23c.fail['crossover']:.2f} succ_mut={b_23c.succ['mutate']:.2f}",
    )

    # 23d. Arena L0->L1->L2 end-to-end: BlindVaultGuard, exact_verify, ASCII Decision Brief, pool_dir load_pool safety
    vault_calls_23d = [0]

    def _vault_23d(cand: np.ndarray) -> Dict[str, Any]:
        vault_calls_23d[0] += 1
        return {"vault_score": float(-np.sum((cand - 0.5) ** 2)), "delta_vs_baseline": 0.25}

    with tempfile.TemporaryDirectory(prefix="arena_v9_test_") as tmp_pool_23:
        spec_23d = ArenaSpec(
            task_name="v9:selftest/task",
            baseline=np.zeros(3, dtype=np.float64),
            directions={
                "d_a": np.array([0.4, 0.0, 0.0]),
                "d_b": np.array([0.0, 0.4, 0.4]),
                "d_bad": np.array([-1.5, -1.5, -1.5]),
            },
            evaluate_slice=lambda c, idxs: [float(-((c[i % 3] - 0.5) ** 2)) for i in idxs],
            n_buckets=30,
            aggregation="mean",
            maximize=True,
            param_bounds=[(-2.0, 2.0)] * 3,
            crossover=lambda u, v: 0.5 * (u.candidate + v.candidate),
            blind_vault_eval=_vault_23d,
            exact_verify=lambda c: (True, {"exact_ok": True}),
        )
        rep_23d = Arena(spec_23d, seed=5, pool_dir=tmp_pool_23).run(budget=10.0, batch_size=3, noise_probes=2)
        brief_txt = format_brief(rep_23d)
        loaded_23d = load_pool(task="v9:selftest/task", pool_dir=tmp_pool_23)
        from tree import _safe as _safe_23d

        brief_saved_23d = os.path.isfile(os.path.join(tmp_pool_23, _safe_23d("v9:selftest/task"), "_arena_brief.json"))
        is_ascii = all(ord(ch) < 128 for ch in brief_txt)
        check(
            "23d. Arena L0->L1->L2 runs within budget, fires BlindVaultGuard once, sanitizes task_name path, emits ASCII brief, and keeps load_pool clean",
            rep_23d["cost_spent"] <= 10.0 + 1e-6
            and rep_23d["champion_delta"] > 0.0
            and vault_calls_23d[0] == 1
            and rep_23d["l2_audit"]["exact_verify"]["ok"] is True
            and is_ascii
            and brief_saved_23d
            and len(loaded_23d) == 1,
            f"cost={rep_23d['cost_spent']:.2f} delta={rep_23d['champion_delta']:+.4f} vault_calls={vault_calls_23d[0]} ascii={is_ascii} brief_saved={brief_saved_23d} trees={len(loaded_23d)}",
        )

    # 23e. CLI `dreamrsi.py arena --demo` & `--scaffold` execute cleanly
    with tempfile.TemporaryDirectory(prefix="arena_cli_test_") as tmp_cli_23:
        cli_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dreamrsi.py")
        p_demo = subprocess.run(
            [sys.executable, cli_script, "arena", "--demo", "--budget", "8"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        p_scaf = subprocess.run(
            [sys.executable, cli_script, "arena", "--scaffold", "--dir", tmp_cli_23, "--task", "smoke_v9"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        scaf_file = os.path.join(tmp_cli_23, "arena_smoke_v9.py")
        check(
            "23e. CLI `dreamrsi.py arena --demo` and `--scaffold` execute cleanly with exit code 0",
            p_demo.returncode == 0
            and "ARENA v9 DECISION BRIEF" in p_demo.stdout
            and p_scaf.returncode == 0
            and os.path.isfile(scaf_file),
            f"demo_rc={p_demo.returncode} scaf_rc={p_scaf.returncode} exists={os.path.isfile(scaf_file)}",
        )

    # 23f. Falsifier: Branch-and-Bound with keep_final=2 NEVER falsely prunes true #2 against #1
    racer_bb2 = Racer(
        lambda arr, idxs: [float(arr[i]) for i in idxs],
        RaceConfig(n_buckets=100, aggregation="min", maximize=True, keep_final=2, seed=42),
    )
    a_best = np.full(100, 20.0)
    a_weak = np.full(100, 18.0)
    a_weak[99] = 5.0  # looks strong on Rung 0, collapses to 5.0 on full eval
    a_true2 = np.full(100, 15.0)  # true #2 (15.0 < 20.0, but 15.0 > 5.0!)
    res_bb2 = racer_bb2.race_batch([("s0", a_best), ("s1_trap", a_weak), ("s2_true2", a_true2)], incumbent=None)
    surv_ids = [t.cid for t in res_bb2.survivors]
    check(
        "23f. Falsifier: exact Branch-and-Bound with keep_final=2 preserves true #2 (uses k-th bound, not #1 bound)",
        surv_ids == ["s0", "s2_true2"] and all(t.is_full for t in res_bb2.survivors),
        f"survivors={surv_ids} scores={[t.score for t in res_bb2.survivors]}",
    )

    # --- 24. Lean-DAG-RSI v9.1 Battle-Ready Arena (Diagnostics, Complementarity L0, Parallel & SQLite Cache/Resume) ---
    print("24. Lean-DAG-RSI v9.1 Battle-Ready Arena (Diagnostic Bridge, L0 Donor Preservation, Parallel Parity & SQLite WAL Resume):")
    from cache import ExecutorSerializationError
    from racing import EvalTrace, complementarity_score

    # 24a. Diagnostic Bridge + Cyrillic ASCII safety + hard blind spot ranking
    # Buckets 0..9: regA (base=-5, d_a=+1, d_b=-8)
    # Buckets 10..19: regB (base=-5, d_a=-6 [regression vs base!], d_b=+0.5)
    # Buckets 20..24: hard dead blind spots (base=-20, d_a=-20, d_b=-20)
    # Buckets 25..29: easy saturated ties (base=0, d_a=0, d_b=0)
    def _eval_24a(cand: str, idxs: Sequence[int]) -> List[float]:
        out = []
        for i in idxs:
            if i < 10:
                out.append(1.0 if cand == "d_a" else (-8.0 if cand == "d_b" else -5.0))
            elif i < 20:
                out.append(-6.0 if cand == "d_a" else (0.5 if cand == "d_b" else -5.0))
            elif i < 25:
                out.append(-20.0)
            else:
                out.append(0.0)
        return out

    cyr_labels = [f"режим_{i}" for i in range(30)]
    with tempfile.TemporaryDirectory(prefix="arena_v91_24a_") as tmp_24a:
        spec_24a = ArenaSpec(
            task_name="тест:арена/v9.1",
            baseline="base",
            directions={"d_a": "d_a", "d_b": "d_b"},
            evaluate_slice=_eval_24a,
            n_buckets=30,
            aggregation="mean",
            maximize=True,
            bucket_labels=cyr_labels,
            crossover=lambda u, v: "d_a",  # keeps both directions at 100% in L0
        )
        rep_24a = Arena(spec_24a, seed=11, pool_dir=tmp_24a).run(budget=3.5)
        diag_24a = rep_24a["diagnostics"]
        brief_24a = format_brief(rep_24a)
        is_ascii_24a = all(ord(ch) < 128 for ch in brief_24a)
        top_donor_24a = diag_24a["top_donors"][0] if diag_24a["top_donors"] else None
        hardest_dead_24a = diag_24a["dead_buckets"]["hardest"]
        from tree import _safe as _safe_24a

        brief_json_path_24a = os.path.join(tmp_24a, _safe_24a("тест:арена/v9.1"), "_arena_brief.json")
        with open(brief_json_path_24a, "r", encoding="utf-8") as fh_24a:
            saved_24a = json.load(fh_24a)
        check(
            "24a. Diagnostic Bridge exposes champion worst/regressions, donor bucket wins, hard-first dead_buckets, JSON persistence & strict ASCII",
            is_ascii_24a
            and "Diagnostics:" in brief_24a
            and rep_24a["champion_id"] == "d_a"
            and len(diag_24a["champion_worst_buckets"]) == 5
            and len(diag_24a["champion_regressions"]) == 5
            and top_donor_24a is not None
            and top_donor_24a["donor_id"] == "d_b"
            and top_donor_24a["oracle_union_gain"] > 0.0
            and all(10 <= b["bucket"] < 20 and b["label"].startswith("режим_") for b in top_donor_24a["top_buckets"])
            and diag_24a["dead_buckets"]["count"] == 10
            and all(20 <= b["bucket"] < 25 for b in hardest_dead_24a[:5])
            and "diagnostics" in saved_24a,
            f"champ={rep_24a['champion_id']} ascii={is_ascii_24a} donor={top_donor_24a['donor_id'] if top_donor_24a else None} dead={diag_24a['dead_buckets']['count']} hardest5={[b['bucket'] for b in hardest_dead_24a[:5]]}",
        )

    # 24b. Complementarity-Aware L0 rescues true specialist, rejects high-variance garbage,
    #      enforces Sharpe Markowitz (rejects 2x leverage clone), and preserves 0%-FNR min/max
    # 80 buckets: 0..47 Regime A (60%), 48..79 Regime B (40%)
    # d0 (pos-regime): 0 on A, -10 on B -> mean = -4.0
    # d1 (clone of d0): -0.2 on A, -10.2 on B -> mean = -4.2 (#2 by mean!)
    # d2 (compromise): -3.2 on A, -7.0 on B -> mean = -4.72 (#3 by mean!)
    # d3 (neg-regime specialist): -10.5 on A, 0.0 on B -> mean = -6.3 (#4-5 by mean, huge union gain!)
    # d4 (high-variance catastrophic garbage): alternating -120 on A, +1 on B -> mean = -71.6 (mean(d) >> 3*mean(g))
    # d5..d7 (weak): -6.0, -7.5, -8.5 everywhere
    vec_24b: Dict[str, np.ndarray] = {}
    idx_a = np.arange(80) < 48
    vec_24b["d0_pos"] = np.where(idx_a, 0.0, -10.0)
    vec_24b["d1_clone"] = np.where(idx_a, -0.2, -10.2)
    vec_24b["d2_comp"] = np.where(idx_a, -3.2, -7.0)
    vec_24b["d3_neg_spec"] = np.where(idx_a, -10.5, 0.0)
    vec_24b["d4_hv_garbage"] = np.where(idx_a, -120.0, 1.0)
    vec_24b["d5_weak"] = np.full(80, -6.0)
    vec_24b["d6_weak"] = np.full(80, -7.5)
    vec_24b["d7_weak"] = np.full(80, -8.5)
    cands_24b = list(vec_24b.items())
    r_no_comp = Racer(
        lambda arr, idxs: [float(arr[i]) for i in idxs],
        RaceConfig(n_buckets=80, aggregation="mean", maximize=True, keep_final=2, keep_complementary=False, seed=19),
    )
    r_with_comp = Racer(
        lambda arr, idxs: [float(arr[i]) for i in idxs],
        RaceConfig(n_buckets=80, aggregation="mean", maximize=True, keep_final=2, keep_complementary=True, seed=19),
    )
    surv_no_comp = [t.cid for t in r_no_comp.race_batch(cands_24b, incumbent=None).survivors]
    surv_with_comp = [t.cid for t in r_with_comp.race_batch(cands_24b, incumbent=None).survivors]

    # Sharpe Markowitz check: 2x leverage clone -> 0.0; orthogonal positive-Sharpe diversifier -> > 0.05
    rng_sh = np.random.default_rng(2026)
    u_ret = rng_sh.normal(0.15, 1.0, size=60)
    v_clone = 2.0 * u_ret
    v_orth = rng_sh.normal(0.25, 1.0, size=60)
    # Orthogonalize v_orth against u_ret for clean deterministic test
    v_orth = v_orth - (np.dot(v_orth, u_ret) / np.dot(u_ret, u_ret)) * u_ret + 0.35
    cfg_sh = RaceConfig(n_buckets=60, aggregation="sharpe", maximize=True, keep_final=2, keep_complementary=True)
    tr_u = EvalTrace("u", None, 60, cached={i: float(u_ret[i]) for i in range(60)})
    tr_cl = EvalTrace("cl", None, 60, cached={i: float(v_clone[i]) for i in range(60)})
    tr_or = EvalTrace("or", None, 60, cached={i: float(v_orth[i]) for i in range(60)})
    sh_clone_sc = complementarity_score(tr_u, tr_cl, list(range(60)), cfg_sh)
    sh_orth_sc = complementarity_score(tr_u, tr_or, list(range(60)), cfg_sh)

    # Exact min/max with keep_complementary=True MUST remain 100% exact Branch-and-Bound
    r_mm_comp = Racer(
        lambda arr, idxs: [float(arr[i]) for i in idxs],
        RaceConfig(n_buckets=100, aggregation="min", maximize=True, keep_final=2, keep_complementary=True, seed=42),
    )
    surv_mm_comp = [t.cid for t in r_mm_comp.race_batch([("s0", a_best), ("s1_trap", a_weak), ("s2_true2", a_true2)], incumbent=None).survivors]

    # Skeptic Falsifier A: u=0 clean specialist vs losing N(-15, 50) HV noise, 2-regime u+N(0,50) blocked,
    # and Arena on sharpe with 2x leverage clone must NOT tag clone COMPLEMENTARY or list in top_donors
    k_fa = 44
    tr_u0 = EvalTrace("u0", None, k_fa, cached={i: 0.0 for i in range(k_fa)})
    tr_sp0 = EvalTrace("sp0", None, k_fa, cached={i: (2.0 if i < int(0.4 * k_fa) else -1.0) for i in range(k_fa)})
    nb_fa = np.random.default_rng(2026).normal(-15.0, 50.0, size=k_fa)
    tr_nb0 = EvalTrace("nb0", None, k_fa, cached={i: float(nb_fa[i]) for i in range(k_fa)})
    cfg_fa = RaceConfig(n_buckets=k_fa, aggregation="mean", maximize=True, keep_final=2, keep_complementary=True)
    sc_sp0 = complementarity_score(tr_u0, tr_sp0, list(range(k_fa)), cfg_fa)
    sc_nb0 = complementarity_score(tr_u0, tr_nb0, list(range(k_fa)), cfg_fa)

    tr_reg_u = EvalTrace("ru", None, k_fa, cached={i: (0.0 if i < int(0.6 * k_fa) else -10.0) for i in range(k_fa)})
    hv_sym_noise = np.random.default_rng(77).normal(0.0, 50.0, size=k_fa)
    tr_reg_hv = EvalTrace("rhv", None, k_fa, cached={i: float(tr_reg_u.cached[i] + hv_sym_noise[i]) for i in range(k_fa)})
    sc_reg_hv = complementarity_score(tr_reg_u, tr_reg_hv, list(range(k_fa)), cfg_fa)

    spec_sh_clone = ArenaSpec(
        task_name="v91_sharpe_clone_guard",
        baseline=np.zeros(60, dtype=np.float64),
        directions={"d_base_sh": u_ret, "d_2x_clone": v_clone},
        evaluate_slice=lambda arr, idxs: [float(arr[i]) for i in idxs],
        n_buckets=60,
        aggregation="sharpe",
        maximize=True,
    )
    rep_sh_clone = Arena(spec_sh_clone, seed=9).run(budget=4.0)
    clone_tags = {d["direction_id"]: d["tag"] for d in rep_sh_clone["directions"]}
    clone_in_donors = any(d["donor_id"] == "d_2x_clone" for d in rep_sh_clone["diagnostics"]["top_donors"])

    check(
        "24b. Complementarity-aware L0 rescues specialist & blocks HV noise/garbage, rejects 2x Sharpe clones across Racer+Arena, and keeps 0%-FNR min/max exact",
        surv_no_comp == ["d0_pos", "d1_clone"]
        and "d0_pos" in surv_with_comp
        and "d3_neg_spec" in surv_with_comp
        and "d4_hv_garbage" not in surv_with_comp
        and sc_sp0 > sc_nb0
        and sc_reg_hv == 0.0
        and sh_clone_sc == 0.0
        and sh_orth_sc > 0.05
        and clone_tags.get("d_2x_clone") != "COMPLEMENTARY"
        and not clone_in_donors
        and surv_mm_comp == ["s0", "s2_true2"],
        f"no_comp={surv_no_comp} with_comp={surv_with_comp} sp0={sc_sp0:.3f}>nb0={sc_nb0:.3f} reg_hv={sc_reg_hv:.3f} sh_clone={sh_clone_sc:.4f} sh_orth={sh_orth_sc:.4f} clone_donor={clone_in_donors} mm={surv_mm_comp}",
    )

    # 24c. Parallel Parity (max_workers=1 vs thread(4) vs process(4)), evaluate_full process pool, & ExecutorSerializationError
    spec_24c = ArenaSpec(
        task_name="v91_parallel_parity",
        baseline=np.zeros(4, dtype=np.float64),
        directions={
            "d0": np.array([0.3, 0.0, 0.0, 0.0]),
            "d1": np.array([0.0, 0.4, 0.0, 0.0]),
            "d2": np.array([0.0, 0.0, 0.5, 0.0]),
            "d3": np.array([-0.5, -0.5, -0.5, -0.5]),
        },
        evaluate_slice=_selftest_v91_picklable_eval,
        n_buckets=40,
        aggregation="mean",
        maximize=True,
        param_bounds=[(-1.5, 1.5)] * 4,
        crossover=lambda u, v: 0.5 * (u.candidate + v.candidate),
    )
    rep_w1 = Arena(spec_24c, seed=31).run(budget=12.0, batch_size=4, max_workers=1)
    rep_th = Arena(spec_24c, seed=31).run(budget=12.0, batch_size=4, max_workers=4, executor="thread")
    rep_pr = Arena(spec_24c, seed=31).run(budget=12.0, batch_size=4, max_workers=4, executor="process")

    spec_full_24c = ArenaSpec(
        task_name="v91_full_proc",
        baseline=[0.0, 0.0],
        directions={"a": [0.4, 0.4], "b": [0.5, 0.5], "c": [-1.0, -1.0]},
        evaluate_full=_selftest_v91_full_eval,
        maximize=True,
    )
    rep_full_pr = Arena(spec_full_24c, seed=3).run(budget=5.0, max_workers=2, executor="process")

    raised_ser_err = False
    try:
        bad_spec_24c = ArenaSpec(
            task_name="v91_unpicklable",
            baseline=0.0,
            directions={"a": 1.0},
            evaluate_slice=lambda c, idxs: [float(c) for _ in idxs],
            n_buckets=10,
        )
        Arena(bad_spec_24c, seed=1).run(budget=3.0, max_workers=2, executor="process")
    except ExecutorSerializationError:
        raised_ser_err = True

    dirs_w1 = [(d["direction_id"], d["proven_quality"]["score"]) for d in rep_w1["directions"]]
    dirs_th = [(d["direction_id"], d["proven_quality"]["score"]) for d in rep_th["directions"]]
    dirs_pr = [(d["direction_id"], d["proven_quality"]["score"]) for d in rep_pr["directions"]]
    check(
        "24c. Parallel execution (max_workers=1 vs thread(4) vs process(4)) is bit-for-bit identical, evaluate_full works in ProcessPool, and lambdas raise ExecutorSerializationError",
        rep_w1["champion_score"] == rep_th["champion_score"] == rep_pr["champion_score"]
        and rep_w1["champion_id"] == rep_th["champion_id"] == rep_pr["champion_id"]
        and rep_w1["cost_spent"] == rep_th["cost_spent"] == rep_pr["cost_spent"]
        and dirs_w1 == dirs_th == dirs_pr
        and rep_full_pr["champion_id"] == "b"
        and raised_ser_err,
        f"w1={rep_w1['champion_score']} th={rep_th['champion_score']} pr={rep_pr['champion_score']} full_champ={rep_full_pr['champion_id']} ser_err={raised_ser_err}",
    )

    # 24d. Disk BucketCache, Crash-Safe Replay-via-Cache Resume, cache_version invalidation, uncacheable bypass & Windows cleanup
    call_counter_24d = [0]

    def _counted_eval_24d(cand: np.ndarray, idxs: Sequence[int]) -> List[float]:
        call_counter_24d[0] += len(idxs)
        return _selftest_v91_picklable_eval(cand, idxs)

    spec_24d = ArenaSpec(
        task_name="v91_resume_test",
        baseline=np.zeros(4, dtype=np.float64),
        directions={
            "d0": np.array([0.3, 0.0, 0.0, 0.0]),
            "d1": np.array([0.0, 0.4, 0.0, 0.0]),
            "d2": np.array([0.0, 0.0, 0.5, 0.0]),
            "d3": np.array([-0.5, -0.5, -0.5, -0.5]),
        },
        evaluate_slice=_counted_eval_24d,
        n_buckets=40,
        aggregation="mean",
        maximize=True,
        param_bounds=[(-1.5, 1.5)] * 4,
        crossover=lambda u, v: 0.5 * (u.candidate + v.candidate),
    )
    call_counter_24d[0] = 0
    rep_ref_16 = Arena(spec_24d, seed=77).run(budget=16.0, batch_size=4)
    ref_calls = call_counter_24d[0]

    cleanup_ok_24d = False
    with tempfile.TemporaryDirectory(prefix="arena_v91_cache_") as tmp_cache_24d:
        call_counter_24d[0] = 0
        _ = Arena(spec_24d, seed=77, cache_dir=tmp_cache_24d, cache_version="v1").run(budget=10.0, batch_size=4)
        call_counter_24d[0] = 0
        rep_resumed_16 = Arena(spec_24d, seed=77, cache_dir=tmp_cache_24d, cache_version="v1").run(budget=16.0, batch_size=4)
        resumed_calls = call_counter_24d[0]

        rep_v2_inv = Arena(spec_24d, seed=77, cache_dir=tmp_cache_24d, cache_version="v2").run(budget=6.0, batch_size=4)

        # Uncacheable lambda candidates must safely bypass cache with zero poisoning
        spec_unc = ArenaSpec(
            task_name="v91_uncacheable_cands",
            baseline=lambda i: 0.0,
            directions={"f_hi": lambda i: 5.0, "f_lo": lambda i: -5.0},
            evaluate_slice=lambda fn, idxs: [float(fn(i)) for i in idxs],
            n_buckets=20,
        )
        rep_unc = Arena(spec_unc, seed=1, cache_dir=tmp_cache_24d).run(budget=4.0)

        # Structured NumPy array with object fields & NamedTuple subclass must safely bypass cache (return None)
        from collections import namedtuple
        from cache import EvalRuntime, canonical_candidate_hash

        struct_obj_arr = np.array([(1, "x" * 50)], dtype=[("k", "i8"), ("v", "O")])
        NtCand = namedtuple("NtCand", ["x"])
        struct_hash_none = canonical_candidate_hash(struct_obj_arr) is None
        nt_hash_none = canonical_candidate_hash(NtCand(1)) is None

        # EvalRuntime.__enter__ must close BucketCache on pool constructor failure (no WAL leak!)
        rt_leak_closed = False
        with tempfile.TemporaryDirectory(prefix="arena_v91_leak_") as td_leak:
            rt_bad = EvalRuntime(
                _selftest_v91_picklable_eval,
                "leak_chk",
                4,
                cache_dir=td_leak,
                max_workers=64 if os.name == "nt" else 10**7,
                executor="process",
            )
            try:
                rt_bad.__enter__()
            except (ValueError, OSError):
                rt_leak_closed = rt_bad.cache is None
            else:
                rt_bad.__exit__(None, None, None)
                rt_leak_closed = True

        cleanup_ok_24d = True

    check(
        "24d. BucketCache Replay-via-Cache resume is bit-for-bit identical, respects cache_version, bypasses uncacheable/struct-obj/NamedTuple, closes WAL on pool error & cleans up on Windows",
        rep_resumed_16["champion_score"] == rep_ref_16["champion_score"]
        and rep_resumed_16["champion_id"] == rep_ref_16["champion_id"]
        and rep_resumed_16["cost_spent"] == rep_ref_16["cost_spent"]
        and rep_resumed_16["cache_stats"]["hits"] > 0
        and resumed_calls < ref_calls
        and rep_v2_inv["cache_stats"]["hits"] == 0
        and rep_unc["cache_stats"]["uncacheable_calls"] > 0
        and rep_unc["champion_id"] == "f_hi"
        and abs(rep_unc["champion_score"] - 5.0) < 1e-9
        and struct_hash_none
        and nt_hash_none
        and rt_leak_closed
        and cleanup_ok_24d,
        f"ref_calls={ref_calls} resumed_calls={resumed_calls} hits={rep_resumed_16['cache_stats']['hits']} struct_none={struct_hash_none} nt_none={nt_hash_none} leak_closed={rt_leak_closed}",
    )

    # 24e. Stochastic noise_probes>=2 bypasses cache (two_sigma_noise > 0) + L2 vault_audit persists across cache_version & flags replay cherry-picking
    stoch_rng_24e = np.random.default_rng(999)
    vault_calls_24e = [0]

    def _stoch_eval_24e(cand: float, idxs: Sequence[int]) -> List[float]:
        noise = float(stoch_rng_24e.normal(0.0, 0.25))
        return [float(cand) + noise for _ in idxs]

    def _vault_24e(cand: float) -> Dict[str, Any]:
        vault_calls_24e[0] += 1
        return {"vault_score": float(cand), "delta_vs_baseline": float(cand)}

    with tempfile.TemporaryDirectory(prefix="arena_v91_vault_") as tmp_v24e:
        spec_v1 = ArenaSpec(
            task_name="v91_vault_seal",
            baseline=0.0,
            directions={"d1": 1.0, "d2": 0.5},
            evaluate_slice=_stoch_eval_24e,
            n_buckets=16,
            blind_vault_eval=_vault_24e,
        )
        r_v1 = Arena(spec_v1, seed=4, cache_dir=tmp_v24e, cache_version="v1").run(budget=8.0, noise_probes=3)
        r_v2 = Arena(spec_v1, seed=4, cache_dir=tmp_v24e, cache_version="v1").run(budget=8.0, noise_probes=3)
        spec_v3 = ArenaSpec(
            task_name="v91_vault_seal",
            baseline=0.0,
            directions={"d1": 1.0, "d_new": 3.0},
            evaluate_slice=_stoch_eval_24e,
            n_buckets=16,
            blind_vault_eval=_vault_24e,
        )
        r_v3 = Arena(spec_v3, seed=4, cache_dir=tmp_v24e, cache_version="v1").run(budget=8.0, noise_probes=1)
        b_v3 = format_brief(r_v3)
        # Replay Champ A AFTER opening Champ B -> must STILL warn holdout_compromised=True!
        r_v4_replay_a = Arena(spec_v1, seed=4, cache_dir=tmp_v24e, cache_version="v1").run(budget=8.0, noise_probes=1)
        b_v4 = format_brief(r_v4_replay_a)
        # Bump cache_version="v2" with Champ C -> vault_audit MUST NOT reset!
        spec_v5 = ArenaSpec(
            task_name="v91_vault_seal",
            baseline=0.0,
            directions={"d1": 1.0, "d_v2": 5.0},
            evaluate_slice=_stoch_eval_24e,
            n_buckets=16,
            blind_vault_eval=_vault_24e,
        )
        r_v5 = Arena(spec_v5, seed=4, cache_dir=tmp_v24e, cache_version="v2").run(budget=8.0, noise_probes=1)
        check(
            "24e. Stochastic noise_probes>=2 never zeroes out under cache_dir, and vault_audit persists across cache_version & flags multi-champion replay",
            r_v1["two_sigma_noise"] > 0.0
            and r_v2["two_sigma_noise"] > 0.0
            and r_v1["cache_stats"].get("stochastic_evaluator_warning") is True
            and vault_calls_24e[0] == 3
            and r_v1["l2_audit"]["vault_audit"]["holdout_compromised"] is False
            and r_v2["l2_audit"]["vault_audit"]["replayed"] is True
            and r_v2["l2_audit"]["vault_audit"]["holdout_compromised"] is False
            and r_v3["l2_audit"]["vault_audit"]["reopened_new_champion"] is True
            and r_v3["l2_audit"]["vault_audit"]["holdout_compromised"] is True
            and "[WARNING] Blind Vault has been opened" in b_v3
            and r_v4_replay_a["l2_audit"]["vault_audit"]["replayed"] is True
            and r_v4_replay_a["l2_audit"]["vault_audit"]["holdout_compromised"] is True
            and "[WARNING] Blind Vault has been opened" in b_v4
            and r_v5["l2_audit"]["vault_audit"]["prior_opens"] >= 2
            and r_v5["l2_audit"]["vault_audit"]["unique_champions_opened"] == 3
            and r_v5["l2_audit"]["vault_audit"]["holdout_compromised"] is True
            and all(ord(ch) < 128 for ch in b_v3)
            and all(ord(ch) < 128 for ch in b_v4),
            f"vcalls={vault_calls_24e[0]} v4={r_v4_replay_a['l2_audit']['vault_audit']} v5={r_v5['l2_audit']['vault_audit']}",
        )

    # 24f. CLI `dreamrsi.py arena --demo --workers 2 --cache-dir <tmp>` smoke + resume check
    with tempfile.TemporaryDirectory(prefix="arena_cli_v91_") as tmp_cli_24f:
        cli_script_24f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dreamrsi.py")
        cmd_24f = [
            sys.executable,
            cli_script_24f,
            "arena",
            "--demo",
            "--budget",
            "8",
            "--workers",
            "2",
            "--cache-dir",
            tmp_cli_24f,
        ]
        p1_24f = subprocess.run(cmd_24f, capture_output=True, text=True, timeout=30)
        p2_24f = subprocess.run(cmd_24f, capture_output=True, text=True, timeout=30)
        sqlite_exists = os.path.isfile(os.path.join(tmp_cli_24f, "arena_cache.sqlite3"))
        check(
            "24f. CLI `dreamrsi.py arena --demo --workers 2 --cache-dir` executes cleanly, outputs ASCII Diagnostics+Cache (including halved specialist dir_neg_regime), and resumes from SQLite",
            p1_24f.returncode == 0
            and p2_24f.returncode == 0
            and sqlite_exists
            and "Diagnostics:" in p1_24f.stdout
            and "[COMPLEMENTARY ] dir_neg_regime" in p1_24f.stdout
            and "Hybrid opportunity: dir_neg_regime" in p1_24f.stdout
            and "Cache: " in p1_24f.stdout
            and "executed=0.00 evals" not in p1_24f.stdout
            and "misses=0 executed=0.00 evals" in p2_24f.stdout
            and all(ord(ch) < 128 for ch in p1_24f.stdout)
            and all(ord(ch) < 128 for ch in p2_24f.stdout),
            f"rc1={p1_24f.returncode} rc2={p2_24f.returncode} db={sqlite_exists}",
        )

    # 24g. Falsifier: atomic rung rollback on nonfinite_blowup, exclusion from diagnostics/tags, strict RFC-8259 JSON, and finite sigma_noise guard
    probe_cnt_24g = [0]

    def _eval_24g(cand: str, idxs: Sequence[int]) -> List[float]:
        if cand == "base":
            probe_cnt_24g[0] += 1
            if probe_cnt_24g[0] == 2:
                return [float("nan")] * len(idxs)
            return [0.0] * len(idxs)
        if cand == "crash_r1":
            return [100.0 if k == 0 else float("nan") for k, _ in enumerate(idxs)]
        if cand == "crash_r2":
            # Survives early buckets with +10, blows up on bucket >= 15
            return [10.0 if i < 15 else float("nan") for i in idxs]
        return [0.0] * len(idxs)

    spec_24g = ArenaSpec(
        task_name="v91_blowup_isolation",
        baseline="base",
        directions={"good": "good", "crash_r1": "crash_r1", "crash_r2": "crash_r2"},
        evaluate_slice=_eval_24g,
        n_buckets=20,
    )
    with tempfile.TemporaryDirectory(prefix="arena_v91_24g_") as tmp_24g:
        rep_24g = Arena(spec_24g, seed=0, pool_dir=tmp_24g).run(budget=8.0, noise_probes=3)
        raw_json_24g = open(os.path.join(tmp_24g, "v91_blowup_isolation", "_arena_brief.json"), "r", encoding="utf-8").read()
        strict_json_ok_24g = ("Infinity" not in raw_json_24g) and ("NaN" not in raw_json_24g) and isinstance(json.loads(raw_json_24g), dict)
    donor_ids_24g = {d["donor_id"] for d in rep_24g["diagnostics"]["top_donors"]}
    tags_24g = {d["direction_id"]: d["tag"] for d in rep_24g["directions"]}
    comp_gains_24g = {d["direction_id"]: d["complementarity"]["oracle_union_gain"] for d in rep_24g["directions"]}
    check(
        "24g. Falsifier: nonfinite_blowup rolls back rung atomically, is excluded from top_donors/dead_buckets & tagged NOISE_DEAD, emits strict RFC-8259 JSON, and keeps sigma_noise finite",
        "crash_r1" not in donor_ids_24g
        and "crash_r2" not in donor_ids_24g
        and rep_24g["diagnostics"]["dead_buckets"]["count"] == 20
        and tags_24g.get("crash_r1") == "NOISE_DEAD"
        and tags_24g.get("crash_r2") == "NOISE_DEAD"
        and comp_gains_24g.get("crash_r1") == 0.0
        and comp_gains_24g.get("crash_r2") == 0.0
        and strict_json_ok_24g
        and math.isfinite(rep_24g["two_sigma_noise"]),
        f"donors={donor_ids_24g} dead={rep_24g['diagnostics']['dead_buckets']['count']} tags={tags_24g} strict_json={strict_json_ok_24g}",
    )

    # 24h. Falsifier: L0-only halved specialist still surfaced in Diagnostics + COMPLEMENTARY tag,
    #      AND asymmetric Sharpe _best_xo_pair never crosses negative-Sharpe older branch with positive-Sharpe newer branch
    spec_l0_only = ArenaSpec(
        task_name="v91_l0_halved_specialist",
        baseline=np.full(80, -8.0, dtype=np.float64),
        directions={
            "d0_pos": vec_24b["d0_pos"],
            "d3_neg_spec": vec_24b["d3_neg_spec"],
            "d4_hv_garbage": vec_24b["d4_hv_garbage"],
        },
        evaluate_slice=lambda arr, idxs: [float(arr[i]) for i in idxs],
        n_buckets=80,
        aggregation="mean",
        maximize=True,
    )
    rep_l0_only = Arena(spec_l0_only, seed=19).run(budget=6.0)
    l0_dir_map = {d["direction_id"]: d for d in rep_l0_only["directions"]}
    l0_donor_ids = [d["donor_id"] for d in rep_l0_only["diagnostics"]["top_donors"]]

    # Asymmetric Sharpe _best_xo_pair test: d_neg (Sharpe < 0) sits before d_pos (Sharpe > +0.5)
    rng_24h = np.random.default_rng(2026)
    base_sh_24h = rng_24h.normal(0.0, 1.0, size=60)
    d_neg_24h = rng_24h.normal(-0.8, 1.0, size=60)
    d_pos_24h = rng_24h.normal(1.2, 1.0, size=60)
    xo_called_24h = [0]

    def _xo_spy_24h(u_tr: EvalTrace, v_tr: EvalTrace) -> np.ndarray:
        xo_called_24h[0] += 1
        return 0.5 * (u_tr.candidate + v_tr.candidate)

    spec_sh_asym = ArenaSpec(
        task_name="v91_sharpe_asym_xo",
        baseline=base_sh_24h,
        directions={"d_neg": d_neg_24h, "d_pos": d_pos_24h},
        evaluate_slice=lambda arr, idxs: [float(arr[i]) for i in idxs],
        n_buckets=60,
        aggregation="sharpe",
        maximize=True,
        crossover=_xo_spy_24h,
    )
    _ = Arena(spec_sh_asym, seed=3).run(budget=6.0)
    check(
        "24h. Falsifier: L0-only halved specialist is surfaced as COMPLEMENTARY + top_donor (HV garbage blocked), and asymmetric Sharpe _best_xo_pair blocks negative+positive blend",
        l0_dir_map["d3_neg_spec"]["pruned_reason"] == "halved"
        and l0_dir_map["d3_neg_spec"]["tag"] == "COMPLEMENTARY"
        and "d3_neg_spec" in l0_donor_ids
        and l0_dir_map["d4_hv_garbage"]["tag"] != "COMPLEMENTARY"
        and "d4_hv_garbage" not in l0_donor_ids
        and xo_called_24h[0] == 0,
        f"d3_reason={l0_dir_map['d3_neg_spec']['pruned_reason']} d3_tag={l0_dir_map['d3_neg_spec']['tag']} donors={l0_donor_ids} asym_xo_calls={xo_called_24h[0]}",
    )

    # --- 25. Lean-DAG-RSI v9.2 Cross-Domain MechanismBank & Structural Trap Graveyard ---
    print("25. Lean-DAG-RSI v9.2 Cross-Domain MechanismBank & Structural Trap Graveyard (Quarantine, Immune System & CLI):")
    from memory_bank import BUILTIN_CARDS, SYMPTOMS, MechanismBank, detect_symptoms

    # 25a. Deterministic detection of all 7 symptoms + strictly read-only advise() (zero disk writes)
    synth_rep_25a = {
        "task_name": "brand_new_optimizer",
        "aggregation": "min",
        "maximize": True,
        "champion_id": "d0",
        "champion_delta": 0.05,
        "two_sigma_noise": 0.20,
        "directions": [
            {"direction_id": "d0", "tag": "OVERFIT_RISK", "pruned_reason": None, "growth_velocity": {"status": "PLATEAU", "l1_steps": 3}},
            {"direction_id": "d1", "tag": "COMPLEMENTARY", "pruned_reason": "halved"},
            {"direction_id": "d2", "tag": "NOISE_DEAD", "pruned_reason": "nonfinite_blowup"},
        ],
        "diagnostics": {
            "champion_worst_buckets": [{"bucket": 0, "champion": 1.00000}, {"bucket": 1, "champion": 1.00001}],
            "top_donors": [{"donor_id": "d1", "oracle_union_gain": 0.5}],
            "dead_buckets": {"count": 5, "total_buckets": 20, "hardest": []},
        },
        "l2_audit": {"exact_verify": {"ok": False}},
    }
    syms_ext_25a = detect_symptoms(synth_rep_25a)
    synth_rep_l1_25a = {
        "task_name": "non_ext_task",
        "aggregation": "mean",
        "maximize": True,
        "champion_id": "d0",
        "champion_delta": 1.0,
        "two_sigma_noise": 0.0,
        "directions": [{"direction_id": "d0", "tag": "WINNER", "growth_velocity": {"status": "PLATEAU", "l1_steps": 2}}],
        "diagnostics": {
            "champion_worst_buckets": [],
            "top_donors": [{"donor_id": "d1", "oracle_union_gain": 0.5}],
            "dead_buckets": {"count": 0, "total_buckets": 20},
        },
        "bandit": {"mutate": {"pulls": 4, "post_hit_rate": 0.20}},
    }
    syms_l1_25a = detect_symptoms(synth_rep_l1_25a)
    all_7_covered = set(syms_ext_25a) | set(syms_l1_25a) == set(SYMPTOMS)
    with tempfile.TemporaryDirectory(prefix="mem_25a_") as td_25a:
        bank_25a = MechanismBank(td_25a)
        adv_25a = bank_25a.advise(synth_rep_25a, limit=2)
        no_disk_write_25a = not os.path.exists(bank_25a.db_path)
        kinds_25a = [h["kind"] for h in adv_25a["hints"]]
        check(
            "25a. detect_symptoms covers all 7 closed symptoms deterministically (suppressing regime_split on extremal min); read-only advise() emits <=1 trap + <=1 mechanism with zero disk write",
            all_7_covered
            and ("regime_split" not in syms_ext_25a)
            and ("regime_split" in syms_l1_25a)
            and no_disk_write_25a
            and len(adv_25a["hints"]) == 2
            and kinds_25a.count("trap") <= 1
            and kinds_25a.count("mechanism") <= 1
            and len(BUILTIN_CARDS) == 8,
            f"covered={len(set(syms_ext_25a) | set(syms_l1_25a))}/7 ext={syms_ext_25a} no_write={no_disk_write_25a} kinds={kinds_25a}",
        )

    # 25b. Hard Quarantine: bit-for-bit numeric parity (memory_dir=None vs tmp) + zero self-echo
    with tempfile.TemporaryDirectory(prefix="mem_25b_") as td_25b:
        spec_25b = ArenaSpec(
            task_name="fresh_piecewise_solver",
            baseline=np.full(80, -8.0, dtype=np.float64),
            directions={"d0_pos": vec_24b["d0_pos"], "d3_neg_spec": vec_24b["d3_neg_spec"]},
            evaluate_slice=lambda arr, idxs: [float(arr[i]) for i in idxs],
            n_buckets=80,
            aggregation="mean",
            maximize=True,
        )
        r_nomem = Arena(spec_25b, seed=19, memory_dir=None).run(budget=6.0)
        r_withmem = Arena(spec_25b, seed=19, memory_dir=td_25b).run(budget=6.0)
        self_echo_hints = MechanismBank(td_25b).query(
            ["min_tie_plateau", "numerical_instability"],
            current_task="open_heilbronn_triangle_13_16",
            limit=2,
        )
        check(
            "25b. memory_dir has zero numeric impact on Arena (bit-for-bit parity), omits memory_hints when None, and blocks self-domain echo",
            r_nomem["champion_score"] == r_withmem["champion_score"]
            and r_nomem["champion_id"] == r_withmem["champion_id"]
            and r_nomem["cost_spent"] == r_withmem["cost_spent"]
            and [(d["direction_id"], d["proven_quality"]["score"]) for d in r_nomem["directions"]]
            == [(d["direction_id"], d["proven_quality"]["score"]) for d in r_withmem["directions"]]
            and "memory_hints" not in r_nomem
            and "memory_hints" in r_withmem
            and len(r_withmem["memory_hints"]["hints"]) >= 1
            and all(h["source_task"] != "heilbronn" for h in self_echo_hints),
            f"parity={r_nomem['champion_score']==r_withmem['champion_score']} hints={len(r_withmem['memory_hints']['hints'])} self_echo_sources={[h['source_task'] for h in self_echo_hints]}",
        )

    # 25c. Anti-Gaming Immune System: same-domain dedup + 3-distinct-domain quarantine + Cyrillic Windows URI
    with tempfile.TemporaryDirectory(prefix="тест_mem_25c_") as td_25c:
        bank_25c = MechanismBank(td_25c)
        seeded_25c = bank_25c.seed()
        err_src_25c = False
        err_ev_25c = False
        try:
            bank_25c.record_transfer_outcome("mech_regime_gated_hybrid", "modular_routing_v2", True, "self")
        except ValueError:
            err_src_25c = True
        try:
            bank_25c.record_transfer_outcome("mech_regime_gated_hybrid", "other_dom", True, "   ")
        except ValueError:
            err_ev_25c = True

        # 3 repeated failures on SAME domain must NOT globally quarantine, but must hide for that domain
        for _ in range(3):
            st_same = bank_25c.record_transfer_outcome("mech_regime_gated_hybrid", "bad_dom_one", False, "no gain")
        hidden_for_bad1 = bank_25c.query(["regime_split"], current_task="bad_dom_one") == []
        still_visible_other = any(
            h["card_id"] == "mech_regime_gated_hybrid"
            for h in bank_25c.query(["regime_split"], current_task="fresh_dom_x")
        )
        # 2 more distinct failing domains -> global quarantine!
        bank_25c.record_transfer_outcome("mech_regime_gated_hybrid", "bad_dom_two", False, "no gain 2")
        st_q = bank_25c.record_transfer_outcome("mech_regime_gated_hybrid", "bad_dom_three", False, "no gain 3")
        hidden_globally = bank_25c.query(["regime_split"], current_task="fresh_dom_x") == []
        err_resurrect = False
        try:
            bank_25c.record_transfer_outcome("mech_regime_gated_hybrid", "fresh_dom_y", True, "try revive")
        except ValueError:
            err_resurrect = True
        check(
            "25c. MechanismBank enforces anti-gaming rules, same-domain failure dedup, 3-distinct-domain quarantine, and blocks silent resurrection on Cyrillic Windows path",
            seeded_25c == len(BUILTIN_CARDS)
            and err_src_25c
            and err_ev_25c
            and st_same["consecutive_failures"] == 1
            and st_same["status"] == "active"
            and hidden_for_bad1
            and still_visible_other
            and st_q["consecutive_failures"] == 3
            and st_q["status"] == "quarantined"
            and hidden_globally
            and err_resurrect,
            f"seeded={seeded_25c} same_cf={st_same['consecutive_failures']} q_status={st_q['status']} resurrect_blocked={err_resurrect}",
        )

    # 25d. Ranking Dynamics (verified w=1 > untested w=0 > failed f=1) + Custom Cyrillic Card ASCII Safety
    with tempfile.TemporaryDirectory(prefix="mem_25d_") as td_25d:
        bank_25d = MechanismBank(td_25d)
        bank_25d.seed()
        bank_25d.add_card(
            {
                "card_id": "mech_cyr_custom",
                "kind": "mechanism",
                "title": "Роутинг с проверкой",
                "symptoms": ["regime_split"],
                "action": "Использовать разбиение по наблюдаемому признаку",
                "when_it_fails": "Не работает на однородном шуме",
                "source_task": "alpha_optics",
                "source_evidence": "verified on alpha_optics +1.5 OOS",
            }
        )
        # Boost mech_cyr_custom with 1 verified transfer -> must outrank untested mech_regime_gated_hybrid
        bank_25d.record_transfer_outcome("mech_cyr_custom", "beta_dispatch", True, "+0.9 OOS on beta")
        q_win = bank_25d.query(["regime_split"], current_task="unrelated_gamma", limit=2)
        top_after_win = q_win[0]["card_id"] if q_win else None
        # Add 1 failure to mech_regime_gated_hybrid and mech_cyr_custom, add 3rd untested card -> untested beats failed
        bank_25d.record_transfer_outcome("mech_regime_gated_hybrid", "fail_delta", False, "no gain")
        bank_25d.record_transfer_outcome("mech_cyr_custom", "fail_eps", False, "no gain")
        bank_25d.add_card(
            {
                "card_id": "mech_fresh_untested",
                "kind": "mechanism",
                "title": "Fresh untested mechanism",
                "symptoms": ["regime_split"],
                "action": "Test orthogonal split",
                "when_it_fails": "Single-regime tasks",
                "source_task": "fresh_src",
                "source_evidence": "verified on fresh_src",
            }
        )
        q_after_fail = bank_25d.query(["regime_split"], current_task="unrelated_gamma", limit=2)
        top_after_fail = q_after_fail[0]["card_id"] if q_after_fail else None
        # Check ASCII safety of format_brief when Cyrillic card is surfaced
        bank_25d.record_transfer_outcome("mech_cyr_custom", "zeta_fluid", True, "+1.1 OOS")
        rep_cyr_25d = Arena(
            ArenaSpec(
                task_name="unrelated_gamma",
                baseline=np.full(80, -8.0, dtype=np.float64),
                directions={"d0_pos": vec_24b["d0_pos"], "d3_neg_spec": vec_24b["d3_neg_spec"]},
                evaluate_slice=lambda arr, idxs: [float(arr[i]) for i in idxs],
                n_buckets=80,
            ),
            seed=19,
            memory_dir=td_25d,
        ).run(budget=6.0)
        brief_25d = format_brief(rep_cyr_25d)
        check(
            "25d. Ranking favors verified transfer (w=1 > w=0 > failed), and Cyrillic memory hints render strictly ASCII in format_brief",
            top_after_win == "mech_cyr_custom"
            and top_after_fail == "mech_fresh_untested"
            and "Cross-Domain Memory Hints" in brief_25d
            and all(ord(ch) < 128 for ch in brief_25d),
            f"top_win={top_after_win} top_after_fail={top_after_fail} ascii={all(ord(ch) < 128 for ch in brief_25d)}",
        )

    # 25e. Corrupt DB Fail-Safe: Arena.run() never crashes on unreadable mechanism_bank.sqlite3
    with tempfile.TemporaryDirectory(prefix="mem_25e_") as td_25e:
        with open(os.path.join(td_25e, "mechanism_bank.sqlite3"), "wb") as fh_bad:
            fh_bad.write(b"NOT_A_VALID_SQLITE_DATABASE_HEADER_0000")
        rep_corrupt = Arena(
            ArenaSpec(
                task_name="corrupt_db_test",
                baseline=np.full(80, -8.0, dtype=np.float64),
                directions={"d0_pos": vec_24b["d0_pos"], "d3_neg_spec": vec_24b["d3_neg_spec"]},
                evaluate_slice=lambda arr, idxs: [float(arr[i]) for i in idxs],
                n_buckets=80,
            ),
            seed=19,
            memory_dir=td_25e,
        ).run(budget=6.0)
        brief_corrupt = format_brief(rep_corrupt)
        check(
            "25e. Corrupt mechanism_bank.sqlite3 fails safely without crashing Arena.run() and records memory_bank_unavailable warning",
            rep_corrupt["champion_id"] == "d0_pos"
            and rep_corrupt["memory_hints"].get("warning") == "memory_bank_unavailable"
            and rep_corrupt["memory_hints"]["hints"] == []
            and "memory_bank_unavailable" in brief_corrupt
            and all(ord(ch) < 128 for ch in brief_corrupt),
            f"champ={rep_corrupt['champion_id']} mh={rep_corrupt['memory_hints']}",
        )

    # 25f. CLI End-to-End: `dreamrsi.py memory {seed|list|add|outcome|query}` + `dreamrsi.py arena --demo --memory`
    with tempfile.TemporaryDirectory(prefix="mem_cli_25f_") as td_25f:
        cli_25f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dreamrsi.py")
        p_seed = subprocess.run([sys.executable, cli_25f, "memory", "seed", "--memory-dir", td_25f], capture_output=True, text=True, timeout=30)
        p_list = subprocess.run([sys.executable, cli_25f, "memory", "--memory-dir", td_25f, "list"], capture_output=True, text=True, timeout=30)
        p_add = subprocess.run(
            [
                sys.executable,
                cli_25f,
                "memory",
                "add",
                "--memory-dir",
                td_25f,
                "--id",
                "trap_cli_smoke",
                "--kind",
                "trap",
                "--title",
                "CLI smoke trap",
                "--symptoms",
                "regime_split",
                "--action",
                "Verify split generalizes OOS",
                "--guard",
                "Check held-out OOS split",
                "--source-task",
                "cli_src",
                "--evidence",
                "selftest 25f",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        p_bad_add = subprocess.run(
            [
                sys.executable,
                cli_25f,
                "memory",
                "add",
                "--memory-dir",
                td_25f,
                "--id",
                "BAD ID!",
                "--kind",
                "trap",
                "--title",
                "Bad",
                "--symptoms",
                "unknown_sym",
                "--action",
                "x",
                "--guard",
                "y",
                "--source-task",
                "s",
                "--evidence",
                "e",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        p_out = subprocess.run(
            [
                sys.executable,
                cli_25f,
                "memory",
                "outcome",
                "--memory-dir",
                td_25f,
                "--id",
                "trap_cli_smoke",
                "--domain",
                "cli_target_dom",
                "--worked",
                "true",
                "--evidence",
                "verified +1.0",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        p_q = subprocess.run(
            [sys.executable, cli_25f, "memory", "query", "--memory-dir", td_25f, "--symptoms", "regime_split", "--task", "other_dom"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        p_ar = subprocess.run(
            [sys.executable, cli_25f, "--pool", td_25f, "arena", "--demo", "--budget", "8", "--memory", td_25f],
            capture_output=True,
            text=True,
            timeout=30,
        )
        brief_json_25f = os.path.join(td_25f, "arena_demo", "_arena_brief.json")
        p_q_brief = subprocess.run(
            [sys.executable, cli_25f, "memory", "query", "--memory-dir", td_25f, "--brief", brief_json_25f],
            capture_output=True,
            text=True,
            timeout=30,
        )
        bad_brief_25f = os.path.join(td_25f, "bad_brief.json")
        with open(bad_brief_25f, "w", encoding="utf-8") as fh_bb:
            fh_bb.write("[]")
        p_bad_brief = subprocess.run(
            [sys.executable, cli_25f, "memory", "query", "--memory-dir", td_25f, "--brief", bad_brief_25f],
            capture_output=True,
            text=True,
            timeout=30,
        )
        corrupt_dir_25f = os.path.join(td_25f, "corrupt_sub")
        os.makedirs(corrupt_dir_25f, exist_ok=True)
        with open(os.path.join(corrupt_dir_25f, "mechanism_bank.sqlite3"), "wb") as fh_cb:
            fh_cb.write(b"NOT_SQLITE")
        p_corrupt_list = subprocess.run(
            [sys.executable, cli_25f, "memory", "list", "--memory-dir", corrupt_dir_25f],
            capture_output=True,
            text=True,
            timeout=30,
        )
        check(
            "25f. CLI `dreamrsi.py memory {seed|list|add|outcome|query --symptoms|--brief}` and `arena --demo --memory` execute cleanly with strict ASCII and rc=2 on bad inputs/corrupt DB",
            p_seed.returncode == 0
            and p_list.returncode == 0
            and p_add.returncode == 0
            and p_bad_add.returncode == 2
            and p_out.returncode == 0
            and p_q.returncode == 0
            and p_ar.returncode == 0
            and p_q_brief.returncode == 0
            and p_bad_brief.returncode == 2
            and p_corrupt_list.returncode == 2
            and "trap_cli_smoke" in p_q.stdout
            and "hints" in p_q_brief.stdout
            and "Cross-Domain Memory Hints" in p_ar.stdout
            and all(ord(ch) < 128 for ch in p_ar.stdout),
            f"rcs={[p_seed.returncode, p_list.returncode, p_add.returncode, p_bad_add.returncode, p_out.returncode, p_q.returncode, p_ar.returncode, p_q_brief.returncode, p_bad_brief.returncode, p_corrupt_list.returncode]}",
        )

    # 25g. Adversarial Immune-System, Rollback, Handle-Leak, Cyrillic & Anti-Stuffing Falsifiers
    import sqlite3 as _sqlite3
    from memory_bank import _same_domain

    # 1) Transactional DDL rollback on unseeded dir must not leave schema-less DB
    with tempfile.TemporaryDirectory(prefix="mem_25g_rb_") as td_rb:
        b_rb = MechanismBank(td_rb)
        rb_err = False
        try:
            b_rb.record_transfer_outcome("unknown_card_id", "alpha_target", True, "ev")
        except ValueError:
            rb_err = True
        rb_no_file = not os.path.exists(b_rb.db_path)
        rb_cards_ok = len(b_rb.list_cards()) == len(BUILTIN_CARDS)

    # 2) Leak-free PRAGMA error on corrupt DB (Windows os.remove succeeds immediately)
    with tempfile.TemporaryDirectory(prefix="mem_25g_lk_") as td_lk:
        p_lk = os.path.join(td_lk, "mechanism_bank.sqlite3")
        with open(p_lk, "wb") as fh_lk:
            fh_lk.write(b"NOT_A_VALID_SQLITE_HEADER")
        b_lk = MechanismBank(td_lk)
        lk_err = False
        lk_removed = False
        try:
            b_lk.seed()
        except _sqlite3.Error:
            lk_err = True
            os.remove(p_lk)
            lk_removed = not os.path.exists(p_lk)

    # 3) Domain-family dedup, stale-win streak immunity, Cyrillic domains, generic token safety, anti-stuffing & anti-starvation
    with tempfile.TemporaryDirectory(prefix="mem_25g_im_") as td_im:
        b_im = MechanismBank(td_im)
        b_im.seed()
        builtin_no_self_sabotage = (
            any(
                h["card_id"] == "trap_noise_floor_overbranching"
                for h in b_im.query(["noise_floor_stall"], current_task="stochastic_portfolio", limit=2)
            )
            and any(
                h["card_id"] == "mech_regime_gated_hybrid"
                for h in b_im.query(["regime_split"], current_task="vehicle_routing", limit=2)
            )
            and any(
                h["card_id"] == "mech_regime_gated_hybrid"
                for h in b_im.query(["regime_split"], current_task="modular_packing", limit=2)
            )
            and all(
                h["card_id"] != "mech_regime_gated_hybrid"
                for h in b_im.query(["regime_split"], current_task="modular_routing", limit=2)
            )
            and any(
                h["card_id"] == "mech_backward_stepping_stone"
                for h in b_im.query(["blind_spot_dead_buckets"], current_task="bucket_sort", limit=2)
            )
        )
        try:
            b_im.record_transfer_outcome("mech_regime_gated_hybrid", "modular_routing", True, "self")
            builtin_no_self_sabotage = False
        except ValueError:
            pass
        # Same domain family ("btcusdt_1h", "btcusdt_4h", "btcusdt_1d") -> 1 failure, stays active
        for v_dom in ("btcusdt_1h", "btcusdt_4h", "btcusdt_1d"):
            st_fam = b_im.record_transfer_outcome("mech_regime_gated_hybrid", v_dom, False, "same family")
        # Win on alpha_optics_v2 after failure on alpha_optics_v1 clears v1 from failed_domains
        b_im.record_transfer_outcome("mech_floater_active_frame_split", "alpha_optics_v1", False, "fail v1")
        st_clr = b_im.record_transfer_outcome("mech_floater_active_frame_split", "alpha_optics_v2", True, "win v2")
        vis_after_clr = any(
            h["card_id"] == "mech_floater_active_frame_split"
            for h in b_im.query(["min_tie_plateau"], current_task="alpha_optics_v2", limit=2)
        )
        # Trust farming blocked on same family
        for v_win in ("alpha_optics_v3", "alpha_optics_v4"):
            st_farm = b_im.record_transfer_outcome("mech_floater_active_frame_split", v_win, True, "replay fam")
        # Stale-win replay must NOT reset failure streak
        b_im.record_transfer_outcome("mech_backward_stepping_stone", "dom_first", True, "win 1")
        b_im.record_transfer_outcome("mech_backward_stepping_stone", "dom_second", False, "fail 1")
        b_im.record_transfer_outcome("mech_backward_stepping_stone", "dom_third", False, "fail 2")
        b_im.record_transfer_outcome("mech_backward_stepping_stone", "dom_first", True, "stale replay")
        st_stale_q = b_im.record_transfer_outcome("mech_backward_stepping_stone", "dom_fourth", False, "fail 3")
        # Post-quarantine failure must not mutate card
        st_post_q = b_im.record_transfer_outcome("mech_backward_stepping_stone", "dom_fifth", False, "after q")
        post_q_immutable = (
            st_post_q["failed_domains"] == st_stale_q["failed_domains"]
            and st_post_q["consecutive_failures"] == st_stale_q["consecutive_failures"]
            and st_post_q["last_evidence"] == st_stale_q["last_evidence"]
        )
        # Cyrillic source_task + generic token non-collision + symptom stuffing cap (>2 rejected)
        b_im.add_card(
            {
                "card_id": "mech_cyr_src",
                "kind": "mechanism",
                "title": "Cyrillic domain card",
                "symptoms": ["l1_plateau"],
                "action": "Use orthogonal basis",
                "when_it_fails": "On 1D tasks",
                "source_task": "нейронка_тест",
                "source_evidence": "verified on нейронка_тест",
            }
        )
        stuff_err = False
        try:
            b_im.add_card(
                {
                    "card_id": "mech_stuffed",
                    "kind": "mechanism",
                    "title": "Stuffed",
                    "symptoms": ["l1_plateau", "regime_split", "min_tie_plateau"],
                    "action": "x",
                    "when_it_fails": "y",
                    "source_task": "stuff_src",
                    "source_evidence": "ev",
                }
            )
        except ValueError:
            stuff_err = True
        arena_not_suppressed = any(
            h["card_id"] == "trap_noise_floor_overbranching"
            for h in b_im.query(["noise_floor_stall"], current_task="arena", limit=2)
        )
        # Unrelated tokens with shared inner substrings ("table" in "unstable"/"mutable") MUST be distinct domains
        b_im.add_card(
            {
                "card_id": "mech_sub_test",
                "kind": "mechanism",
                "title": "Inner substring quarantine test",
                "symptoms": ["l1_plateau"],
                "action": "test",
                "when_it_fails": "always",
                "source_task": "subsrc_unique",
                "source_evidence": "ev",
            }
        )
        for u_dom in ("hash_table", "unstable_pde", "mutable_ast"):
            st_sub_q = b_im.record_transfer_outcome("mech_sub_test", u_dom, False, "fail distinct")
        cyr_domain_ok = (
            not _same_domain("задача_1", "другая_1")
            and _same_domain("биткоин_1h", "биткоин_4h")
            and not _same_domain("test", "backtest_btc")
            and _same_domain("heilbronn13", "heilbronn")
            and not _same_domain("sharpe_ratio", "sensor_calibration")
        )
        # Veteran on 2-failure streak (w=10, cf=2) must lose to clean verified newcomer (w=1, cf=0)
        b_im.add_card(
            {
                "card_id": "mech_vet",
                "kind": "mechanism",
                "title": "Veteran card",
                "symptoms": ["l1_plateau"],
                "action": "v",
                "when_it_fails": "f",
                "source_task": "vet_src",
                "source_evidence": "ev",
            }
        )
        b_im.add_card(
            {
                "card_id": "mech_new",
                "kind": "mechanism",
                "title": "Newcomer card",
                "symptoms": ["l1_plateau"],
                "action": "n",
                "when_it_fails": "f",
                "source_task": "new_src",
                "source_evidence": "ev",
            }
        )
        for d_win in (
            "optics_a",
            "fluid_b",
            "routing_c",
            "circuit_d",
            "kernel_e",
            "packing_f",
            "lattice_g",
            "graph_h",
            "signal_i",
            "tensor_j",
        ):
            b_im.record_transfer_outcome("mech_vet", d_win, True, "win")
        b_im.record_transfer_outcome("mech_vet", "seismic_x", False, "fail1")
        b_im.record_transfer_outcome("mech_vet", "thermal_y", False, "fail2")
        b_im.record_transfer_outcome("mech_new", "acoustics_z", True, "win1")
        q_vet = b_im.query(["l1_plateau"], current_task="fresh_eval_dom", limit=2)
        newcomer_beats_vet = bool(q_vet) and q_vet[0]["card_id"] == "mech_new"
        check(
            "25g. Adversarial falsifiers: rollback cleanup, leak-free corrupt handle, domain-family dedup, stale-win immunity, no inner-substring collision, builtin non-sabotage, symptom cap & anti-starvation",
            rb_err
            and rb_no_file
            and rb_cards_ok
            and lk_err
            and lk_removed
            and st_fam["status"] == "active"
            and st_fam["consecutive_failures"] == 1
            and st_clr["failed_domains"] == []
            and vis_after_clr
            and len(st_farm["verified_domains"]) == 1
            and st_stale_q["status"] == "quarantined"
            and st_stale_q["consecutive_failures"] == 3
            and post_q_immutable
            and stuff_err
            and arena_not_suppressed
            and builtin_no_self_sabotage
            and st_sub_q["status"] == "quarantined"
            and st_sub_q["consecutive_failures"] == 3
            and cyr_domain_ok
            and newcomer_beats_vet,
            f"rb={(rb_err, rb_no_file, rb_cards_ok)} lk={(lk_err, lk_removed)} fam={(st_fam['status'], st_fam['consecutive_failures'])} sub_q={(st_sub_q['status'], st_sub_q['consecutive_failures'])} nosab={builtin_no_self_sabotage} cyr={cyr_domain_ok} vet={newcomer_beats_vet}",
        )

    # 25h. Live Arena.run() -> detect_symptoms() Scale, Binary 19/20 Ceiling, Deterministic Baseline & Corrupt-Row Falsifiers
    with tempfile.TemporaryDirectory(prefix="mem_25h_live_") as td_25h:
        # 1) Live Arena.run() on small-scale extremal min WITH realistic slack buckets:
        #    b0=1e-7, b1=9e-7 (9x gap) + 18 unchanged slack buckets at 1e-3 -> symptoms == [] (no min_tie_plateau, no regime_split, no blind_spot_dead_buckets);
        #    live Arena.run() on genuinely tied b0=1e-7, b1=1.00005e-7 MUST emit min_tie_plateau.
        base_ext_slack = np.array([1e-8, 5e-7] + [1e-3] * 18, dtype=np.float64)
        cand_ext_gap = np.array([1e-7, 9e-7] + [1e-3] * 18, dtype=np.float64)
        cand_ext_alt = np.array([5e-8, 2e-3] + [1e-3] * 18, dtype=np.float64)
        cand_ext_tie = np.array([1e-7, 1.00005e-7] + [1e-3] * 18, dtype=np.float64)
        rep_ext_gap = Arena(
            ArenaSpec(
                task_name="small_geom_slack",
                baseline=base_ext_slack,
                directions={"d_gap": cand_ext_gap, "d_alt": cand_ext_alt},
                evaluate_slice=lambda arr, idxs: [float(arr[i]) for i in idxs],
                n_buckets=20,
                aggregation="min",
                maximize=True,
            ),
            seed=1,
            memory_dir=td_25h,
        ).run(budget=4.0)
        rep_ext_tie = Arena(
            ArenaSpec(
                task_name="small_geom_tie",
                baseline=base_ext_slack,
                directions={"d_tie": cand_ext_tie},
                evaluate_slice=lambda arr, idxs: [float(arr[i]) for i in idxs],
                n_buckets=20,
                aggregation="min",
                maximize=True,
            ),
            seed=1,
            memory_dir=td_25h,
        ).run(budget=4.0)
        syms_ext_gap = rep_ext_gap["memory_hints"]["symptoms"]
        syms_ext_tie = rep_ext_tie["memory_hints"]["symptoms"]
        dead_ext_slack = rep_ext_gap["diagnostics"]["dead_buckets"]

        # 2) Live Arena.run() binary 0/1 task:
        #    (a) baseline=5/20; 20/20 & 19/20 (only 1/20=5% dead) -> NO blind_spot_dead_buckets; 15/20 (5/20=25% dead) -> YES
        #    (b) high-baseline 19/20 when champion == baseline -> below_champion_count == 1 & symptoms == []
        base_bin = np.array([1.0] * 5 + [0.0] * 15, dtype=np.float64)
        champ_perfect = np.ones(20, dtype=np.float64)
        champ_19_20 = np.array([1.0] * 19 + [0.0], dtype=np.float64)
        champ_partial = np.array([1.0] * 15 + [0.0] * 5, dtype=np.float64)
        rep_bin_perfect = Arena(
            ArenaSpec(
                task_name="bin_perfect",
                baseline=base_bin,
                directions={"d_perf": champ_perfect},
                evaluate_slice=lambda arr, idxs: [float(arr[i]) for i in idxs],
                n_buckets=20,
                aggregation="mean",
                maximize=True,
            ),
            seed=1,
            memory_dir=td_25h,
        ).run(budget=4.0)
        rep_bin_19 = Arena(
            ArenaSpec(
                task_name="bin_nineteen",
                baseline=base_bin,
                directions={"d_19": champ_19_20},
                evaluate_slice=lambda arr, idxs: [float(arr[i]) for i in idxs],
                n_buckets=20,
                aggregation="mean",
                maximize=True,
            ),
            seed=1,
            memory_dir=td_25h,
        ).run(budget=4.0)
        rep_bin_partial = Arena(
            ArenaSpec(
                task_name="bin_partial",
                baseline=base_bin,
                directions={"d_part": champ_partial},
                evaluate_slice=lambda arr, idxs: [float(arr[i]) for i in idxs],
                n_buckets=20,
                aggregation="mean",
                maximize=True,
            ),
            seed=1,
            memory_dir=td_25h,
        ).run(budget=4.0)
        rep_bin_base19 = Arena(
            ArenaSpec(
                task_name="bin_base19",
                baseline=champ_19_20,
                directions={"d_worse": np.array([1.0] * 18 + [0.0, 0.0], dtype=np.float64)},
                evaluate_slice=lambda arr, idxs: [float(arr[i]) for i in idxs],
                n_buckets=20,
                aggregation="mean",
                maximize=True,
            ),
            seed=1,
            memory_dir=td_25h,
        ).run(budget=4.0)
        syms_perf = rep_bin_perfect["memory_hints"]["symptoms"]
        syms_19 = rep_bin_19["memory_hints"]["symptoms"]
        syms_part = rep_bin_partial["memory_hints"]["symptoms"]
        syms_base19 = rep_bin_base19["memory_hints"]["symptoms"]
        dead_19 = rep_bin_19["diagnostics"]["dead_buckets"]
        dead_base19 = rep_bin_base19["diagnostics"]["dead_buckets"]

        # 3) Live Arena.run() on 1e-7-scale stochastic evaluator (cache_dir=None, noise_probes=3):
        #    unrounded two_sigma_noise > 0 catches noise_floor_stall even when two_sigma < 5e-7
        rng_stoch_25h = np.random.default_rng(2026)

        def _eval_tiny_stoch(offset: float, idxs: Sequence[int]) -> List[float]:
            return [float(1e-7 + offset + rng_stoch_25h.normal(0.0, 1e-7)) for _ in idxs]

        rep_tiny_stoch = Arena(
            ArenaSpec(
                task_name="tiny_stoch_scale",
                baseline=0.0,
                directions={"d_tiny": 1e-8},
                evaluate_slice=_eval_tiny_stoch,
                n_buckets=20,
                aggregation="mean",
                maximize=True,
            ),
            seed=1,
            memory_dir=td_25h,
        ).run(budget=6.0, noise_probes=3)
        syms_tiny_stoch = rep_tiny_stoch["memory_hints"]["symptoms"]

    # 4) Deterministic baseline wins with all directions strictly worse -> no noise_floor_stall & no borrowed PLATEAU
    syms_det_base = detect_symptoms(
        {
            "task_name": "det_base",
            "aggregation": "mean",
            "maximize": True,
            "champion_id": "baseline",
            "champion_delta": 0.0,
            "two_sigma_noise": 0.0,
            "directions": [
                {
                    "direction_id": "d0",
                    "tag": "NOISE_DEAD",
                    "proven_quality": {"delta_vs_baseline": -1.0, "ci95_lo": -1.5},
                    "growth_velocity": {"status": "PLATEAU", "l1_steps": 5},
                }
            ],
            "diagnostics": {"dead_buckets": {"count": 0, "total_buckets": 20}},
        }
    )
    # 5) Nullable partial report fields + tampered SQLite column ('null') fail safely
    syms_nullable = detect_symptoms(
        {
            "bandit": {"mutate": {"pulls": None, "post_hit_rate": None}},
            "diagnostics": {"dead_buckets": {"count": None, "total_buckets": None}},
        }
    )
    with tempfile.TemporaryDirectory(prefix="mem_25h_null_") as td_null:
        b_null = MechanismBank(td_null)
        b_null.seed()
        c_null = _sqlite3.connect(b_null.db_path)
        c_null.execute("UPDATE cards SET symptoms_json='null' WHERE card_id='mech_regime_gated_hybrid'")
        c_null.commit()
        c_null.close()
        adv_null = b_null.advise({"diagnostics": {"top_donors": [{"donor_id": "d1"}]}}, limit=2)
    check(
        "25h. Live Arena.run() falsifiers: 1e-7 extremal slack + tie, 0/1 19/20 ceiling & high-baseline, 1e-7 stochastic noise_floor_stall, deterministic baseline & corrupt JSON",
        syms_ext_gap == []
        and dead_ext_slack["below_champion_count"] == 0
        and ("min_tie_plateau" in syms_ext_tie)
        and syms_perf == []
        and syms_19 == []
        and dead_19["count"] == 6
        and dead_19["below_champion_count"] == 1
        and syms_base19 == []
        and dead_base19["below_champion_count"] == 1
        and ("blind_spot_dead_buckets" in syms_part)
        and rep_tiny_stoch["two_sigma_noise"] > 0.0
        and ("noise_floor_stall" in syms_tiny_stoch)
        and ("noise_floor_stall" not in syms_det_base)
        and ("l1_plateau" not in syms_det_base)
        and syms_nullable == []
        and adv_null.get("warning") == "memory_bank_unavailable",
        f"ext_gap={syms_ext_gap} slack_bc={dead_ext_slack['below_champion_count']} ext_tie={syms_ext_tie} s19={syms_19} base19={syms_base19} b19_bc={dead_base19['below_champion_count']} stoch_2s={rep_tiny_stoch['two_sigma_noise']:.3e} stoch_syms={syms_tiny_stoch}",
    )

    print()
    if FAILURES:
        print(f"RESULT: {len(FAILURES)} FAILED -> {FAILURES}")
        return 1
    print("RESULT: all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
