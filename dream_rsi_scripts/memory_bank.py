"""
Lean-DAG-RSI v9.2 Cross-Domain Mechanism Bank & Structural Trap Graveyard (`memory_bank.py`).

Pure Python stdlib module (zero numpy/LLM/embedding dependencies):
  - Indexes verified Structural Traps (`kind="trap"`, with `fast_falsifier`) and
    Transferable Mechanisms (`kind="mechanism"`, with `when_it_fails`) strictly
    by 7 deterministic structural symptoms observed in `Arena` reports.
  - Strict read-only quarantine: `advise()` / `query()` / `list_cards()` never
    write to disk when no DB exists, use `journal_mode=DELETE` + RFC-3986
    `?mode=ro` URI when a DB exists, return at most 2 hints (`<=1` trap + `<=1`
    mechanism) excluding self-domain echo, and fail safely on corrupt DBs.
  - Self-cleaning immune system: `record_transfer_outcome()` deduplicates by
    target domain (so 1 incompatible task cannot sabotage a healthy card) and
    auto-quarantines after 3 consecutive transfer failures across distinct domains.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import re
import sqlite3
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

if __package__:
    from .tree import default_pool_dir
else:
    from tree import default_pool_dir


SYMPTOM_PRIORITY: Dict[str, int] = {
    "overfit_regime_shift": 7,
    "numerical_instability": 6,
    "noise_floor_stall": 5,
    "min_tie_plateau": 4,
    "regime_split": 3,
    "l1_plateau": 2,
    "blind_spot_dead_buckets": 1,
}

SYMPTOMS: Tuple[str, ...] = tuple(SYMPTOM_PRIORITY.keys())

_CARD_ID_RE = re.compile(r"^[a-z0-9_]{3,64}$")
_VERSION_TOKEN_RE = re.compile(r"^v\d+$")
_GENERIC_TOKENS = frozenset(
    {
        "arena",
        "demo",
        "task",
        "test",
        "bench",
        "benchmark",
        "model",
        "solver",
        "domain",
        "run",
        "exp",
        "experiment",
        "v9",
        "open",
        "triangle",
        "problem",
        "crack",
        "other",
        "fresh",
        "custom",
        "target",
        "source",
        "задача",
        "тест",
        "арена",
        "демо",
        "модель",
        "версия",
        "пример",
        "проба",
    }
)


def _norm_domain(text: str) -> str:
    s = re.sub(r"[^\w]+", "_", str(text).casefold(), flags=re.UNICODE)
    return re.sub(r"_+", "_", s).strip("_")


def _domain_tokens(norm: str) -> set[str]:
    out: set[str] = set()
    for raw in norm.split("_"):
        if not raw or raw.isdigit() or _VERSION_TOKEN_RE.match(raw):
            continue
        t = re.sub(r"\d+$", "", raw)
        if len(t) >= 5 and t not in _GENERIC_TOKENS:
            out.add(t)
    return out


def _same_domain(current_task: str, other_domain: str) -> bool:
    a = _norm_domain(current_task)
    b = _norm_domain(other_domain)
    if not a or not b:
        return False
    if a == b:
        return True
    toks_a = _domain_tokens(a)
    toks_b = _domain_tokens(b)
    return bool(toks_a and toks_b and (toks_a <= toks_b or toks_b <= toks_a))


def _is_finite_num(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        f = float(val)
        return int(f) if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# 8 Verified Builtin Starter Cards (strictly drawn from proven repo results)
# ---------------------------------------------------------------------------

BUILTIN_CARDS: Tuple[Dict[str, Any], ...] = (
    # --- 4 Structural Traps (Graveyard) ---
    {
        "card_id": "trap_chronological_overfit",
        "kind": "trap",
        "title": "Chronological Dev gain collapses on future regime",
        "symptoms": ["overfit_regime_shift"],
        "action": "Enforce strict purge gap (dev_last_label_ts < vault_first_open_ts), freeze feature scalers on Dev only, and gate promotion on single-shot BlindVaultGuard.",
        "guard_condition": "Check slice_parity_max_diff == 0.0 and compare Dev delta vs single-shot chronological Blind Vault delta; flag OVERFIT_RISK when vault delta <= 0 < dev delta.",
        "source_task": "btcusdt",
        "source_evidence": "BTCUSDT 1h (24,756 bars): BlindVaultGuard flagged 16/20 Dev champions as OVERFIT_RISK on untouched 2026-04..10 bars.",
    },
    {
        "card_id": "trap_float64_blowup_illusion",
        "kind": "trap",
        "title": "Float64 rounding or partial non-finite rung creates phantom wins",
        "symptoms": ["numerical_instability"],
        "action": "Decouple fast float64 search from zero-float64-trust exact verification (Fraction/CRT/Lean 4) and reject candidates with any non-finite bucket atomically.",
        "guard_condition": "Inject a candidate returning [+100.0, NaN] and verify 0 buckets commit to trace.cached and exact_verify catches rounding drift.",
        "source_task": "heilbronn",
        "source_evidence": "Heilbronn n=13/16 exact 500-dps & Fraction certificates, C_89 multi-prime CRT (#460), and Suite 24g atomic rollback.",
    },
    {
        "card_id": "trap_noise_floor_overbranching",
        "kind": "trap",
        "title": "Single-stage screening or cached baseline probes mask noise floor",
        "symptoms": ["noise_floor_stall"],
        "action": "Run noise_probes >= 2 uncached before trusting small deltas, and gate noisy objectives with multi-rung paired-CRN FPC futility instead of 1-shot 5% cuts.",
        "guard_condition": "Run noise_probes=3 with cache_dir enabled on a stochastic evaluator and verify two_sigma_noise > 0 before tagging WINNER.",
        "source_task": "selftest_s24e_fivedom",
        "source_evidence": "Suite 24e uncached stochastic noise_probes + v9 5-domain benchmark Zero-Harm (0/30 losses across all 6 controls x 5 domains).",
    },
    {
        "card_id": "trap_corank1_equiareal_stall",
        "kind": "trap",
        "title": "Smooth local search stalls on corank-1 equiareal tie ridge",
        "symptoms": ["min_tie_plateau"],
        "action": "Inspect Jacobian rank on tied worst buckets instead of shrinking step size; smooth L-BFGS/local mutations cannot slide along rank-deficient active constraint manifolds.",
        "guard_condition": "Check top-5 worst buckets for tied values within 1e-4 relative gap and compute active Jacobian singular values before spending more local budget.",
        "source_task": "heilbronn",
        "source_evidence": "Heilbronn n=13 & n=16 (tejstead/heilbronn-site#148): escaped 1D equiareal tie traps by +3.73e-14 and +5.77e-14.",
    },
    # --- 4 Transferable Mechanisms ---
    {
        "card_id": "mech_regime_gated_hybrid",
        "kind": "mechanism",
        "title": "Zero-oracle regime routing over complementary parent caches",
        "symptoms": ["regime_split"],
        "action": "Fit a lightweight decision-stump or AST predicate strictly from observed bucket features X[S_common] and cached parent scores u.cached vs v.cached to combine specialists.",
        "guard_condition": "Fails on homogeneous single-regime tasks or non-stationary financial time series (BTCUSDT) where bucket regimes do not generalize out-of-sample.",
        "source_task": "modular_routing",
        "source_evidence": "ModularRouting N=500 untouched OOS: -3.420 vs FXO8 -6.364 (+2.944, 20W/0T/0L, p=2e-6) and Suites 18d/18e AstCodeSplicer routing.",
    },
    {
        "card_id": "mech_floater_active_frame_split",
        "kind": "mechanism",
        "title": "Decouple active constraint frame from unconstrained floaters",
        "symptoms": ["min_tie_plateau"],
        "action": "Separate variables participating in tied extremal constraints from unconstrained floaters; solve the active frame via KKT-Newton or forced orientation-flip SLP.",
        "guard_condition": "Fails on smooth additive mean/sharpe objectives that lack hard active-set tie constraints or signed geometric walls.",
        "source_task": "heilbronn",
        "source_evidence": "Heilbronn n=16 (15+1 floater split, rank(J)=23<24, #148) and Suite 21a OrientationFlipTransform (>2x over trapped SLP).",
    },
    {
        "card_id": "mech_backward_stepping_stone",
        "kind": "mechanism",
        "title": "Relax hardest dead buckets into stepping-stone subgoals",
        "symptoms": ["blind_spot_dead_buckets"],
        "action": "Target diagnostics.dead_buckets.hardest by authoring an orthogonal direction for a relaxed subset/threshold first, then tighten back to the full evaluator.",
        "guard_condition": "Fails when continuous bucket margins already expose a smooth gradient directly to the optimizer (stepping stones add overhead without escaping a barrier).",
        "source_task": "selftest_s19b_subgoal",
        "source_evidence": "Suite 19b BackwardSubGoalDecomposer: decomposes dead buckets into progressive 50%->25%->0% stepping-stone subgoals.",
    },
    {
        "card_id": "mech_rrsi_epistatic_pruning",
        "kind": "mechanism",
        "title": "Prune dead and coupled parameters via empirical Gram nullspace",
        "symptoms": ["overfit_regime_shift", "l1_plateau"],
        "action": "Compute empirical bucket sensitivity Gram matrix G = J^T J and freeze nullspace/dead knobs (prune_epistatic_gauss_newton) before opening the Blind Vault.",
        "guard_condition": "Fails on discrete non-differentiable code/graph candidates or when M < d without regularized rank guard.",
        "source_task": "pocket_otc",
        "source_evidence": "pocket-otc-crack held Blind Vault LCB95=54.80% after freezing overfitted slope60_min; verified in Suite 15b.",
    },
)


# ---------------------------------------------------------------------------
# Deterministic Symptom Detection from Arena `report`
# ---------------------------------------------------------------------------


def detect_symptoms(report: Mapping[str, Any]) -> List[str]:
    """Deterministically detect structural symptoms from an `Arena` report (priority order)."""
    if not isinstance(report, Mapping):
        return []
    found: List[str] = []
    raw_dirs = report.get("directions")
    directions = [d for d in raw_dirs if isinstance(d, Mapping)] if isinstance(raw_dirs, list) else []
    diagnostics = report.get("diagnostics") if isinstance(report.get("diagnostics"), Mapping) else {}
    l2_audit = report.get("l2_audit") if isinstance(report.get("l2_audit"), Mapping) else {}
    bandit = report.get("bandit") if isinstance(report.get("bandit"), Mapping) else {}
    cache_stats = report.get("cache_stats") if isinstance(report.get("cache_stats"), Mapping) else {}

    champ_id = str(report.get("champion_id", "") or "")
    champ_delta = _safe_float(report.get("champion_delta"), 0.0)
    champ_score_raw = report.get("champion_score")
    two_sigma = _safe_float(report.get("two_sigma_noise"), 0.0)
    agg = str(report.get("aggregation", "mean") or "mean")
    maximize = bool(report.get("maximize", True))
    is_extremal = (agg == "min" and maximize) or (agg == "max" and not maximize)

    champ_dir = None
    if champ_id and champ_id != "baseline":
        champ_dir = next((d for d in directions if d.get("direction_id") == champ_id), None)
        if champ_dir is None:
            champ_dir = next(
                (d for d in directions if d.get("tag") in ("WINNER", "OVERFIT_RISK")),
                None,
            )

    # 7. overfit_regime_shift
    vault_audit = l2_audit.get("vault_audit") if isinstance(l2_audit.get("vault_audit"), Mapping) else {}
    blind_vault = l2_audit.get("blind_vault") if isinstance(l2_audit.get("blind_vault"), Mapping) else {}
    bv_delta = blind_vault.get("delta_vs_baseline")
    has_overfit_tag = any(d.get("tag") == "OVERFIT_RISK" for d in directions)
    has_bv_collapse = _is_finite_num(bv_delta) and float(bv_delta) <= 0.0 < champ_delta
    if has_overfit_tag or bool(vault_audit.get("holdout_compromised")) or has_bv_collapse:
        found.append("overfit_regime_shift")

    # 6. numerical_instability
    exact_v = l2_audit.get("exact_verify") if isinstance(l2_audit.get("exact_verify"), Mapping) else {}
    has_blowup = any(d.get("pruned_reason") == "nonfinite_blowup" for d in directions)
    if has_blowup or (exact_v.get("ok") is False):
        found.append("numerical_instability")

    # 5. noise_floor_stall
    non_blowup = [d for d in directions if d.get("pruned_reason") != "nonfinite_blowup"]
    has_uncertain_gain = any(
        isinstance(d.get("proven_quality"), Mapping)
        and _is_finite_num(d["proven_quality"].get("delta_vs_baseline"))
        and float(d["proven_quality"]["delta_vs_baseline"]) > 0.0
        and _is_finite_num(d["proven_quality"].get("ci95_lo"))
        and float(d["proven_quality"]["ci95_lo"]) <= 0.0
        for d in non_blowup
    )
    if (
        (two_sigma > 0.0 and champ_delta <= two_sigma)
        or bool(cache_stats.get("stochastic_evaluator_warning"))
        or (champ_id == "baseline" and has_uncertain_gain)
    ):
        found.append("noise_floor_stall")

    # 4. min_tie_plateau
    champ_gv = champ_dir.get("growth_velocity") if (champ_dir and isinstance(champ_dir.get("growth_velocity"), Mapping)) else {}
    champ_plateau = champ_gv.get("status") == "PLATEAU" and _safe_int(champ_gv.get("l1_steps"), 0) >= 2
    raw_worst = diagnostics.get("champion_worst_buckets")
    worst = [w for w in raw_worst if isinstance(w, Mapping)] if isinstance(raw_worst, list) else []
    tied_worst = False
    if len(worst) >= 2 and _is_finite_num(worst[0].get("champion")) and _is_finite_num(worst[1].get("champion")):
        w0 = float(worst[0]["champion"])
        w1 = float(worst[1]["champion"])
        scale = max(abs(w0), abs(w1), 1e-12)
        tied_worst = abs(w1 - w0) <= 1e-4 * scale
    if is_extremal and (tied_worst or champ_plateau):
        found.append("min_tie_plateau")

    # 3. regime_split (suppressed on extremal min/max where per-bucket routing is invalid)
    raw_donors = diagnostics.get("top_donors")
    top_donors = raw_donors if isinstance(raw_donors, list) else []
    if (not is_extremal) and (len(top_donors) > 0 or any(d.get("tag") == "COMPLEMENTARY" for d in directions)):
        found.append("regime_split")

    # 2. l1_plateau (non-extremal)
    mut_st = bandit.get("mutate") if isinstance(bandit.get("mutate"), Mapping) else {}
    mut_stalled = _safe_int(mut_st.get("pulls"), 0) >= 3 and _safe_float(mut_st.get("post_hit_rate"), 1.0) < 0.25
    if (not is_extremal) and (champ_plateau or mut_stalled):
        found.append("l1_plateau")

    # 1. blind_spot_dead_buckets (prefer below_champion_count to exclude baseline ceiling ties)
    dead = diagnostics.get("dead_buckets") if isinstance(diagnostics.get("dead_buckets"), Mapping) else {}
    total_b = _safe_int(dead.get("total_buckets"), 0)
    dead_cnt = _safe_int(dead.get("count"), 0)
    has_below = "below_champion_count" in dead and dead.get("below_champion_count") is not None
    eff_dead = _safe_int(dead.get("below_champion_count"), dead_cnt) if has_below else dead_cnt
    if total_b >= 4 and (float(eff_dead) / float(total_b)) >= 0.20:
        ceiling_tie = False
        if not has_below:
            raw_hardest = dead.get("hardest")
            hardest = [h for h in raw_hardest if isinstance(h, Mapping)] if isinstance(raw_hardest, list) else []
            if agg == "mean" and hardest and _is_finite_num(champ_score_raw) and champ_delta > 1e-12:
                h0 = hardest[0].get("best_score")
                if _is_finite_num(h0):
                    h0_o = float(h0) if maximize else -float(h0)
                    cs_o = float(champ_score_raw) if maximize else -float(champ_score_raw)
                    if h0_o >= cs_o - 1e-9:
                        ceiling_tie = True
        if not ceiling_tie:
            found.append("blind_spot_dead_buckets")

    found.sort(key=lambda s: SYMPTOM_PRIORITY[s], reverse=True)
    return found


# ---------------------------------------------------------------------------
# MechanismBank: SQLite (journal_mode=DELETE) + Self-Cleaning Immune System
# ---------------------------------------------------------------------------


def _format_card_record(raw: Mapping[str, Any]) -> Dict[str, Any]:
    kind = str(raw["kind"])
    guard = str(raw["guard_condition"])
    out: Dict[str, Any] = {
        "card_id": str(raw["card_id"]),
        "kind": kind,
        "title": str(raw["title"]),
        "symptoms": list(raw["symptoms"]),
        "action": str(raw["action"]),
        "guard_condition": guard,
        "source_task": str(raw["source_task"]),
        "source_evidence": str(raw["source_evidence"]),
        "status": str(raw.get("status", "active")),
        "verified_domains": list(raw.get("verified_domains", [])),
        "failed_domains": list(raw.get("failed_domains", [])),
        "consecutive_failures": int(raw.get("consecutive_failures", 0)),
        "last_evidence": str(raw.get("last_evidence", "")),
        "updated_at": str(raw.get("updated_at", "")),
    }
    if kind == "trap":
        out["fast_falsifier"] = guard
    else:
        out["when_it_fails"] = guard
    return out


class MechanismBank:
    """
    Cross-domain structural memory bank (`mechanism_bank.sqlite3`).
    Uses short-lived connections (`journal_mode=DELETE`) with true `?mode=ro` URI
    reads and zero disk writes when `advise()`/`query()` run before seeding.
    """

    def __init__(self, memory_dir: Optional[str] = None) -> None:
        base_dir = memory_dir if memory_dir is not None else default_pool_dir()
        self.memory_dir = os.path.abspath(base_dir)
        self.db_path = os.path.join(self.memory_dir, "mechanism_bank.sqlite3")

    def _connect_ro(self) -> sqlite3.Connection:
        uri = pathlib.Path(self.db_path).resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        try:
            conn.execute("PRAGMA busy_timeout=5000;")
        except Exception:
            conn.close()
            raise
        return conn

    def _connect_rw(self) -> sqlite3.Connection:
        os.makedirs(self.memory_dir, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5.0, isolation_level=None)
        try:
            conn.execute("PRAGMA journal_mode=DELETE;")
            conn.execute("PRAGMA synchronous=FULL;")
            conn.execute("PRAGMA busy_timeout=5000;")
        except Exception:
            conn.close()
            raise
        return conn

    @staticmethod
    def _ensure_schema(conn: sqlite3.Connection, seed_if_new: bool = True) -> int:
        exists_row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='cards'"
        ).fetchone()
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cards (
                card_id TEXT PRIMARY KEY,
                kind TEXT NOT NULL CHECK (kind IN ('trap', 'mechanism')),
                title TEXT NOT NULL,
                symptoms_json TEXT NOT NULL,
                action TEXT NOT NULL,
                guard_condition TEXT NOT NULL CHECK (length(trim(guard_condition)) > 0),
                source_task TEXT NOT NULL,
                source_evidence TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'quarantined')),
                verified_domains_json TEXT NOT NULL DEFAULT '[]',
                failed_domains_json TEXT NOT NULL DEFAULT '[]',
                consecutive_failures INTEGER NOT NULL DEFAULT 0,
                last_evidence TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            );
            """
        )
        if exists_row is None and seed_if_new:
            return MechanismBank._insert_builtins(conn)
        return 0

    @staticmethod
    def _insert_builtins(conn: sqlite3.Connection) -> int:
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        inserted = 0
        for c in BUILTIN_CARDS:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO cards (
                    card_id, kind, title, symptoms_json, action, guard_condition,
                    source_task, source_evidence, status, verified_domains_json,
                    failed_domains_json, consecutive_failures, last_evidence, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', '[]', '[]', 0, '', ?)
                """,
                (
                    c["card_id"],
                    c["kind"],
                    c["title"],
                    json.dumps(list(c["symptoms"]), ensure_ascii=True),
                    c["action"],
                    c["guard_condition"],
                    _norm_domain(c["source_task"]),
                    c["source_evidence"],
                    stamp,
                ),
            )
            inserted += int(cur.rowcount or 0)
        return inserted

    def _load_cards_ro(self) -> List[Dict[str, Any]]:
        if not os.path.isfile(self.db_path):
            return [_format_card_record(c) for c in BUILTIN_CARDS]
        conn = self._connect_ro()
        try:
            rows = conn.execute(
                """
                SELECT card_id, kind, title, symptoms_json, action, guard_condition,
                       source_task, source_evidence, status, verified_domains_json,
                       failed_domains_json, consecutive_failures, last_evidence, updated_at
                FROM cards
                ORDER BY card_id ASC
                """
            ).fetchall()
        finally:
            conn.close()
        out: List[Dict[str, Any]] = []
        for r in rows:
            syms_raw = json.loads(r[3])
            ver_raw = json.loads(r[9])
            fail_raw = json.loads(r[10])
            if not (isinstance(syms_raw, list) and isinstance(ver_raw, list) and isinstance(fail_raw, list)):
                raise ValueError(f"corrupt JSON list column in card {r[0]!r}")
            out.append(
                _format_card_record(
                    {
                        "card_id": r[0],
                        "kind": r[1],
                        "title": r[2],
                        "symptoms": [str(s) for s in syms_raw],
                        "action": r[4],
                        "guard_condition": r[5],
                        "source_task": r[6],
                        "source_evidence": r[7],
                        "status": r[8],
                        "verified_domains": [str(d) for d in ver_raw],
                        "failed_domains": [str(d) for d in fail_raw],
                        "consecutive_failures": int(r[11]),
                        "last_evidence": r[12],
                        "updated_at": r[13],
                    }
                )
            )
        return out

    def seed(self) -> int:
        """Create DB schema (if absent) and idempotently insert verified builtin cards."""
        existed = os.path.isfile(self.db_path)
        conn = self._connect_rw()
        committed = False
        try:
            conn.execute("BEGIN IMMEDIATE;")
            n_init = self._ensure_schema(conn, seed_if_new=True)
            n_extra = self._insert_builtins(conn)
            conn.execute("COMMIT;")
            committed = True
            return n_init + n_extra
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()
            if (not existed) and (not committed) and os.path.isfile(self.db_path):
                try:
                    os.remove(self.db_path)
                except OSError:
                    pass

    def list_cards(self, include_quarantined: bool = False) -> List[Dict[str, Any]]:
        """Read-only list of cards (never writes to disk when DB is absent)."""
        cards = self._load_cards_ro()
        if include_quarantined:
            return cards
        return [c for c in cards if c["status"] == "active"]

    def query(
        self,
        symptoms: Sequence[str],
        current_task: str = "",
        limit: int = 2,
    ) -> List[Dict[str, Any]]:
        """
        Return at most `min(2, limit)` cross-domain hints (`<=1` trap + `<=1` mechanism)
        matching `symptoms`, excluding quarantined, self-domain, and task-failed cards.
        """
        sym_set = {str(s) for s in symptoms if str(s) in SYMPTOM_PRIORITY}
        cap = min(2, max(0, int(limit)))
        if not sym_set or cap == 0:
            return []

        cards = self._load_cards_ro()
        scored_by_kind: Dict[str, List[Tuple[Tuple[int, float, int, str], Dict[str, Any]]]] = {
            "trap": [],
            "mechanism": [],
        }

        for card in cards:
            if card["status"] != "active":
                continue
            if _same_domain(current_task, card["source_task"]):
                continue
            if any(_same_domain(current_task, fd) for fd in card["failed_domains"]):
                continue
            matched = [s for s in card["symptoms"] if s in sym_set]
            if not matched:
                continue
            matched.sort(key=lambda s: SYMPTOM_PRIORITY[s], reverse=True)
            p_max = SYMPTOM_PRIORITY[matched[0]]
            w = len(card["verified_domains"])
            f = len(card["failed_domains"])
            cf = int(card["consecutive_failures"])
            m = len(matched)
            base_trust = (w + 1.0) / (w + f + 2.0)
            exp_bonus = 0.03 * (1.0 - 1.0 / (1.0 + w))
            multi_bonus = 0.05 * min(1, m - 1)
            trust = (base_trust + exp_bonus + multi_bonus) * max(0.0, 1.0 - 0.25 * cf)
            hint: Dict[str, Any] = {
                "card_id": card["card_id"],
                "kind": card["kind"],
                "title": card["title"],
                "matched_symptoms": matched,
                "action": card["action"],
                "guard_condition": card["guard_condition"],
                "source_task": card["source_task"],
                "source_evidence": card["source_evidence"],
                "verified_domains": list(card["verified_domains"]),
                "trust_score": round(trust, 6),
            }
            if card["kind"] == "trap":
                hint["fast_falsifier"] = card["guard_condition"]
            else:
                hint["when_it_fails"] = card["guard_condition"]
            key = (p_max, round(trust, 6), m, card["card_id"])
            scored_by_kind[card["kind"]].append((key, hint))

        picked: List[Tuple[Tuple[int, float, int, str], Dict[str, Any]]] = []
        for kind in ("trap", "mechanism"):
            bucket = scored_by_kind[kind]
            if bucket:
                bucket.sort(key=lambda pair: pair[0], reverse=True)
                picked.append(bucket[0])

        picked.sort(key=lambda pair: (pair[0][0], pair[0][1], 1 if pair[1]["kind"] == "trap" else 0), reverse=True)
        return [h for _, h in picked[:cap]]

    def advise(self, report: Mapping[str, Any], limit: int = 2) -> Dict[str, Any]:
        """Fail-safe read-only post-run diagnostic lookup for `Arena` reports."""
        symptoms = detect_symptoms(report)
        if not symptoms:
            return {"symptoms": [], "hints": []}
        try:
            task_name = str(report.get("task_name", "") or "") if isinstance(report, Mapping) else ""
            hints = self.query(
                symptoms=symptoms,
                current_task=task_name,
                limit=limit,
            )
            return {"symptoms": symptoms, "hints": hints}
        except (sqlite3.Error, ValueError, KeyError, TypeError, OSError, json.JSONDecodeError):
            return {"symptoms": symptoms, "hints": [], "warning": "memory_bank_unavailable"}

    def add_card(self, card: Mapping[str, Any]) -> str:
        """Validate and persist a new verified trap or mechanism card."""
        card_id = str(card.get("card_id", "")).strip()
        if not _CARD_ID_RE.match(card_id):
            raise ValueError(f"invalid card_id {card_id!r}; expected ^[a-z0-9_]{{3,64}}$")
        kind = str(card.get("kind", "")).strip()
        if kind not in ("trap", "mechanism"):
            raise ValueError(f"kind must be 'trap' or 'mechanism', got {kind!r}")
        raw_syms = card.get("symptoms") or []
        if isinstance(raw_syms, str):
            raw_syms = [s.strip() for s in raw_syms.split(",") if s.strip()]
        symptoms = list(dict.fromkeys(str(s).strip() for s in raw_syms if str(s).strip()))
        invalid_syms = [s for s in symptoms if s not in SYMPTOM_PRIORITY]
        if not symptoms or invalid_syms:
            raise ValueError(f"invalid symptoms {invalid_syms or symptoms!r}; allowed: {SYMPTOMS}")
        if len(symptoms) > 2:
            raise ValueError(f"a card may bind at most 2 symptoms (got {len(symptoms)})")

        title = str(card.get("title", "")).strip()
        action = str(card.get("action", "")).strip()
        guard = str(
            card.get("guard_condition")
            or (card.get("fast_falsifier") if kind == "trap" else card.get("when_it_fails"))
            or ""
        ).strip()
        source_task = _norm_domain(str(card.get("source_task", "")))
        source_evidence = str(card.get("source_evidence", "")).strip()

        if not title or len(title) > 96:
            raise ValueError("title must be 1..96 characters")
        if not action or len(action) > 240:
            raise ValueError("action must be 1..240 characters")
        if not guard or len(guard) > 240:
            raise ValueError("guard_condition (fast_falsifier / when_it_fails) must be 1..240 characters")
        if not source_task:
            raise ValueError("source_task must be non-empty")
        if not source_evidence or len(source_evidence) > 240:
            raise ValueError("source_evidence must be 1..240 characters")

        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        existed = os.path.isfile(self.db_path)
        conn = self._connect_rw()
        committed = False
        try:
            conn.execute("BEGIN IMMEDIATE;")
            self._ensure_schema(conn, seed_if_new=True)
            try:
                conn.execute(
                    """
                    INSERT INTO cards (
                        card_id, kind, title, symptoms_json, action, guard_condition,
                        source_task, source_evidence, status, verified_domains_json,
                        failed_domains_json, consecutive_failures, last_evidence, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', '[]', '[]', 0, '', ?)
                    """,
                    (
                        card_id,
                        kind,
                        title,
                        json.dumps(symptoms, ensure_ascii=True),
                        action,
                        guard,
                        source_task,
                        source_evidence,
                        stamp,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"card_id {card_id!r} already exists") from exc
            conn.execute("COMMIT;")
            committed = True
            return card_id
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()
            if (not existed) and (not committed) and os.path.isfile(self.db_path):
                try:
                    os.remove(self.db_path)
                except OSError:
                    pass

    def record_transfer_outcome(
        self,
        card_id: str,
        target_domain: str,
        worked: bool,
        evidence: str,
    ) -> Dict[str, Any]:
        """
        Record a verified cross-domain transfer outcome.
        Deduplicates `verified_domains` and `failed_domains` by `_same_domain()`
        so repeated outcomes on one domain family cannot farm trust, sabotage a
        healthy card, or reset failure streaks via stale wins; global quarantine
        triggers at 3 consecutive transfer failures across distinct domain families.
        """
        ev = str(evidence).strip()
        if not ev or len(ev) > 240:
            raise ValueError("evidence must be 1..240 characters")
        t_norm = _norm_domain(target_domain)
        if not t_norm:
            raise ValueError("target_domain must be non-empty")

        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        existed = os.path.isfile(self.db_path)
        conn = self._connect_rw()
        committed = False
        try:
            conn.execute("BEGIN IMMEDIATE;")
            self._ensure_schema(conn, seed_if_new=True)
            row = conn.execute(
                """
                SELECT card_id, kind, title, symptoms_json, action, guard_condition,
                       source_task, source_evidence, status, verified_domains_json,
                       failed_domains_json, consecutive_failures, last_evidence, updated_at
                FROM cards WHERE card_id=?
                """,
                (card_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"unknown card_id {card_id!r}")

            source_task = str(row[6])
            if _same_domain(t_norm, source_task):
                raise ValueError(
                    f"target_domain {target_domain!r} matches source_task {source_task!r}; "
                    "transfer outcomes must come from a distinct domain"
                )

            status = str(row[8])
            verified = [str(d) for d in json.loads(row[9])]
            failed = [str(d) for d in json.loads(row[10])]
            consec = int(row[11])
            last_ev = str(row[12])
            upd_at = str(row[13])

            already_verified = any(_same_domain(t_norm, d) for d in verified)
            already_failed = any(_same_domain(t_norm, d) for d in failed)
            should_update = True

            if worked:
                if status == "quarantined":
                    raise ValueError(
                        f"card {card_id!r} is quarantined; author a revised card instead of silent resurrection"
                    )
                if not already_verified:
                    verified.append(t_norm)
                    failed = [d for d in failed if not _same_domain(t_norm, d)]
                    consec = 0
                    last_ev = ev
                    upd_at = stamp
                else:
                    # Replay of an already-verified domain family must NOT reset failure streak or inflate w
                    should_update = False
            else:
                if status == "quarantined":
                    # Do not mutate an already-quarantined card
                    should_update = False
                elif not already_failed:
                    failed.append(t_norm)
                    verified = [d for d in verified if not _same_domain(t_norm, d)]
                    consec += 1
                    if consec >= 3:
                        status = "quarantined"
                    last_ev = ev
                    upd_at = stamp
                else:
                    # Same-domain-family failure deduplicated; keep state immutable
                    should_update = False

            if should_update:
                conn.execute(
                    """
                    UPDATE cards
                    SET status=?, verified_domains_json=?, failed_domains_json=?,
                        consecutive_failures=?, last_evidence=?, updated_at=?
                    WHERE card_id=?
                    """,
                    (
                        status,
                        json.dumps(verified, ensure_ascii=True),
                        json.dumps(failed, ensure_ascii=True),
                        consec,
                        last_ev,
                        upd_at,
                        card_id,
                    ),
                )
            conn.execute("COMMIT;")
            committed = True
            return _format_card_record(
                {
                    "card_id": row[0],
                    "kind": row[1],
                    "title": row[2],
                    "symptoms": json.loads(row[3]),
                    "action": row[4],
                    "guard_condition": row[5],
                    "source_task": source_task,
                    "source_evidence": row[7],
                    "status": status,
                    "verified_domains": verified,
                    "failed_domains": failed,
                    "consecutive_failures": consec,
                    "last_evidence": last_ev,
                    "updated_at": upd_at,
                }
            )
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()
            if (not existed) and (not committed) and os.path.isfile(self.db_path):
                try:
                    os.remove(self.db_path)
                except OSError:
                    pass
