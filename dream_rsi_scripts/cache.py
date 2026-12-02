"""
Lean-DAG-RSI v9.1 Disk Cache, Canonical Hashing & Parallel Eval Runtime (`cache.py`).

Deep I/O & execution wrapper around `Racer`'s pure `eval_slice(cand, idxs)` seam
(stdlib + numpy only, zero SQLite/pool leakage into `racing.py`):
  - `canonical_candidate_hash`: deterministic SHA-256 for value-like candidates
    with cycle guard and safe `None` bypass for callables/arbitrary objects.
  - `BucketCache`: single-writer SQLite WAL store for finite bucket evaluations
    and persistent L2 Blind Vault open audit trail (`vault_audit`).
  - `EvalRuntime`: context-managed thread/process pool (`spawn`-safe on Windows
    via top-level `initializer`) with adaptive candidate/bucket sharding and
    crash-safe Replay-via-Cache resume.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import dataclasses
import hashlib
import json
import math
import os
import pickle
import sqlite3
import struct
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


class ExecutorSerializationError(TypeError):
    """Raised when `executor='process'` receives an unpicklable evaluator or candidate."""

    _arena_fatal_config_error = True


# ---------------------------------------------------------------------------
# Deterministic Canonical Candidate Hashing (zero memory-address poisoning)
# ---------------------------------------------------------------------------


def _canonical_digest(obj: Any, seen: set) -> Optional[bytes]:
    if obj is None:
        return b"N"
    if isinstance(obj, bool):
        return b"B1" if obj else b"B0"
    if isinstance(obj, int):
        h = hashlib.sha256()
        h.update(b"I:")
        h.update(str(obj).encode("ascii"))
        return h.digest()
    if isinstance(obj, float):
        h = hashlib.sha256()
        if math.isnan(obj):
            h.update(b"F:nan")
        elif math.isinf(obj):
            h.update(b"F:+inf" if obj > 0 else b"F:-inf")
        else:
            v = 0.0 if obj == 0.0 else obj
            h.update(b"F:")
            h.update(struct.pack("<d", v))
        return h.digest()
    if isinstance(obj, str):
        h = hashlib.sha256()
        h.update(b"S:")
        h.update(obj.encode("utf-8"))
        return h.digest()
    if isinstance(obj, (bytes, bytearray)):
        h = hashlib.sha256()
        h.update(b"Y:")
        h.update(bytes(obj))
        return h.digest()
    if isinstance(obj, np.generic):
        inner = _canonical_digest(obj.item(), seen)
        if inner is None:
            return None
        h = hashlib.sha256()
        h.update(b"NG:")
        h.update(type(obj).__name__.encode("ascii"))
        h.update(b":")
        h.update(inner)
        return h.digest()
    if isinstance(obj, np.ndarray):
        oid = id(obj)
        if oid in seen:
            return None
        seen.add(oid)
        try:
            h = hashlib.sha256()
            h.update(b"NA:")
            h.update(obj.dtype.str.encode("ascii"))
            h.update(b":")
            h.update(str(obj.shape).encode("ascii"))
            h.update(b":")
            if obj.dtype.hasobject:
                if obj.dtype != object:
                    # Structured array with Python object fields -> never hash raw PyObject* bytes
                    return None
                for elem in obj.flat:
                    ed = _canonical_digest(elem, seen)
                    if ed is None:
                        return None
                    h.update(ed)
            else:
                h.update(np.ascontiguousarray(obj).tobytes())
            return h.digest()
        finally:
            seen.discard(oid)

    # Reject callables / types / functions / lambdas explicitly
    if callable(obj) or isinstance(obj, type):
        return None

    # Exact container types only (prevents NamedTuple / custom subclass collisions)
    obj_type = type(obj)
    if obj_type is list or obj_type is tuple:
        oid = id(obj)
        if oid in seen:
            return None
        seen.add(oid)
        try:
            h = hashlib.sha256()
            h.update(b"L:" if obj_type is list else b"T:")
            h.update(str(len(obj)).encode("ascii"))
            h.update(b":")
            for item in obj:
                d = _canonical_digest(item, seen)
                if d is None:
                    return None
                h.update(d)
            return h.digest()
        finally:
            seen.discard(oid)

    if obj_type is dict:
        oid = id(obj)
        if oid in seen:
            return None
        seen.add(oid)
        try:
            pairs: List[Tuple[bytes, bytes]] = []
            for k, v in obj.items():
                kd = _canonical_digest(k, seen)
                vd = _canonical_digest(v, seen)
                if kd is None or vd is None:
                    return None
                pairs.append((kd, vd))
            pairs.sort(key=lambda kv: kv[0])
            h = hashlib.sha256()
            h.update(b"D:")
            h.update(str(len(pairs)).encode("ascii"))
            h.update(b":")
            for kd, vd in pairs:
                h.update(kd)
                h.update(vd)
            return h.digest()
        finally:
            seen.discard(oid)

    if obj_type is set or obj_type is frozenset:
        oid = id(obj)
        if oid in seen:
            return None
        seen.add(oid)
        try:
            digests: List[bytes] = []
            for item in obj:
                d = _canonical_digest(item, seen)
                if d is None:
                    return None
                digests.append(d)
            digests.sort()
            h = hashlib.sha256()
            h.update(b"E:" if obj_type is set else b"FE:")
            h.update(str(len(digests)).encode("ascii"))
            h.update(b":")
            for d in digests:
                h.update(d)
            return h.digest()
        finally:
            seen.discard(oid)

    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        oid = id(obj)
        if oid in seen:
            return None
        seen.add(oid)
        try:
            h = hashlib.sha256()
            cls_tag = f"{type(obj).__module__}.{type(obj).__qualname__}"
            h.update(b"DC:")
            h.update(cls_tag.encode("utf-8"))
            h.update(b":")
            for fld in dataclasses.fields(obj):
                h.update(fld.name.encode("utf-8"))
                h.update(b"=")
                fd = _canonical_digest(getattr(obj, fld.name), seen)
                if fd is None:
                    return None
                h.update(fd)
            return h.digest()
        finally:
            seen.discard(oid)

    return None


def canonical_candidate_hash(candidate: Any) -> Optional[str]:
    """Return hex SHA-256 for canonicalizable candidates, or `None` to bypass cache safely."""
    digest = _canonical_digest(candidate, set())
    return digest.hex() if digest is not None else None


# ---------------------------------------------------------------------------
# Single-Writer SQLite WAL Bucket Cache + Blind Vault Audit Log
# ---------------------------------------------------------------------------


class BucketCache:
    """Single-writer SQLite WAL disk cache for bucket scores and Blind Vault opens."""

    def __init__(self, cache_dir: str) -> None:
        os.makedirs(cache_dir, exist_ok=True)
        self.cache_dir = os.path.abspath(cache_dir)
        self.db_path = os.path.join(self.cache_dir, "arena_cache.sqlite3")
        self._conn: Optional[sqlite3.Connection] = sqlite3.connect(self.db_path, timeout=30.0)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=30000;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS bucket_cache (
                task_key TEXT NOT NULL,
                n_buckets INTEGER NOT NULL,
                cand_hash TEXT NOT NULL,
                bucket_idx INTEGER NOT NULL,
                score REAL NOT NULL,
                PRIMARY KEY (task_key, n_buckets, cand_hash, bucket_idx)
            );
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vault_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_name TEXT NOT NULL,
                cand_hash TEXT NOT NULL,
                run_seed INTEGER NOT NULL,
                opened_at TEXT NOT NULL,
                report_json TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def __enter__(self) -> "BucketCache":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def get_buckets(
        self,
        task_key: str,
        n_buckets: int,
        cand_hash: str,
        indices: Sequence[int],
    ) -> Dict[int, float]:
        if self._conn is None or not indices:
            return {}
        out: Dict[int, float] = {}
        uniq = list(dict.fromkeys(int(i) for i in indices))
        chunk_sz = 500
        for start in range(0, len(uniq), chunk_sz):
            sub = uniq[start : start + chunk_sz]
            placeholders = ",".join("?" for _ in sub)
            sql = (
                "SELECT bucket_idx, score FROM bucket_cache "
                f"WHERE task_key=? AND n_buckets=? AND cand_hash=? AND bucket_idx IN ({placeholders})"
            )
            params: List[Any] = [task_key, int(n_buckets), cand_hash] + sub
            for b_idx, sc in self._conn.execute(sql, params):
                out[int(b_idx)] = float(sc)
        return out

    def put_buckets(
        self,
        task_key: str,
        n_buckets: int,
        cand_hash: str,
        pairs: Sequence[Tuple[int, float]],
    ) -> None:
        if self._conn is None or not pairs:
            return
        rows = [
            (task_key, int(n_buckets), cand_hash, int(idx), float(val))
            for idx, val in pairs
            if math.isfinite(float(val))
        ]
        if not rows:
            return
        with self._conn:
            self._conn.executemany(
                "INSERT OR REPLACE INTO bucket_cache (task_key, n_buckets, cand_hash, bucket_idx, score) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )

    def get_vault_opens(self, task_name: str) -> List[Dict[str, Any]]:
        if self._conn is None:
            return []
        cur = self._conn.execute(
            "SELECT id, cand_hash, run_seed, opened_at, report_json "
            "FROM vault_audit WHERE task_name=? ORDER BY id ASC",
            (task_name,),
        )
        rows: List[Dict[str, Any]] = []
        for row_id, c_hash, r_seed, opened_at, rep_json in cur.fetchall():
            rows.append(
                {
                    "id": int(row_id),
                    "cand_hash": str(c_hash),
                    "run_seed": int(r_seed),
                    "opened_at": str(opened_at),
                    "report": json.loads(rep_json),
                }
            )
        return rows

    def record_vault_open(
        self,
        task_name: str,
        cand_hash: str,
        run_seed: int,
        report: Dict[str, Any],
    ) -> None:
        if self._conn is None:
            return
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._conn:
            self._conn.execute(
                "INSERT INTO vault_audit (task_name, cand_hash, run_seed, opened_at, report_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (task_name, cand_hash, int(run_seed), stamp, json.dumps(report, ensure_ascii=True)),
            )

    def close(self) -> None:
        if self._conn is None:
            return
        conn = self._conn
        self._conn = None
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        except sqlite3.Error:
            pass
        try:
            conn.close()
        except sqlite3.Error:
            pass


# ---------------------------------------------------------------------------
# Windows-spawn-safe top-level worker hooks
# ---------------------------------------------------------------------------

_WORKER_EVAL_SLICE: Optional[Callable[[Any, Sequence[int]], Sequence[float]]] = None


def _worker_init(eval_slice: Callable[[Any, Sequence[int]], Sequence[float]]) -> None:
    global _WORKER_EVAL_SLICE
    _WORKER_EVAL_SLICE = eval_slice


def _worker_exec_chunk(cand: Any, idxs: List[int]) -> List[float]:
    if _WORKER_EVAL_SLICE is None:
        raise RuntimeError("EvalRuntime worker was not initialized")
    return [float(v) for v in _WORKER_EVAL_SLICE(cand, idxs)]


def _split_contiguous(idxs: List[int], n_shards: int) -> List[List[int]]:
    n = len(idxs)
    k = max(1, min(int(n_shards), n))
    base, rem = divmod(n, k)
    chunks: List[List[int]] = []
    pos = 0
    for s in range(k):
        sz = base + (1 if s < rem else 0)
        chunks.append(idxs[pos : pos + sz])
        pos += sz
    return chunks


# ---------------------------------------------------------------------------
# EvalRuntime: Unified Cache + Thread/Process Pool Wrapper around eval_slice
# ---------------------------------------------------------------------------


class EvalRuntime:
    """
    Wraps `eval_slice(cand, idxs)` with optional SQLite WAL disk cache and
    parallel execution (`thread` or `process`) while keeping `Racer` pure.
    """

    def __init__(
        self,
        eval_slice: Callable[[Any, Sequence[int]], Sequence[float]],
        task_name: str,
        n_buckets: int,
        cache_dir: Optional[str] = None,
        cache_version: str = "v1",
        max_workers: int = 1,
        executor: str = "thread",
    ) -> None:
        if executor not in ("thread", "process"):
            raise ValueError(f"executor must be 'thread' or 'process', got {executor!r}")
        if int(max_workers) < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers!r}")
        self._eval_slice = eval_slice
        self.task_name = str(task_name)
        self.cache_version = str(cache_version)
        self.task_key = f"{self.task_name}::{self.cache_version}"
        self.n_buckets = max(1, int(n_buckets))
        self.cache_dir = cache_dir
        self.max_workers = int(max_workers)
        self.executor = str(executor)

        self.cache: Optional[BucketCache] = None
        self._pool: Optional[Any] = None

        self.cache_hits = 0
        self.cache_misses = 0
        self.uncacheable_calls = 0
        self.compute_buckets_executed = 0

    def __enter__(self) -> "EvalRuntime":
        if self.cache_dir is not None:
            self.cache = BucketCache(self.cache_dir)
        try:
            if self.max_workers > 1:
                if self.executor == "process":
                    try:
                        pickle.dumps(self._eval_slice)
                    except (pickle.PicklingError, TypeError, AttributeError) as exc:
                        raise ExecutorSerializationError(
                            "executor='process' requires a top-level picklable evaluate_slice "
                            "(use executor='thread' for closures/lambdas)"
                        ) from exc
                    self._pool = ProcessPoolExecutor(
                        max_workers=self.max_workers,
                        initializer=_worker_init,
                        initargs=(self._eval_slice,),
                    )
                else:
                    self._pool = ThreadPoolExecutor(max_workers=self.max_workers)
        except Exception:
            if self._pool is not None:
                self._pool.shutdown(wait=True, cancel_futures=True)
                self._pool = None
            if self.cache is not None:
                self.cache.close()
                self.cache = None
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._pool is not None:
                self._pool.shutdown(wait=True, cancel_futures=True)
                self._pool = None
        finally:
            if self.cache is not None:
                self.cache.close()
                self.cache = None

    def _run_uncached_chunks(
        self,
        work: Sequence[Tuple[Any, List[int]]],
    ) -> List[Tuple[Optional[List[float]], Optional[Exception]]]:
        if not work:
            return []

        if self._pool is None:
            results: List[Tuple[Optional[List[float]], Optional[Exception]]] = []
            for cand, idxs in work:
                try:
                    out = [float(v) for v in self._eval_slice(cand, idxs)]
                    results.append((out, None))
                except Exception as exc:
                    results.append((None, exc))
            return results

        if self.executor == "process":
            for cand, _ in work:
                try:
                    pickle.dumps(cand)
                except (pickle.PicklingError, TypeError, AttributeError) as exc:
                    raise ExecutorSerializationError(
                        "executor='process' requires picklable candidates "
                        "(use executor='thread' for closures/non-picklable objects)"
                    ) from exc

        n_items = len(work)
        shards_per_item = 1 if n_items >= self.max_workers else max(1, self.max_workers // max(1, n_items))

        future_groups: List[List[Any]] = []
        for cand, idxs in work:
            chunks = _split_contiguous(idxs, min(shards_per_item, len(idxs)))
            group: List[Any] = []
            for ch in chunks:
                if self.executor == "process":
                    group.append(self._pool.submit(_worker_exec_chunk, cand, ch))
                else:
                    group.append(self._pool.submit(self._eval_slice, cand, ch))
            future_groups.append(group)

        results = []
        for group in future_groups:
            merged: List[float] = []
            err: Optional[Exception] = None
            for fut in group:
                try:
                    part = [float(v) for v in fut.result()]
                    if err is None:
                        merged.extend(part)
                except Exception as exc:
                    if err is None:
                        err = exc
            if err is not None:
                results.append((None, err))
            else:
                results.append((merged, None))
        return results

    def eval_many(
        self,
        items: Sequence[Tuple[Any, Sequence[int]]],
    ) -> List[Tuple[Optional[List[float]], Optional[Exception]]]:
        if not items:
            return []

        # Step 1 (main thread): lookup cached buckets
        meta: List[Tuple[List[int], Optional[str], Dict[int, float], List[int]]] = []
        work_indices: List[int] = []
        work_payload: List[Tuple[Any, List[int]]] = []

        for item_idx, (cand, raw_idxs) in enumerate(items):
            idxs = [int(i) for i in raw_idxs]
            cand_hash: Optional[str] = None
            hits: Dict[int, float] = {}
            if self.cache is not None:
                cand_hash = canonical_candidate_hash(cand)
                if cand_hash is None:
                    self.uncacheable_calls += 1
                else:
                    hits = self.cache.get_buckets(self.task_key, self.n_buckets, cand_hash, idxs)
            misses = [i for i in idxs if i not in hits]
            self.cache_hits += len(idxs) - len(misses)
            self.cache_misses += len(misses)
            meta.append((idxs, cand_hash, hits, misses))
            if misses:
                work_indices.append(item_idx)
                work_payload.append((cand, misses))
                self.compute_buckets_executed += len(misses)

        # Step 2: compute uncached buckets (sequential or parallel pool)
        computed = self._run_uncached_chunks(work_payload)

        # Step 3 (main thread): validate finite values and persist to SQLite WAL
        computed_map: Dict[int, Tuple[Optional[List[float]], Optional[Exception]]] = {
            w_idx: res for w_idx, res in zip(work_indices, computed)
        }
        to_persist: Dict[str, List[Tuple[int, float]]] = {}
        final_out: List[Tuple[Optional[List[float]], Optional[Exception]]] = []

        for item_idx, (idxs, cand_hash, hits, misses) in enumerate(meta):
            if not misses:
                final_out.append(([hits[i] for i in idxs], None))
                continue
            vals, exc = computed_map[item_idx]
            if exc is not None or vals is None:
                final_out.append((None, exc or RuntimeError("eval_slice failed")))
                continue
            if len(vals) != len(misses):
                final_out.append(
                    (
                        None,
                        ValueError(f"eval_slice returned {len(vals)} values for {len(misses)} indices"),
                    )
                )
                continue
            all_finite = all(math.isfinite(float(v)) for v in vals)
            merged_map = dict(hits)
            for b_i, fv in zip(misses, vals):
                merged_map[b_i] = float(fv)
            if all_finite and self.cache is not None and cand_hash is not None:
                to_persist.setdefault(cand_hash, []).extend(
                    (b_i, float(fv)) for b_i, fv in zip(misses, vals)
                )
            final_out.append(([merged_map[i] for i in idxs], None))

        if self.cache is not None and to_persist:
            for c_hash, pairs in to_persist.items():
                self.cache.put_buckets(self.task_key, self.n_buckets, c_hash, pairs)

        return final_out

    def __call__(self, candidate: Any, indices: Sequence[int]) -> List[float]:
        vals, exc = self.eval_many([(candidate, indices)])[0]
        if exc is not None or vals is None:
            raise exc if exc is not None else RuntimeError("eval_slice failed")
        return vals

    def call_uncached(self, candidate: Any, indices: Sequence[int]) -> List[float]:
        """Bypass disk cache (used for stochastic noise_probes >= 2)."""
        idxs = [int(i) for i in indices]
        self.compute_buckets_executed += len(idxs)
        vals, exc = self._run_uncached_chunks([(candidate, idxs)])[0]
        if exc is not None or vals is None:
            raise exc if exc is not None else RuntimeError("eval_slice failed")
        return vals

    def stats(self) -> Dict[str, Any]:
        n = float(self.n_buckets)
        return {
            "enabled": self.cache_dir is not None,
            "cache_path": os.path.join(os.path.abspath(self.cache_dir), "arena_cache.sqlite3")
            if self.cache_dir is not None
            else None,
            "cache_version": self.cache_version,
            "hits": int(self.cache_hits),
            "misses": int(self.cache_misses),
            "uncacheable_calls": int(self.uncacheable_calls),
            "compute_evals_executed": round(self.compute_buckets_executed / n, 6),
            "compute_evals_saved": round(self.cache_hits / n, 6),
        }
