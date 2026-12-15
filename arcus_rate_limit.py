"""Cross-process Arcus REST rate-limit state (public books + 429 backoff).

Altare runs two spread bots plus the basis sampler from one egress IP.
Before 2026-12-15 each process polled Arcus books independently
(~1.52 + ~1.53 + ~2.77 = ~5.82 book req/s, plus one immediate retry on
every failure), and the shared IP bucket started answering 429s:
maker orders were priced off stale books and rejected
POST_ONLY_WOULD_CROSS.

This module is the single coordination point for all three processes:

* a shared on-disk book cache -- whichever process fetched a symbol
  most recently serves the others inside their TTL;
* a global minimum interval between Arcus book request starts;
* a shared 429 backoff (2s -> 5s -> 15s, honouring a longer
  server-provided Retry-After / retryAfterMs) that book reads AND
  account reads consult, so no process hammers through another
  process's rate limit.

State lives in a small JSON file guarded by flock.  It contains only
public order-book payloads and timestamps -- never keys or account
data.  If the state directory is unavailable the caller falls back to
uncoordinated behaviour rather than crashing a trading loop.
"""
from __future__ import annotations

import fcntl
import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

BACKOFF_STEPS_SEC = (2.0, 5.0, 15.0)


def default_state_dir() -> Path:
    env = os.environ.get("ARCUS_RATE_LIMIT_DIR")
    if env:
        return Path(env).expanduser()
    return Path(tempfile.gettempdir()) / "arcus-rate-limit"


class SharedArcusState:
    """Flock-guarded shared cache / limiter / backoff state."""

    def __init__(self, state_dir: Path | str | None = None,
                 clock=time.time, sleep=time.sleep) -> None:
        self.dir = Path(state_dir).expanduser() if state_dir else default_state_dir()
        self.clock = clock
        self.sleep = sleep

    # -- low-level state IO -------------------------------------------------
    @contextmanager
    def _locked(self):
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_path = self.dir / "state.lock"
        with open(lock_path, "a+") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield self._load()
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _load(self) -> dict:
        try:
            state = json.loads((self.dir / "state.json").read_text())
            if isinstance(state, dict):
                state.setdefault("books", {})
                state.setdefault("markets", {})
                return state
        except Exception:  # noqa: BLE001 -- corrupt state resets cleanly
            pass
        return {"books": {}, "markets": {},
                "last_book_request_ts": 0.0,
                "backoff_until": 0.0, "backoff_level": 0}

    def _save(self, state: dict) -> None:
        tmp = self.dir / f"state.json.tmp-{os.getpid()}"
        tmp.write_text(json.dumps(state, separators=(",", ":")))
        os.replace(tmp, self.dir / "state.json")

    # -- book cache + limiter ----------------------------------------------
    def begin_book_request(self, key: str, ttl_sec: float,
                           min_interval_sec: float,
                           stale_max_sec: float) -> dict:
        """Decide what the caller may do for one symbol.

        Returns one of:
          {"action": "cache",   payload, fetched_ts, age}  -- fresh hit
          {"action": "backoff", payload|None, fetched_ts, age,
           "retry_in_sec"}  -- 429 backoff active; payload is the last
           book when it is inside stale_max_sec, else None
          {"action": "request"}  -- caller may fetch now (its slot is
           reserved, so concurrent processes space their starts)
        """
        while True:
            now = self.clock()
            with self._locked() as state:
                entry = (state.get("books") or {}).get(key) or {}
                fetched_ts = float(entry.get("fetched_ts") or 0.0)
                payload = entry.get("payload")
                age = now - fetched_ts if fetched_ts else None
                if payload is not None and age is not None and age <= ttl_sec:
                    return {"action": "cache", "payload": payload,
                            "fetched_ts": fetched_ts, "age": age}
                backoff_until = float(state.get("backoff_until") or 0.0)
                if now < backoff_until:
                    usable = (payload is not None and age is not None
                              and age <= stale_max_sec)
                    return {"action": "backoff",
                            "payload": payload if usable else None,
                            "fetched_ts": fetched_ts if usable else None,
                            "age": age if usable else None,
                            "retry_in_sec": backoff_until - now}
                last = float(state.get("last_book_request_ts") or 0.0)
                wait = min_interval_sec - (now - last)
                if wait <= 0:
                    state["last_book_request_ts"] = now
                    self._save(state)
                    return {"action": "request"}
            # Another process started a request moments ago; wait outside
            # the lock, then re-check (it may have filled our cache).
            self.sleep(min(wait, min_interval_sec))

    def stale_book(self, key: str, stale_max_sec: float) -> dict | None:
        now = self.clock()
        with self._locked() as state:
            entry = (state.get("books") or {}).get(key) or {}
            fetched_ts = float(entry.get("fetched_ts") or 0.0)
            payload = entry.get("payload")
            if payload is None or not fetched_ts:
                return None
            age = now - fetched_ts
            if age > stale_max_sec:
                return None
            return {"payload": payload, "fetched_ts": fetched_ts, "age": age}

    def record_book_success(self, key: str, payload: dict,
                            fetched_ts: float | None = None) -> None:
        now = self.clock()
        with self._locked() as state:
            state.setdefault("books", {})[key] = {
                "fetched_ts": fetched_ts if fetched_ts is not None else now,
                "payload": payload,
            }
            if now >= float(state.get("backoff_until") or 0.0):
                state["backoff_level"] = 0
                state["backoff_until"] = 0.0
            self._save(state)

    # -- markets cache (list endpoint, expensive weight) --------------------
    def cached_markets(self, key: str, ttl_sec: float,
                       allow_stale: bool = False) -> dict | None:
        now = self.clock()
        with self._locked() as state:
            entry = (state.get("markets") or {}).get(key) or {}
            fetched_ts = float(entry.get("fetched_ts") or 0.0)
            payload = entry.get("payload")
            if payload is None or not fetched_ts:
                return None
            if allow_stale or now - fetched_ts <= ttl_sec:
                return payload
            return None

    def record_markets(self, key: str, payload: dict) -> None:
        with self._locked() as state:
            state.setdefault("markets", {})[key] = {
                "fetched_ts": self.clock(), "payload": payload}
            self._save(state)

    # -- shared 429 backoff --------------------------------------------------
    def backoff_remaining(self) -> float:
        now = self.clock()
        with self._locked() as state:
            return max(0.0, float(state.get("backoff_until") or 0.0) - now)

    def record_429(self, retry_after_sec: float | None = None) -> float:
        """Enter/extend shared backoff; returns the backoff seconds."""
        now = self.clock()
        with self._locked() as state:
            level = int(state.get("backoff_level") or 0)
            step = BACKOFF_STEPS_SEC[min(level, len(BACKOFF_STEPS_SEC) - 1)]
            backoff = max(step, float(retry_after_sec or 0.0))
            state["backoff_until"] = max(
                float(state.get("backoff_until") or 0.0), now + backoff)
            state["backoff_level"] = level + 1
            self._save(state)
            return backoff

    def record_success(self) -> None:
        now = self.clock()
        with self._locked() as state:
            if now >= float(state.get("backoff_until") or 0.0):
                if state.get("backoff_level") or state.get("backoff_until"):
                    state["backoff_level"] = 0
                    state["backoff_until"] = 0.0
                    self._save(state)
