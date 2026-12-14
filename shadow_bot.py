"""Shadow (paper) comparison bot -- NO orders, NO keys, read-only data.

Runs beside the live spread bot to compare entry ladders on the same
live market data: shadow ladder 5/7 bps vs live 3/5/7 (user approved
2026-12-14). Everything else mirrors live: same SignalEngine, exit
threshold 0.0, exit drop 2.0, exit confirmation 3 cycles, maker
threshold 3.0, 24h max hold, 4h window, 1-min confirmation, max 2 open
assets, 120s post-close cooldown, US market-open guard, $2/tranche
stop. Config values are read from the live config.json; only the
ladder levels and the tranche-1 entry cap (9.0 = first level + 4,
mirroring live 3 -> cap 7) are overridden.

Data feed: polls the sampler DB read-only (mode=ro, short indexed
reads). The sampler records $500 VWAP tradeable spreads; the live bot
trades $100. Shadow spreads are therefore slightly worse than what
live would lock -- a conservative bias against the shadow.

Hypothetical fills: entry and exit book at the signal sample's
tradeable spread (taker both legs). Live instead gets Arcus maker
price improvement and can suffer partial fills / hedge rejects /
reprice delays; none of that is modeled. No fees are deducted (live
maker-route fees are 0 at the Standard tier, so fee treatment matches)
and no funding is modeled on either side. $10 cumulative halt,
consecutive-loss pause and margin checks are NOT mirrored.

Storage: shadow_trades.db (pairs + meta). Pair IDs SH-<ASSET>-<n>,
counter seeded from the DB so IDs never collide across restarts.
OPEN pairs are resumed exactly on restart (engine tranche state is
restored from the stored entry fields) -- safe because no real money
is involved.

This process must never touch the live bot, its config or its journal,
and must never interrupt sampling: sampler DB access is read-only with
a short busy_timeout and one indexed query per asset per poll.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basis import Sample, is_crossed_book, load_samples_ro
from risk import in_market_open_guard
from strategy import SignalEngine, StrategyConfig

CST = timezone(timedelta(hours=8))
HERE = Path(__file__).resolve().parent

# The ONLY strategy differences vs live (user-approved comparison).
SHADOW_LADDER_BPS = (5.0, 7.0)
SHADOW_ENTRY_CAP_BPS = 9.0  # first level + 4, mirroring live 3 -> cap 7

NOTIONAL_USD = 100.0
STOP_LOSS_BPS = -200.0  # $2 on $100, mirrors live max_loss_per_pair_usd


def cst_str(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=CST).strftime("%Y-%m-%d %H:%M:%S")


def build_shadow_engines(assets: list[str],
                         cfg: dict) -> dict[str, SignalEngine]:
    """Mirror bot.build_engines' config mapping exactly, overriding only
    the ladder levels and the tranche-1 entry cap. (bot.py is not
    imported: it pulls in execution/clients; this mapping must be kept
    in sync with build_engines if live config keys change.)"""
    s = cfg.get("strategy", {})
    ladder = cfg.get("ladder", {})
    strat = StrategyConfig(
        window_hours=float(s.get("window_hours", 4.0)),
        min_window_minutes=float(s.get("min_window_minutes", 30.0)),
        one_min_seconds=float(s.get("one_min_seconds", 60.0)),
        one_min_min_samples=int(s.get("one_min_min_samples", 5)),
        target_profit_bps=float(s.get("target_profit_bps", 2.0)),
        adverse_selection_bps=float(s.get("adverse_selection_bps", 1.0)),
        max_hold_hours=float(s.get("max_hold_hours", 24.0)),
        arcus_taker_bps=float(cfg.get("fees_bps", {}).get("arcus_taker", 2.25)),
        lighter_taker_bps=float(cfg.get("fees_bps", {}).get("lighter_taker", 0.0)),
        arcus_maker_bps=float(cfg.get("fees_bps", {}).get("arcus_maker", 0.0)),
        ladder_levels_bps=SHADOW_LADDER_BPS,
        ladder_exit_drop_bps=float(ladder.get("exit_drop_bps", 2.0)),
        entry_dev_cap_bps=SHADOW_ENTRY_CAP_BPS,
        exit_spread_narrow_bps=float(s.get("exit_spread_narrow_bps", 2.0)),
        exit_confirm_cycles=int(s.get("exit_confirm_cycles", 3)))
    return {a: SignalEngine(a, strat) for a in assets}


@dataclass
class ShadowPair:
    pair_id: str
    asset: str
    direction: str            # "LONG" | "SHORT"
    tranche: int              # ladder level number (1..len(ladder))
    level_bps: float
    entry_spread_bps: float   # buy_e for LONG, sell_e for SHORT
    entry_deviation_bps: float
    entry_mid_bps: float
    opened_ts: float
    closed_ts: float | None = None
    exit_spread_bps: float | None = None
    net_bps: float | None = None
    net_usd: float | None = None
    hold_sec: float | None = None
    status: str = "OPEN"      # OPEN | CLOSED
    close_reason: str | None = None

    def pnl_bps(self, s: Sample) -> float:
        """Tradeable P&L in bps if closed at this sample."""
        if self.direction == "LONG":
            return s.sell_e - self.entry_spread_bps
        return self.entry_spread_bps - s.buy_e

    def exit_spread(self, s: Sample) -> float:
        return s.sell_e if self.direction == "LONG" else s.buy_e


class ShadowJournal:
    """Shadow's own SQLite DB. Never the live journal, never the
    sampler DB."""

    _COLS = ("pair_id", "asset", "direction", "tranche", "level_bps",
             "entry_spread_bps", "entry_deviation_bps", "entry_mid_bps",
             "opened_ts", "closed_ts", "exit_spread_bps", "net_bps",
             "net_usd", "hold_sec", "status", "close_reason")

    def __init__(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS pairs ("
            " pair_id TEXT PRIMARY KEY, asset TEXT, direction TEXT,"
            " tranche INTEGER, level_bps REAL, entry_spread_bps REAL,"
            " entry_deviation_bps REAL, entry_mid_bps REAL,"
            " opened_ts REAL, closed_ts REAL, exit_spread_bps REAL,"
            " net_bps REAL, net_usd REAL, hold_sec REAL, status TEXT,"
            " close_reason TEXT)")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,"
            " value TEXT)")
        self.conn.commit()

    def record_pair(self, p: ShadowPair) -> None:
        vals = [getattr(p, c) for c in self._COLS]
        self.conn.execute(
            f"INSERT OR REPLACE INTO pairs ({', '.join(self._COLS)})"
            f" VALUES ({', '.join('?' * len(self._COLS))})", vals)
        self.conn.commit()

    def open_pairs(self) -> list[ShadowPair]:
        rows = self.conn.execute(
            f"SELECT {', '.join(self._COLS)} FROM pairs"
            " WHERE status='OPEN' ORDER BY opened_ts").fetchall()
        return [ShadowPair(**dict(zip(self._COLS, r))) for r in rows]

    def max_pair_suffix(self, asset: str) -> int:
        """Highest n among SH-<ASSET>-<n> ids (0 = none), so a restart
        never reuses an ID (live CRCL-1 collision lesson, 2026-12-12)."""
        prefix = f"SH-{asset}-"
        best = 0
        for (pid,) in self.conn.execute("SELECT pair_id FROM pairs"):
            if pid.startswith(prefix):
                tail = pid[len(prefix):]
                if tail.isdigit():
                    best = max(best, int(tail))
        return best

    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
            (key, value))
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


class ShadowBot:
    """Paper-trading core: feed samples, book hypothetical pairs.

    Per sample, in order:
      1. stop-loss check on open tranches of the asset (crossed-book
         samples never price a stop -- impossible prices must not book
         impossible P&L);
      2. engine.evaluate for the entry/exit signal;
      3. act on the signal (asset cap / cooldown / market-open guard
         may skip an entry; a timeout EXIT on a crossed sample defers
         its accounting close to the next non-crossed sample).
    """

    def __init__(self, engines: dict[str, SignalEngine],
                 journal: ShadowJournal, *,
                 max_open_assets: int = 2,
                 cooldown_after_close_sec: float = 120.0,
                 market_open_guard_min: int = 5,
                 notional_usd: float = NOTIONAL_USD,
                 log=print) -> None:
        self.engines = engines
        self.journal = journal
        self.max_open_assets = max_open_assets
        self.cooldown_after_close_sec = cooldown_after_close_sec
        self.market_open_guard_min = market_open_guard_min
        self.notional_usd = notional_usd
        self.log = log
        self.open: dict[tuple[str, int], ShadowPair] = {}
        self.counters = {a: journal.max_pair_suffix(a) for a in engines}
        self.last_ts: dict[str, float] = {}
        self.last_dev: dict[str, float | None] = {a: None for a in engines}
        self.last_close_ts = 0.0
        self._skip_logged: set[str] = set()
        self.skipped_entries = 0

    # -- lifecycle -----------------------------------------------------

    def resume(self) -> int:
        """Reload OPEN pairs from the journal and restore engine tranche
        state exactly (entry spread/deviation/opened_ts are stored)."""
        resumed = 0
        for p in self.journal.open_pairs():
            engine = self.engines.get(p.asset)
            if engine is None or not (1 <= p.tranche
                                      <= len(engine.cfg.ladder_levels_bps)):
                self.log(f"[shadow] cannot resume {p.pair_id}: asset or "
                         f"tranche {p.tranche} not in current ladder; "
                         f"closing accounting with no net")
                p.status = "CLOSED"
                p.closed_ts = time.time()
                p.close_reason = "resume_failed_config_change"
                self.journal.record_pair(p)
                continue
            engine.mark_open_tranche(
                p.tranche, p.direction, p.entry_spread_bps, p.opened_ts,
                entry_mid=p.entry_mid_bps,
                entry_trade_e=p.entry_spread_bps)
            self.open[(p.asset, p.tranche)] = p
            resumed += 1
            self.log(f"[shadow] resumed {p.pair_id} {p.direction} "
                     f"tranche {p.tranche} entry {p.entry_spread_bps:.2f} "
                     f"bps opened {cst_str(p.opened_ts)}")
        return resumed

    def warmup(self, db_path: Path, hours: float = 4.5) -> dict[str, int]:
        """Prime rolling windows from the sampler DB (read-only). No
        signals are evaluated on historical samples: the shadow only
        trades from now on."""
        counts: dict[str, int] = {}
        since = time.time() - hours * 3600
        for asset, engine in self.engines.items():
            samples = load_samples_ro(db_path, asset, since)
            fed = 0
            for s in samples:
                if is_crossed_book(s):
                    continue
                engine.window.add(s.ts, s.mid)
                engine.one_min.add(s.ts, s.mid)
                fed += 1
            counts[asset] = fed
            self.last_ts[asset] = (samples[-1].ts if samples
                                   else time.time())
        return counts

    # -- sample handling ------------------------------------------------

    def on_sample(self, asset: str, s: Sample) -> None:
        engine = self.engines[asset]
        if not is_crossed_book(s):
            self._check_stop_loss(asset, s)
        sig = engine.evaluate(s)
        self.last_dev[asset] = sig.deviation_bps
        if sig.direction in ("LONG", "SHORT"):
            self._on_entry_signal(asset, s, sig)
        elif sig.direction == "EXIT":
            self._on_exit_signal(asset, s, sig)

    def _check_stop_loss(self, asset: str, s: Sample) -> None:
        for (a, tranche), pair in list(self.open.items()):
            if a != asset:
                continue
            pnl = pair.pnl_bps(s)
            if pnl <= STOP_LOSS_BPS:
                self._close_pair(pair, s,
                                 f"stop_loss pnl {pnl:.2f} bps "
                                 f"<= {STOP_LOSS_BPS:.0f}")

    def _on_entry_signal(self, asset: str, s: Sample, sig) -> None:
        open_assets = {a for (a, _) in self.open}
        if asset not in open_assets and len(open_assets) >= self.max_open_assets:
            self.skipped_entries += 1
            if asset not in self._skip_logged:
                self._skip_logged.add(asset)
                self.log(f"[shadow] skip {asset} {sig.direction} tranche "
                         f"{sig.tranche}: max open assets "
                         f"({self.max_open_assets}) reached "
                         f"({sorted(open_assets)})")
            return
        if s.ts - self.last_close_ts < self.cooldown_after_close_sec:
            self.skipped_entries += 1
            return  # live mirrors this; too frequent to log each tick
        if in_market_open_guard(s.ts, self.market_open_guard_min):
            self.skipped_entries += 1
            return
        self._skip_logged.discard(asset)
        engine = self.engines[asset]
        entry_spread = s.buy_e if sig.direction == "LONG" else s.sell_e
        self.counters[asset] += 1
        pair = ShadowPair(
            pair_id=f"SH-{asset}-{self.counters[asset]}",
            asset=asset, direction=sig.direction, tranche=sig.tranche,
            level_bps=engine.cfg.ladder_levels_bps[sig.tranche - 1],
            entry_spread_bps=entry_spread,
            entry_deviation_bps=sig.deviation_bps,
            entry_mid_bps=s.mid, opened_ts=s.ts)
        self.open[(asset, sig.tranche)] = pair
        self.journal.record_pair(pair)
        engine.mark_open_tranche(sig.tranche, sig.direction, entry_spread,
                                 s.ts, entry_mid=s.mid,
                                 entry_trade_e=entry_spread)
        self.log(f"[shadow] OPEN {pair.pair_id} {sig.direction} tranche "
                 f"{sig.tranche} entry {entry_spread:.2f} bps dev "
                 f"{sig.deviation_bps:+.2f} @ {cst_str(s.ts)}")

    def _on_exit_signal(self, asset: str, s: Sample, sig) -> None:
        pair = self.open.get((asset, sig.tranche))
        if pair is None:
            self.log(f"[shadow] EXIT signal for {asset} tranche "
                     f"{sig.tranche} with no open pair (ignored)")
            # Keep engine state consistent anyway.
            self.engines[asset].mark_closed_tranche(sig.tranche)
            return
        if is_crossed_book(s):
            # Only a timeout EXIT can fire on a crossed sample. Do not
            # book impossible prices; the engine keeps signaling EXIT
            # (tranche still marked open) and the next clean sample
            # closes the accounting.
            self.log(f"[shadow] {pair.pair_id} timeout on crossed-book "
                     f"sample; deferring close to next clean sample")
            return
        self._close_pair(pair, s, sig.reason)

    def _close_pair(self, pair: ShadowPair, s: Sample, reason: str) -> None:
        pair.exit_spread_bps = pair.exit_spread(s)
        pair.net_bps = pair.pnl_bps(s)
        pair.net_usd = pair.net_bps / 10_000.0 * self.notional_usd
        pair.closed_ts = s.ts
        pair.hold_sec = s.ts - pair.opened_ts
        pair.status = "CLOSED"
        pair.close_reason = reason
        self.journal.record_pair(pair)
        self.open.pop((pair.asset, pair.tranche), None)
        self.engines[pair.asset].mark_closed_tranche(pair.tranche)
        self.last_close_ts = s.ts
        self.log(f"[shadow] CLOSE {pair.pair_id} {pair.direction} net "
                 f"{pair.net_bps:+.2f} bps (${pair.net_usd:+.4f}) hold "
                 f"{pair.hold_sec:.0f}s @ {cst_str(s.ts)}: {reason}")

    # -- polling ---------------------------------------------------------

    def poll_once(self, db_path: Path) -> int:
        """Feed every sampler row newer than last_ts per asset.
        Read-only, one short connection per poll. Returns rows fed."""
        fed = 0
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True,
                                   timeout=2.0)
        except sqlite3.Error as exc:
            self.log(f"[shadow] sampler DB open failed: {exc}")
            return 0
        try:
            conn.execute("PRAGMA busy_timeout=2000")
            for asset in self.engines:
                rows = conn.execute(
                    "SELECT ts, asset, mid, sell_e, buy_e, e_spread,"
                    " a_spread, notional, e_mid, a_mid, e_age, a_age"
                    " FROM samples WHERE asset=? AND ts>? ORDER BY ts",
                    (asset, self.last_ts.get(asset, 0.0))).fetchall()
                for r in rows:
                    if r[2] is None or r[3] is None or r[4] is None:
                        continue  # incomplete row; never signal on it
                    s = Sample(*r)
                    self.on_sample(asset, s)
                    self.last_ts[asset] = s.ts
                    fed += 1
        except sqlite3.Error as exc:
            # Sampler writes constantly; a locked read just retries on
            # the next poll. Never let this disturb sampling.
            self.log(f"[shadow] sampler poll error (will retry): {exc}")
        finally:
            conn.close()
        return fed

    def heartbeat_line(self) -> str:
        devs = " ".join(
            f"{a}={self.last_dev[a]:+.2f}" if self.last_dev[a] is not None
            else f"{a}=?" for a in self.engines)
        open_str = ",".join(sorted(p.pair_id for p in self.open.values()))
        return (f"[shadow] heartbeat {cst_str(time.time())} dev {devs} "
                f"open=[{open_str}] skipped={self.skipped_entries}")


def _pid_alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return b"shadow_bot.py" in f.read()
    except OSError:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Shadow comparison bot (paper)")
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--sampler-db",
                    default="/root/sampling/basis_lighter_rh.db")
    ap.add_argument("--journal-db", default=str(HERE / "shadow_trades.db"))
    ap.add_argument("--pidfile", default=str(HERE / "shadow.pid"))
    ap.add_argument("--poll-sec", type=float, default=3.0)
    ap.add_argument("--warmup-hours", type=float, default=4.5)
    args = ap.parse_args()

    pidfile = Path(args.pidfile)
    if pidfile.exists():
        try:
            old = int(pidfile.read_text().strip())
        except ValueError:
            old = 0
        if old and old != __import__("os").getpid() and _pid_alive(old):
            print(f"[shadow] already running as PID {old}; exiting",
                  flush=True)
            return 1
    import os
    pidfile.write_text(str(os.getpid()))

    with open(args.config) as f:
        cfg = json.load(f)
    assets = cfg.get("assets", ["NVDA", "SNDK", "AMD", "SPY", "AAPL",
                                "CRCL", "QQQ"])
    risk = cfg.get("risk", {})
    engines = build_shadow_engines(assets, cfg)
    journal = ShadowJournal(args.journal_db)
    if journal.get_meta("shadow_started_ts") is None:
        journal.set_meta("shadow_started_ts", str(time.time()))
    bot = ShadowBot(
        engines, journal,
        max_open_assets=int(risk.get("max_open_assets", 2)),
        cooldown_after_close_sec=float(
            risk.get("cooldown_after_close_sec", 120.0)),
        market_open_guard_min=int(risk.get("market_open_guard_min", 5)),
        notional_usd=float(cfg.get("ladder", {}).get(
            "per_tranche_notional_usd", NOTIONAL_USD)),
        log=lambda m: print(m, flush=True))

    strat = next(iter(engines.values())).cfg
    print(f"[shadow] start {cst_str(time.time())} pid={os.getpid()} "
          f"ladder={strat.ladder_levels_bps} cap={strat.entry_dev_cap_bps} "
          f"exit_narrow={strat.exit_spread_narrow_bps} "
          f"confirm={strat.exit_confirm_cycles} assets={assets}",
          flush=True)
    resumed = bot.resume()
    counts = bot.warmup(Path(args.sampler_db), hours=args.warmup_hours)
    print(f"[shadow] resumed {resumed} open pairs; warmup samples "
          f"{counts}", flush=True)

    poll_no = 0
    while True:
        try:
            bot.poll_once(Path(args.sampler_db))
        except Exception as exc:  # never die on a bad tick
            print(f"[shadow] poll exception (continuing): {exc!r}",
                  flush=True)
        poll_no += 1
        if poll_no % 10 == 1:
            print(bot.heartbeat_line(), flush=True)
        time.sleep(args.poll_sec)


if __name__ == "__main__":
    sys.exit(main())
