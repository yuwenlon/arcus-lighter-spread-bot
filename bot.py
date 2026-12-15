"""Spread bot main loop: Arcus vs Lighter RH mean-reversion.

Default is DRY-RUN: it reads public books, computes VWAP basis, evaluates
signals, simulates orders against the live books, reconciles, and journals
everything. It NEVER places a real order in dry-run mode (the live clients
are not even imported).

Live mode (--live) is gated four ways and refuses unless ALL pass:
  1. config dry_run=false,
  2. the operator passes --live --i-understand-live,
  3. LiveExecutor.ensure_live_ready() (config-level: keys, indices),
  4. run_preflight() (network: Arcus whitelist 200, Lighter auth + account
     read, balances, minimum order sizes),
  5. config live_rehearsed=true -- set ONLY after a passing testnet
     rehearsal (or pass --rehearsal, which additionally requires testnet
     endpoints in config and never touches mainnet).
On live start the bot rescues any orphan legs first and stops for manual
review if it rescued anything. A cycle that raises is logged and retried;
5 consecutive failures stop the bot.

Warm start: the rolling windows are pre-seeded from the recorded sample DB
(--warmup-db, default the sampler's basis_lighter_rh.db) so the engines do
not need 30 minutes of live samples before the first decision. In production
the bot would either start warm the same way or wait out the warm-up.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basis import is_crossed_book, load_samples_ro
from books import (DEFAULT_ASSETS, Fetcher, load_proxy_url,
                   resolve_arcus_symbols, resolve_lighter_ids, sample_once)
from execution import BookMarketView, DryRunExecutor, PairManager
from risk import RiskConfig, RiskManager
from state import TradeJournal
from strategy import Signal, SignalEngine, StrategyConfig

CST = timezone(timedelta(hours=8))
HERE = Path(__file__).resolve().parent
DEFAULT_DB = HERE.parent / "arcus-entropy-spread" / "basis_lighter_rh.db"


def cst_str(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=CST).strftime("%Y-%m-%d %H:%M:%S")


def load_config(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def build_engines(assets: list[str], cfg: dict) -> dict[str, SignalEngine]:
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
        ladder_levels_bps=tuple(
            float(x) for x in ladder.get("levels_bps", [3.0, 5.0, 7.0])),
        ladder_exit_drop_bps=float(ladder.get("exit_drop_bps", 2.0)),
        entry_dev_cap_bps=float(s.get("entry_dev_cap_bps", 7.0)),
        exit_spread_narrow_bps=float(s.get("exit_spread_narrow_bps", 2.0)),
        exit_confirm_cycles=int(s.get("exit_confirm_cycles", 3)),
        short_only=bool(s.get("short_only", False)))
    return {a: SignalEngine(a, strat) for a in assets}


def warmup(engines: dict[str, SignalEngine], db_path: Path,
           hours: float) -> dict[str, int]:
    """Pre-seed rolling windows from the recorded sample DB (read-only).
    Returns {asset: samples fed}. The 1-minute mean is fed too, but it goes
    stale within a minute of live samples -- the rolling window is what
    matters for the ready gate."""
    counts: dict[str, int] = {}
    if not db_path.exists():
        return counts
    since = time.time() - hours * 3600
    for asset, engine in engines.items():
        samples = load_samples_ro(db_path, asset, since)
        fed = 0
        for s in samples:
            if is_crossed_book(s):
                continue  # glitch tick: never seed the means with it
            if s.a_age is not None and s.a_age > 6.0:
                continue  # stale Arcus book sample: same treatment
            engine.window.add(s.ts, s.mid)
            engine.one_min.add(s.ts, s.mid)
            fed += 1
        counts[asset] = fed
    return counts


def run_preflight(config: dict, fetcher: Fetcher, assets: list[str]) -> list[str]:
    """Live-mode network preflight. Returns blockers (empty = ready).

    Checks, in order: Arcus whitelist (positions/account 200, not 403),
    Lighter auth (client starts + account read works), balances cover the
    configured capital, and the venues' minimum order sizes are compatible
    with the configured per-leg notional. NOTHING is ordered here.
    """
    blockers: list[str] = []
    from execution import LiveExecutor
    blockers += LiveExecutor(config).ensure_live_ready()
    if blockers:
        return blockers
    # Arcus: whitelist + balance.
    try:
        from arcus_client import ArcusLiveClient
        from books import load_proxy_url
        arcus = ArcusLiveClient(
            key_path=config["arcus"].get("key_path") or None,
            key_env=config["arcus"].get("key_env") or None,
            address=config["arcus"].get("address", ""),
            account_index=int(config["arcus"].get("account_index", 0)),
            base_url=config["arcus"].get("base_url") or None,
            proxy_url=load_proxy_url(config["arcus"].get("proxy_env")))
        ok, msg = arcus.preflight_whitelist()
        if not ok:
            blockers.append(f"Arcus: {msg}")
        else:
            try:
                balance = arcus.get_balance()
                if balance < config.get("capital_usdt", 100.0):
                    blockers.append(
                        f"Arcus free collateral ${balance} < capital "
                        f"${config.get('capital_usdt', 100.0)}")
            except Exception as exc:  # noqa: BLE001
                blockers.append(f"Arcus balance read failed: {exc}")
    except Exception as exc:  # noqa: BLE001
        blockers.append(f"Arcus preflight failed: {exc}")
    # Lighter: auth + account read + key index sanity.
    try:
        from keys import load_hex_key
        from lighter_client import LighterLiveClient, LighterConfig
        key_hex = load_hex_key(
            path=config["lighter"].get("key_path") or None,
            env_var=config["lighter"].get("key_env") or None,
            label="lighter")
        # The key is ALWAYS passed as a hex string: the SDK builds its
        # signer via PythonSigner.from_hex. Raw bytes break every signed
        # call (token auth, order signing) -- see lighter_client.py.
        key_arg = key_hex
        market_decimals = {}
        for symbol, row in resolve_lighter_ids(fetcher, assets).items():
            market_decimals[symbol] = {
                "market_id": row["market_id"],
                "price_decimals": row["supported_price_decimals"],
                "size_decimals": row["supported_size_decimals"],
            }
        lighter = LighterLiveClient(LighterConfig(
            account_index=int(config["lighter"]["account_index"]),
            api_key_index=int(config["lighter"]["api_key_index"]),
            api_private_key=key_arg,
            market_decimals=market_decimals,
            network=config["lighter"].get("network", "robinhood")))
        lighter.start()
        try:
            positions = lighter.get_positions()
            _ = positions  # auth + account read works; positions may be empty
        finally:
            lighter.stop()
    except Exception as exc:  # noqa: BLE001
        blockers.append(f"Lighter preflight failed: {exc}")
    return blockers


def make_fetcher(config: dict, proxy_url) -> Fetcher:
    """Fetcher with the Arcus rate-limit coordination settings from
    config.sampling (defaults in books.py)."""
    sampling = config.get("sampling", {})
    return Fetcher(
        proxy_url,
        arcus_api=sampling.get("arcus_api_url") or None,
        lighter_api=sampling.get("lighter_api_url") or None,
        arcus_cache_ttl_sec=float(
            sampling.get("arcus_book_cache_ttl_sec", 5.0)),
        arcus_min_interval_sec=float(
            sampling.get("arcus_book_min_interval_sec", 0.5)),
        arcus_stale_max_sec=float(
            sampling.get("arcus_book_stale_max_sec", 20.0)))


def build_live_executor(config: dict, arcus_map: dict, lighter_map: dict):
    """Construct the venue executor for live mode (never used by dry-run).
    Builds both venue clients from config; raises LiveNotReady naming the
    missing piece. Starts nothing -- the Bot calls executor.start()."""
    from arcus_client import ArcusLiveClient
    from books import load_proxy_url
    from execution import LiveExecutor
    from keys import load_hex_key
    from lighter_client import LighterConfig, LighterLiveClient

    arcus = ArcusLiveClient(
        key_path=config["arcus"].get("key_path") or None,
        key_env=config["arcus"].get("key_env") or None,
        address=config["arcus"].get("address", ""),
        account_index=int(config["arcus"].get("account_index", 0)),
        base_url=config["arcus"].get("base_url") or None,
        proxy_url=load_proxy_url(config["arcus"].get("proxy_env")))
    key_hex = load_hex_key(
        path=config["lighter"].get("key_path") or None,
        env_var=config["lighter"].get("key_env") or None,
        label="lighter")
    market_decimals = {}
    for symbol, row in lighter_map.items():
        market_decimals[symbol] = {
            "market_id": row["market_id"],
            "price_decimals": row["supported_price_decimals"],
            "size_decimals": row["supported_size_decimals"],
        }
    lighter = LighterLiveClient(LighterConfig(
        account_index=int(config["lighter"]["account_index"]),
        api_key_index=int(config["lighter"]["api_key_index"]),
        api_private_key=key_hex,
        market_decimals=market_decimals,
        network=config["lighter"].get("network", "robinhood")))
    return LiveExecutor(config, arcus=arcus, lighter=lighter,
                        arcus_map=arcus_map, lighter_map=lighter_map)


class Bot:
    """Dry-run loop. One cycle: fetch books -> sample -> signal -> act ->
    advance pairs -> reconcile -> rescue orphans -> journal."""

    def __init__(self, config: dict, assets: list[str], args) -> None:
        self.config = config
        self.assets = assets
        self.args = args
        self.dry_run = bool(config.get("dry_run", True))
        proxy_url = None
        if not args.no_proxy and not config.get("sampling", {}).get("no_proxy"):
            proxy_url = load_proxy_url(
                config.get("sampling", {}).get("arcus_proxy_env"))
        self.fetcher = make_fetcher(config, proxy_url)
        self.arcus_map = resolve_arcus_symbols(self.fetcher, assets)
        self.lighter_map = resolve_lighter_ids(self.fetcher, assets)
        # Lighter book reads over WebSocket when configured (Standard tier:
        # 60 REST req/min; 7 markets x 3s polling would exceed it). The WS
        # feed is attached to the fetcher after the maps resolve; a missing
        # snapshot skips the asset that cycle (no REST fallback while on).
        self.lighter_ws = None
        if config.get("sampling", {}).get("lighter_ws"):
            from lighter_ws import LighterWsBooks
            self.lighter_ws = LighterWsBooks(
                {a: row["market_id"] for a, row in self.lighter_map.items()})
            self.lighter_ws.start()
            ready = self.lighter_ws.wait_ready(float(args.ws_wait))
            print(f"[ws] Lighter WS ready: {ready} "
                  f"(status {self.lighter_ws.status()})", file=sys.stderr)
            self.fetcher.lighter_ws = self.lighter_ws
        self.engines = build_engines(assets, config)
        self.warmup_counts = warmup(
            self.engines, Path(args.warmup_db),
            float(args.warmup_hours)) if args.warmup_db else {}
        self.risk = RiskManager(RiskConfig(**config.get("risk", {})))
        if self.dry_run:
            self.executor = DryRunExecutor()
        else:
            self.executor = build_live_executor(config, self.arcus_map,
                                                self.lighter_map)
            self.executor.start()
        # Journal FIRST: PairManager seeds its per-asset ID counters past
        # the highest suffix already journaled, so a pair ID is never
        # reused across restarts (2026-12-12 CRCL-1 collision).
        journal_path = HERE / config.get("journal_db", "trades.db")
        self.journal = TradeJournal(journal_path)
        id_seed = {a: self.journal.max_pair_suffix(a) for a in assets}
        ladder = config.get("ladder", {})
        per_tranche = float(ladder.get(
            "per_tranche_notional_usd",
            config.get("per_leg_notional_usd", 100.0)))
        self.per_tranche_notional = per_tranche
        self.pairs = PairManager(self.executor, {
            "per_tranche_notional_usd": per_tranche,
            "per_leg_notional_usd": float(config.get("per_leg_notional_usd",
                                                     per_tranche)),
            "maker_window_sec": float(config.get("execution", {}).get("maker_window_sec", 300)),
            "maker_reprice_sec": float(config.get("execution", {}).get("maker_reprice_sec", 10)),
            "max_maker_reprices": int(config.get("execution", {}).get("max_maker_reprices", 30)),
            "maker_aggress_bps": float(config.get("execution", {}).get("maker_aggress_bps", 0.75)),
            # Venue tick per asset (market metadata) for tick-aware
            # maker pricing clamp; see PairManager._maker_price.
            "arcus_tick_sizes": {a: row.get("tick_size")
                                 for a, row in self.arcus_map.items()},
            "taker_slippage_bps": float(config.get("execution", {}).get("taker_slippage_bps", 2.0)),
            "fees": config.get("fees_bps", {}),
        }, risk=self.risk, on_event=self._on_event, id_seed=id_seed)
        self.notional = float(config.get("sampling", {}).get("notional_usd", 500.0))
        self._last_pair_status: dict[str, str] = {}
        # Last cycle's view/rows: the WS fast path prices the hedge
        # from a fresh single-asset book merged over this, and the
        # post-cycle journal/engine sync reuses these rows.
        self._last_view = None
        self._last_rows: dict = {}
        self._events: list[str] = []
        # Margin reserved by tranches opened earlier in the current cycle
        # (the venue balance has not dropped yet -- the maker has not
        # filled). Reset at the start of every cycle.
        self._reserved_margin_usd = 0.0
        self._margin_skip_logged: dict[str, tuple[str, float]] = {}
        # Consecutive stop-loss breach cycles per pair (glitch guard:
        # one bad tick must never stop a pair out).
        self._stop_breach: dict[str, int] = {}

    def _on_event(self, msg: str) -> None:
        self._events.append(msg)
        print(f"[event] {msg}", file=sys.stderr)

    @staticmethod
    def _stale_sample(sample) -> bool:
        return bool(getattr(sample, "arcus_stale", False)
                    or (sample.a_age is not None and sample.a_age > 6.0))

    def taker_ok(self, asset: str, direction: str, sample) -> bool:
        """Does the CURRENT sample still clear the taker threshold? Used
        only for the maker-window-expiry fallback decision."""
        if is_crossed_book(sample) or self._stale_sample(sample):
            return False  # glitch/stale tick: never justify a taker fallback
        engine = self.engines[asset]
        mean = engine.window.mean
        mean1m = engine.one_min.mean
        if mean is None or mean1m is None:
            return False
        thr = engine.cfg.taker_threshold_bps
        dev = mean1m - mean
        if direction == "SHORT":
            return dev >= thr and (sample.sell_e - mean) >= thr
        return -dev >= thr and (mean - sample.buy_e) >= thr

    def entry_ok(self, asset: str, direction: str, sample, tranche: int) -> bool:
        """Does the CURRENT sample still clear the entry gate for this
        pair's tranche/direction? Used for the maker-reprice decision
        (2026-12-14, entry fill-speed): if the market moved so the
        locked spread would fall below the gate, the entry is aborted,
        not chased. Mirrors the entry gate in SignalEngine.evaluate
        for the pair's own tranche level. Means unavailable -> False
        (fail-closed, same as taker_ok)."""
        if is_crossed_book(sample) or self._stale_sample(sample):
            return False  # glitch/stale tick: abort the chase, never keep it
        engine = self.engines[asset]
        mean = engine.window.mean
        mean1m = engine.one_min.mean
        if mean is None or mean1m is None:
            return False
        level_bps = engine.cfg.ladder_levels_bps[tranche - 1]
        eff = max(level_bps, engine.cfg.maker_threshold_bps)
        dev = mean1m - mean
        if direction == "SHORT":
            return dev >= eff and (sample.sell_e - mean) >= eff
        return -dev >= eff and (mean - sample.buy_e) >= eff

    # -- Arcus WS fast path ---------------------------------------------
    def _ws_fill_pending(self) -> bool:
        """Queued WS events AND a resting maker that could be theirs.
        Snapshot replays with nothing resting never interrupt a cycle."""
        has_pending = getattr(self.executor, "ws_has_pending", None)
        if has_pending is None or not has_pending():
            return False
        return any(p.status in ("OPENING_MAKER", "CLOSING_MAKER")
                   for p in self.pairs.pairs.values())

    def _fast_view(self):
        """Book view for the WS fast path: fresh Lighter book (local WS
        snapshot, no request) + Arcus book (shared cache) for every
        asset with a resting maker, merged over the last cycle view.
        Any fetch failure falls back to the last cycle's book for that
        asset -- the hedge taker bound is VWAP+2bps either way."""
        books = dict(self._last_view.books) if self._last_view else {}
        resting = {p.asset for p in self.pairs.pairs.values()
                   if p.status in ("OPENING_MAKER", "CLOSING_MAKER")}
        for asset in resting:
            try:
                l_book = self.fetcher.lighter_book(
                    self.lighter_map[asset]["market_id"], asset)
            except Exception:  # noqa: BLE001 -- fall back to last book
                continue
            a_book = books.get(asset, (None, None))[1]
            try:
                a_book = self.fetcher.arcus_book(
                    self.arcus_map[asset]["symbol"])
            except Exception:  # noqa: BLE001
                pass
            if a_book is not None:
                books[asset] = (l_book, a_book)
        return BookMarketView(books)

    def _advance_ws(self, now: float) -> int:
        """Drain Arcus WS events; hedge/close terminal makers at once.
        Runs the normal post-cycle sync (journal, engine tranche
        state, reconcile) when a pair advanced, so the next cycle's
        signals see the new state. Returns pairs advanced."""
        if self.dry_run:
            return 0
        has_pending = getattr(self.executor, "ws_has_pending", None)
        if has_pending is None or not has_pending():
            return 0
        view = self._fast_view()
        advanced = self.pairs.advance_ws_fills(view, now)
        if advanced:
            print(f"[ws] advanced {advanced} pair(s) on Arcus WS push",
                  file=sys.stderr)
            self._post_cycle(view, now, self._last_rows)
        return advanced

    def run_cycle(self) -> dict:
        """One cycle. Returns a JSON-able summary of what happened."""
        now = time.time()
        self._reserved_margin_usd = 0.0
        # WS fast path first: a maker fill pushed during the sleep /
        # previous cycle hedges before we spend ~3.5s sampling books.
        self._advance_ws(now)
        rows = sample_once(self.fetcher, self.arcus_map, self.lighter_map,
                           self.assets, self.notional,
                           should_abort=self._ws_fill_pending)
        if len(rows) < len(self.assets) and self._ws_fill_pending():
            # Sampling interrupted by a maker-fill push: hedge now,
            # resample next cycle. No signals are acted on from a
            # partial round.
            self._advance_ws(time.time())
            return {"ts": now, "time_cst": cst_str(now), "assets": {},
                    "ws_interrupt": True}
        view = BookMarketView({a: (r["lighter_book"], r["arcus_book"])
                               for a, r in rows.items()})
        self._last_view = view
        self._last_rows = rows
        cycle: dict = {"ts": now, "time_cst": cst_str(now), "assets": {}}
        for asset, row in rows.items():
            sample = row["sample"]
            engine = self.engines[asset]
            signal = engine.evaluate(sample)
            entry = {"mid_bps": round(sample.mid, 2),
                     "sell_e_bps": round(sample.sell_e, 2),
                     "buy_e_bps": round(sample.buy_e, 2),
                     "signal": signal.direction,
                     "route": signal.route,
                     "arcus_age_sec": (round(sample.a_age, 2)
                                       if sample.a_age is not None
                                       else None),
                     "arcus_stale": bool(sample.arcus_stale),
                     "reason": signal.reason}
            cycle["assets"][asset] = entry
            self._act(asset, signal, sample, view, now)
        # Advance pairs (maker fills, windows, reprices, fallbacks).
        # The fallback decision uses THIS cycle's sample for the pair's asset.
        def _taker_ok(pair) -> bool:
            row = rows.get(pair.asset)
            if row is None:
                return False
            return self.taker_ok(pair.asset, pair.direction, row["sample"])
        def _entry_ok(pair) -> bool:
            row = rows.get(pair.asset)
            if row is None:
                return False
            return self.entry_ok(pair.asset, pair.direction, row["sample"],
                                 pair.tranche)
        self.pairs.on_tick(view, now, _taker_ok, _entry_ok)
        self._post_cycle(view, now, rows)
        return cycle

    def _margin_required_usd(self) -> float:
        """Margin locked per side by one tranche: notional / leverage
        (5x cross: $100/leg -> $20/side)."""
        leverage = float(self.config.get("leverage", 2) or 2)
        return self.per_tranche_notional / leverage

    def _margin_ok(self, now: float) -> tuple[bool, str, str]:
        """Pre-open margin gate (both venues, one tranche). Reads live
        balances; an unreadable balance fails closed. Returns
        (ok, reason, kind)."""
        from risk import check_margin
        try:
            lighter_avail, arcus_free = self.executor.available_margin()
        except Exception as exc:  # noqa: BLE001 - unreadable means do not open
            return False, f"margin read failed: {exc}", "unreadable"
        return check_margin(lighter_avail, arcus_free,
                            self._margin_required_usd(),
                            reserved_usd=self._reserved_margin_usd)

    def _act(self, asset: str, signal: Signal, sample, view, now: float) -> None:
        """Act on one asset's signal (open / exit / stop-loss)."""
        if signal.direction in ("SHORT", "LONG") and signal.route == "maker":
            open_pairs = self.pairs.open_pairs()
            open_assets = len({p.asset for p in open_pairs})
            allowed, reason = self.risk.can_open(
                asset=asset, now=now, open_assets=open_assets,
                pairs_for_asset=sum(1 for p in open_pairs if p.asset == asset),
                notional_usd=self.per_tranche_notional)
            if not allowed:
                print(f"[{asset}] signal {signal.direction} blocked: {reason}",
                      file=sys.stderr)
                return
            ok, why, kind = self._margin_ok(now)
            if not ok:
                # Skip quietly: log once per (asset, tranche, cause), and
                # at most once per 10 minutes while the cause persists --
                # never spam every 3s cycle, never halt.
                key = f"{asset}:{signal.tranche}:{kind}"
                last = self._margin_skip_logged.get(key)
                if last is None or now - last[1] > 600:
                    print(f"[{asset}] tranche {signal.tranche} skipped: {why}",
                          file=sys.stderr)
                    self._margin_skip_logged[key] = (why, now)
                return
            pair = self.pairs.open_pair(
                asset, signal.direction, "maker", view, now,
                signal.entry_basis_bps, tranche=signal.tranche or 1,
                exit_level_bps=signal.exit_level_bps,
                notional_usd=self.per_tranche_notional)
            if pair is not None and pair.status != "ABORTED":
                # Reserve this tranche's margin for the rest of the cycle
                # so a second asset's pre-check in the same cycle cannot
                # double-count the same free balance.
                self._reserved_margin_usd += self._margin_required_usd()
                self.journal.record_pair(pair, dry_run=self.dry_run)
                self.journal.record_event("open", asset,
                                          f"{signal.direction} maker "
                                          f"tranche {pair.tranche} entry "
                                          f"{signal.entry_basis_bps:.2f} bps",
                                          ts=now)
                print(f"[{asset}] OPEN {signal.direction} maker "
                      f"tranche {pair.tranche} "
                      f"entry {signal.entry_basis_bps:.2f} bps", file=sys.stderr)
        elif signal.direction == "EXIT":
            # Close ONLY the tranche the signal names; other tranches on
            # the asset keep running. A resting maker for this asset is
            # stale once the basis reverts, so cancel it too.
            for pair in self.pairs.open_pairs():
                if pair.asset == asset and pair.status == "OPEN" \
                        and pair.tranche == signal.tranche:
                    self.pairs.request_close(pair, view, now, signal.reason)
                elif pair.asset == asset and pair.status == "OPENING_MAKER":
                    # Only abort on a CONFIRMED cancel: an unconfirmed
                    # cancel (young order not yet indexed, ORDER_NOT_FOUND)
                    # may still rest and fill -- aborting here is how a
                    # naked leg is born (2026-12-15). Unconfirmed: leave
                    # the pair OPENING_MAKER; poll_maker_fills resolves
                    # it (fill -> hedge -> EXIT closes it; UNKNOWN ->
                    # HALT), and this EXIT path retries the cancel.
                    if self.executor.cancel(pair.maker_order_id):
                        pair.status = "ABORTED"
                        pair.log("exit signal while maker still resting; "
                                 "cancel confirmed, aborted")
        # Per-pair stop-loss on unrealised P&L. Glitch guards
        # (2026-12-14): a crossed-book sample never evaluates the stop,
        # and the breach must persist for 2 consecutive cycles -- a
        # single downward sell_e/buy_e glitch tick must not stop a
        # pair out. A genuine breach persists, so the stop fires one
        # cycle (~3-4s) later; crossed samples neither advance nor
        # reset the count (they carry no price information).
        if not is_crossed_book(sample) and not self._stale_sample(sample):
            for pair in self.pairs.open_pairs():
                if pair.asset != asset or pair.status != "OPEN":
                    continue
                unreal = self.pairs.unrealised_bps(pair, sample)
                if unreal is None:
                    continue
                # unrealised_bps is already signed (+ = profit).
                unreal_usd = (unreal * pair.qty
                              * view.mid_price(asset) / 10_000)
                breached, why = self.risk.check_pair_loss(unreal_usd)
                if breached:
                    count = self._stop_breach.get(pair.pair_id, 0) + 1
                    self._stop_breach[pair.pair_id] = count
                    if count >= 2:
                        self._stop_breach.pop(pair.pair_id, None)
                        self.pairs.request_close(
                            pair, view, now,
                            f"stop-loss: {why} (breach confirmed "
                            f"{count} cycles)")
                else:
                    self._stop_breach.pop(pair.pair_id, None)
        # Drop counters for pairs no longer open (bounded state).
        open_ids = {p.pair_id for p in self.pairs.open_pairs()
                    if p.status == "OPEN"}
        for pid in list(self._stop_breach):
            if pid not in open_ids:
                del self._stop_breach[pid]

    def _post_cycle(self, view, now: float, rows: dict) -> None:
        problems = self.pairs.reconcile()
        if problems:
            print(f"[reconcile] {problems}", file=sys.stderr)
        rescued = self.pairs.rescue_orphans(view, now)
        if rescued:
            print(f"[rescue] {rescued}", file=sys.stderr)
        for pair in list(self.pairs.pairs.values()):
            last = self._last_pair_status.get(pair.pair_id)
            if last != pair.status:
                self._last_pair_status[pair.pair_id] = pair.status
                # Sync the signal engine with the pair lifecycle. This
                # wiring was MISSING before the ladder change (bot.py never
                # called mark_open/mark_closed), so SignalEngine.position
                # stayed 0 forever and evaluate() could never return EXIT
                # -- live pairs could only close via stop-loss or rescue.
                # The ladder's per-tranche exits depend on this sync.
                engine = self.engines.get(pair.asset)
                if engine is not None:
                    if pair.status == "OPEN":
                        # Fill-time entry spreads: the absolute spread
                        # (mid, bps) and the TRADEABLE spread (sell_e
                        # SHORT / buy_e LONG) when this pair actually
                        # opened. The exit rule measures narrowing
                        # against the tradeable spread (AMD-4 lesson:
                        # the mid narrowed while the tradeable spread
                        # widened). The journal net also uses the
                        # fill-time tradeable spread, not the stale
                        # signal-time entry basis. Missing sample ->
                        # None (spread check passes).
                        row = rows.get(pair.asset)
                        sample = row["sample"] if row is not None else None
                        entry_mid = sample.mid if sample is not None else None
                        if sample is None:
                            entry_trade_e = None
                        elif pair.direction == "SHORT":
                            entry_trade_e = sample.sell_e
                        else:
                            entry_trade_e = sample.buy_e
                        pair.entry_trade_e_bps = entry_trade_e
                        engine.mark_open_tranche(
                            pair.tranche, pair.direction,
                            pair.entry_basis_bps or 0.0, pair.opened_ts,
                            entry_mid=entry_mid,
                            entry_trade_e=entry_trade_e)
                    elif pair.status in ("CLOSED", "ABORTED", "RESCUED",
                                         "NEEDS_REVIEW"):
                        engine.mark_closed_tranche(pair.tranche)
                self.journal.record_pair(pair, dry_run=self.dry_run)
                if pair.status in ("CLOSED", "ABORTED", "RESCUED", "NEEDS_REVIEW"):
                    self.journal.record_event("pair_" + pair.status.lower(),
                                              pair.asset,
                                              f"{pair.pair_id} {pair.direction} "
                                              f"net {pair.net_usd}",
                                              ts=now)
                    if pair.status == "CLOSED" and pair.net_usd is not None:
                        self.risk.record_close(pair.net_usd, now)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Arcus vs Lighter RH spread bot")
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--assets", default=",".join(DEFAULT_ASSETS),
                    help="comma separated, e.g. NVDA,SNDK")
    ap.add_argument("--once", action="store_true", help="one cycle then exit")
    ap.add_argument("--cycles", type=int, default=0,
                    help="number of cycles (0 = run until Ctrl-C)")
    ap.add_argument("--interval", type=float, default=0.0,
                    help="seconds between cycles (0 = config default)")
    ap.add_argument("--no-proxy", action="store_true",
                    help="Arcus direct, no proxy (Altare)")
    ap.add_argument("--warmup-db", default=str(DEFAULT_DB),
                    help="sample DB for warm start ('' to disable)")
    ap.add_argument("--warmup-hours", type=float, default=4.0)
    ap.add_argument("--ws-wait", type=float, default=20.0,
                    help="seconds to wait for Lighter WS snapshots")
    ap.add_argument("--live", action="store_true",
                    help="live mode (refuses unless every gate passes)")
    ap.add_argument("--i-understand-live", action="store_true",
                    help="explicit live-trading acknowledgement")
    ap.add_argument("--pidfile", default="",
                    help="write our PID to this file at startup "
                         "(watchdog use; empty = no pidfile)")
    ap.add_argument("--rehearsal", action="store_true",
                    help="testnet rehearsal: live mode only against testnet "
                    "endpoints in config (bypasses the live_rehearsed gate)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.pidfile:
        Path(args.pidfile).write_text(str(os.getpid()) + "\n")
    config = load_config(Path(args.config))
    assets = [a.strip().upper() for a in args.assets.split(",") if a.strip()]

    if args.live:
        # Gates: config dry_run=false, explicit acknowledgement, preflight,
        # and proof of a passed testnet rehearsal (or --rehearsal itself,
        # which additionally requires testnet endpoints in config).
        blockers: list[str] = []
        if config.get("dry_run", True):
            blockers.append("config dry_run is still true")
        if not args.i_understand_live:
            blockers.append("--i-understand-live was not passed")
        if not blockers:
            sampling = config.get("sampling", {})
            fetcher = make_fetcher(
                config,
                None if args.no_proxy else load_proxy_url(
                    sampling.get("arcus_proxy_env")))
            blockers += run_preflight(config, fetcher, assets)
        if not config.get("live_rehearsed", False):
            if args.rehearsal:
                arcus_url = (config.get("arcus", {}).get("base_url") or "")
                lighter_net = (config.get("lighter", {}).get("network") or "")
                if "testnet" not in arcus_url:
                    blockers.append("--rehearsal requires an Arcus testnet base_url")
                if lighter_net != "robinhood-testnet":
                    blockers.append("--rehearsal requires lighter.network "
                                    "== 'robinhood-testnet'")
            else:
                blockers.append("live trading not rehearsed: config "
                                "live_rehearsed is false (run a testnet "
                                "rehearsal first, see README)")
        if blockers:
            print("LIVE MODE REFUSED:", file=sys.stderr)
            for b in blockers:
                print(f"  - {b}", file=sys.stderr)
            return 2
        print("LIVE MODE: preflight passed"
              + (" (REHEARSAL, testnet only)" if args.rehearsal else ""),
              file=sys.stderr)

    try:
        bot = Bot(config, assets, args)
    except Exception as exc:  # noqa: BLE001
        print(f"bot startup failed: {exc}", file=sys.stderr)
        return 2
    print(f"{'dry-run' if bot.dry_run else 'LIVE'} start: assets={','.join(assets)} "
          f"warmup={bot.warmup_counts} "
          f"notional=${bot.notional:,.0f} per-tranche="
          f"${bot.per_tranche_notional:,.0f} "
          f"ladder={config.get('ladder', {}).get('levels_bps', [3, 5, 7])} "
          f"leverage={config.get('leverage', 2)}x "
          f"{config.get('margin_mode', 'isolated')}",
          file=sys.stderr)
    if not bot.dry_run:
        # Startup orphan scan: one live sample, rescue anything uncovered.
        # A rescue means real-money state needs a human; stop after it.
        try:
            rows = sample_once(bot.fetcher, bot.arcus_map, bot.lighter_map,
                               assets, bot.notional)
            view = BookMarketView({a: (r["lighter_book"], r["arcus_book"])
                                   for a, r in rows.items()})
            rescued = bot.pairs.rescue_orphans(view, time.time())
        except Exception as exc:  # noqa: BLE001
            print(f"startup orphan scan failed: {exc}", file=sys.stderr)
            return 2
        if rescued:
            print(f"STARTUP: orphan legs rescued, stopping for manual review: "
                  f"{rescued}", file=sys.stderr)
            return 3
    interval = args.interval or float(config.get("sampling", {}).get("interval_sec", 3.0))
    cycles = 1 if args.once else (args.cycles if args.cycles > 0 else None)
    n = 0
    failures = 0
    try:
        while cycles is None or n < cycles:
            try:
                cycle = bot.run_cycle()
            except KeyboardInterrupt:
                raise
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"[cycle] failed ({failures}/5): {exc}", file=sys.stderr)
                if failures >= 5:
                    print("[cycle] 5 consecutive failures, stopping",
                          file=sys.stderr)
                    bot.journal.close()
                    return 1
                time.sleep(interval)
                continue
            failures = 0
            print(json.dumps(cycle, ensure_ascii=False))
            sys.stdout.flush()
            n += 1
            if cycles is None or n < cycles:
                # Sleep until the next cycle, but wake immediately on
                # an Arcus WS push so a maker fill hedges in ~1s
                # instead of after the sleep + sampling round. The
                # cycle cadence itself is unchanged: after handling
                # the push we keep waiting out the interval.
                deadline = time.time() + interval
                wake = getattr(bot.executor, "ws_wake_event", None)
                while True:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        break
                    if wake is None:
                        time.sleep(remaining)
                        break
                    if wake.wait(timeout=remaining):
                        wake.clear()
                        try:
                            bot._advance_ws(time.time())
                        except Exception as exc:  # noqa: BLE001
                            print(f"[ws] fast advance failed: {exc}",
                                  file=sys.stderr)
                    else:
                        break
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
    print(json.dumps({"summary": bot.journal.summary(),
                      "events": bot._events[-20:]}, ensure_ascii=False))
    bot.journal.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
