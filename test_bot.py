"""Unit tests for the spread bot (stdlib unittest, no network, no keys).

Run: python3 test_bot.py
Covers: VWAP depth rules, sample construction, rolling-window readiness,
signal thresholds with cost deducted, risk limits, the pair-009 hedge-size
rule (zero actual position -> abort, partial -> hedge only actual), orphan
rescue, live-mode refusal, the key-file permission gate, the LiveExecutor
venue flow against in-memory fake clients (maker fill -> hedge, silent
vanish -> UNKNOWN, below-minimum reject, open -> close settles P&L),
fee-driven thresholds (Standard / Plus / Arcus testnet), and the
testnet-rehearsal gate refusing a mainnet config.
"""
import asyncio
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basis import Book, Level, RollingWindow, Sample, sample_from_books, vwap
from bot import Bot
from execution import (BUY, SELL, DryRunExecutor, LiveExecutor, Pair,
                       PairManager, BookMarketView, SampleMarketView)
from keys import KeyError_, load_hex_key
from risk import RiskConfig, RiskManager, in_market_open_guard
from strategy import Signal, SignalEngine, StrategyConfig

T0 = 1765480000.0  # fixed base timestamp for deterministic tests


def book(venue, symbol, bid, ask, size=100.0):
    return Book(venue=venue, symbol=symbol,
                bids=[Level(bid, size)], asks=[Level(ask, size)])


def sample(ts, mid=5.0, sell_e=4.0, buy_e=6.0, asset="NVDA",
           e_mid=100.0, a_mid=100.0, e_spread=1.0, a_spread=1.0):
    return Sample(ts=ts, asset=asset, mid=mid, sell_e=sell_e, buy_e=buy_e,
                  e_spread=e_spread, a_spread=a_spread, notional=500.0,
                  e_mid=e_mid, a_mid=a_mid)


def warm_engine(asset="NVDA", mid=5.0, n=200, step=60.0, **kw):
    """Engine with a ready 4h window (all mids equal, so mean == mid)."""
    eng = SignalEngine(asset, StrategyConfig(**kw))
    for i in range(n):
        s = sample(T0 + i * step, mid=mid, sell_e=mid - 1, buy_e=mid + 1)
        eng.window.add(s.ts, s.mid)
        eng.one_min.add(s.ts, s.mid)
    return eng


class TestVwap(unittest.TestCase):
    def test_full_fill(self):
        levels = [Level(100.0, 2.0), Level(101.0, 2.0)]
        self.assertAlmostEqual(vwap(levels, 3.0), (200.0 + 101.0) / 3.0)

    def test_insufficient_depth_returns_none(self):
        self.assertIsNone(vwap([Level(100.0, 1.0)], 2.0))
        self.assertIsNone(vwap([], 1.0))
        self.assertIsNone(vwap([Level(100.0, 1.0)], 0.0))

    def test_sample_needs_depth_both_sides(self):
        thin = Book("lighter_rh", "NVDA", [Level(100.0, 0.001)],
                    [Level(100.1, 0.001)])
        fat = book("arcus", "NVDA", 99.9, 100.0)
        self.assertIsNone(sample_from_books("NVDA", thin, fat, 500.0, ts=T0))
        ok = sample_from_books("NVDA", book("lighter_rh", "NVDA", 100.0, 100.1),
                               fat, 500.0, ts=T0)
        self.assertIsNotNone(ok)
        self.assertAlmostEqual(ok.mid, (100.05 - 99.95) / 100.0 * 10_000)


class TestWindow(unittest.TestCase):
    def test_ready_after_30_min_coverage(self):
        w = RollingWindow(4.0)
        w.add(T0, 5.0)
        w.add(T0 + 29 * 60, 5.0)
        self.assertFalse(w.ready)
        w.add(T0 + 31 * 60, 5.0)
        self.assertTrue(w.ready)
        self.assertAlmostEqual(w.mean, 5.0)

    def test_mean_excludes_future(self):
        w = RollingWindow(4.0)
        for i in range(10):
            w.add(T0 + i * 60, 1.0)
        self.assertAlmostEqual(w.mean, 1.0)


class TestSignal(unittest.TestCase):
    def test_no_signal_below_maker_threshold(self):
        # Maker threshold = target 2.0 + adverse 1.0 = 3.0. A 2.5 bps
        # deviation clears the raw target but NOT the threshold with cost.
        eng = warm_engine(mid=5.0)
        s = sample(T0 + 300 * 60, mid=7.5, sell_e=7.5, buy_e=7.5)
        # 1-min mean is still 5.0 (old samples); force it up by feeding
        # recent high samples first.
        for i in range(6):
            t = sample(T0 + 300 * 60 + i * 5, mid=7.5, sell_e=7.5, buy_e=7.5)
            eng.window.add(t.ts, t.mid)
            eng.one_min.add(t.ts, t.mid)
        sig = eng.evaluate(s)
        self.assertEqual(sig.direction, "NONE")
        self.assertIn("below maker threshold", sig.reason)

    def test_short_signal_when_deviation_clears_threshold(self):
        eng = warm_engine(mid=5.0)
        for i in range(6):
            t = sample(T0 + 300 * 60 + i * 5, mid=9.0, sell_e=9.0, buy_e=9.0)
            eng.window.add(t.ts, t.mid)
            eng.one_min.add(t.ts, t.mid)
        s = sample(T0 + 300 * 60 + 10, mid=9.0, sell_e=9.0, buy_e=9.0)
        sig = eng.evaluate(s)
        self.assertEqual(sig.direction, "SHORT")
        self.assertEqual(sig.route, "maker")

    def _feed(self, eng, mid):
        for i in range(6):
            t = sample(T0 + 300 * 60 + i * 5, mid=mid, sell_e=mid,
                       buy_e=mid)
            eng.window.add(t.ts, t.mid)
            eng.one_min.add(t.ts, t.mid)
        return sample(T0 + 300 * 60 + 10, mid=mid, sell_e=mid, buy_e=mid)

    def test_long_signal_when_deviation_clears_threshold(self):
        # Default (short_only off, bot #1): LONG entries still fire.
        eng = warm_engine(mid=5.0)
        sig = eng.evaluate(self._feed(eng, 1.0))
        self.assertEqual(sig.direction, "LONG")
        self.assertEqual(sig.route, "maker")

    def test_short_only_skips_long_entry(self):
        eng = warm_engine(mid=5.0, short_only=True)
        sig = eng.evaluate(self._feed(eng, 1.0))
        self.assertEqual(sig.direction, "NONE")
        self.assertIn("short-only", sig.reason)

    def test_short_only_still_opens_short(self):
        eng = warm_engine(mid=5.0, short_only=True)
        sig = eng.evaluate(self._feed(eng, 9.0))
        self.assertEqual(sig.direction, "SHORT")
        self.assertEqual(sig.route, "maker")

    def test_one_min_gate_blocks_single_tick_spikes(self):
        eng = warm_engine(mid=5.0)
        # Only one recent sample: the 1-min mean is not trustworthy yet.
        eng.one_min.items.clear()
        eng.one_min.add(T0 + 300 * 60, 12.0)
        s = sample(T0 + 300 * 60 + 1, mid=12.0, sell_e=12.0, buy_e=12.0)
        sig = eng.evaluate(s)
        self.assertEqual(sig.direction, "NONE")

    def test_exit_when_basis_returns_to_mean(self):
        eng = warm_engine(mid=5.0)
        eng.mark_open("SHORT", 9.0, T0 + 300 * 60)
        # Price exits need 3 confirming cycles (2026-12-14 glitch
        # guard); the first two ticks must NOT exit.
        for i in range(3):
            s = sample(T0 + 300 * 60 + 10 + i * 4, mid=5.0, sell_e=4.0,
                       buy_e=5.0)
            sig = eng.evaluate(s)
            self.assertEqual(sig.direction, "EXIT" if i == 2 else "NONE")

    def test_window_not_ready_blocks_signals(self):
        eng = SignalEngine("NVDA")
        sig = eng.evaluate(sample(T0, mid=50.0, sell_e=50.0, buy_e=50.0))
        self.assertEqual(sig.direction, "NONE")
        self.assertIn("not ready", sig.reason)


class TestRisk(unittest.TestCase):
    def test_max_open_assets(self):
        r = RiskManager(RiskConfig(max_open_assets=1))
        ok, _ = r.can_open(asset="NVDA", now=T0, open_assets=1,
                           pairs_for_asset=0, notional_usd=20.0)
        self.assertFalse(ok)

    def test_per_asset_tranche_cap(self):
        # Ladder: up to 3 tranches per asset.
        r = RiskManager(RiskConfig(max_pairs_per_symbol=3))
        ok, _ = r.can_open(asset="NVDA", now=T0, open_assets=0,
                           pairs_for_asset=2, notional_usd=20.0)
        self.assertTrue(ok)
        ok, reason = r.can_open(asset="NVDA", now=T0, open_assets=0,
                                pairs_for_asset=3, notional_usd=20.0)
        self.assertFalse(ok)
        self.assertIn("already has 3", reason)

    def test_total_loss_halts(self):
        r = RiskManager(RiskConfig(max_loss_usd=10.0))
        r.record_close(-6.0, T0)
        r.record_close(-5.0, T0 + 10)
        ok, reason = r.can_open(asset="NVDA", now=T0 + 20, open_assets=0,
                                pairs_for_asset=0, notional_usd=20.0)
        self.assertFalse(ok)
        self.assertIn("loss cap", reason)

    def test_consecutive_losses_pause(self):
        r = RiskManager(RiskConfig(consecutive_losses_pause=2,
                                   pause_after_loss_sec=3600))
        r.record_close(-1.0, T0)
        r.record_close(-1.0, T0 + 10)
        ok, _ = r.can_open(asset="NVDA", now=T0 + 20, open_assets=0,
                           pairs_for_asset=0, notional_usd=20.0)
        self.assertFalse(ok)
        ok, _ = r.can_open(asset="NVDA", now=T0 + 4000, open_assets=0,
                           pairs_for_asset=0, notional_usd=20.0)
        self.assertTrue(ok)

    def test_pair_stop_loss(self):
        r = RiskManager(RiskConfig(max_loss_per_pair_usd=2.0))
        breached, _ = r.check_pair_loss(-2.5)
        self.assertTrue(breached)
        breached, _ = r.check_pair_loss(-1.0)
        self.assertFalse(breached)

    def test_market_open_guard(self):
        # 2026-12-11 22:30 CST == 09:30 EST (regular open).
        from datetime import datetime
        from zoneinfo import ZoneInfo
        open_ts = datetime(2026, 12, 11, 22, 30,
                           tzinfo=ZoneInfo("Asia/Shanghai")).timestamp()
        self.assertTrue(in_market_open_guard(open_ts, 5))
        self.assertTrue(in_market_open_guard(open_ts + 4 * 60, 5))
        self.assertFalse(in_market_open_guard(open_ts + 6 * 60, 5))
        midday = datetime(2026, 12, 11, 20, 0,
                          tzinfo=ZoneInfo("Asia/Shanghai")).timestamp()
        self.assertFalse(in_market_open_guard(midday, 5))


def exec_cfg(**over):
    cfg = {
        "per_leg_notional_usd": 20.0,
        "maker_window_sec": 300,
        "maker_reprice_sec": 60,
        "max_maker_reprices": 3,
        "taker_slippage_bps": 2.0,
        "fees": {"arcus_taker": 2.25, "lighter_taker": 0.0},
    }
    cfg.update(over)
    return cfg


def live_view(asset="NVDA", mid=100.0, spread=0.1):
    """Books with a 0.1 spread around `mid` on both venues, deep size."""
    lb = book("lighter_rh", asset, mid - spread / 2, mid + spread / 2, 1000.0)
    ab = book("arcus", asset, mid - spread / 2, mid + spread / 2, 1000.0)
    return BookMarketView({asset: (lb, ab)})


class TestPairManager(unittest.TestCase):
    def test_maker_fill_then_hedge_full_qty(self):
        ex = DryRunExecutor()
        pm = PairManager(ex, exec_cfg())
        view = live_view()
        pair = pm.open_pair("NVDA", "SHORT", "maker", view, T0, 6.0)
        self.assertIsNotNone(pair)
        self.assertEqual(pair.status, "OPENING_MAKER")
        # No fill yet: the buy limit rests at the best bid (99.95) and the
        # best ask is 100.05 -- nobody crosses us.
        pm.on_tick(view, T0 + 1, lambda p: False)
        self.assertEqual(pair.status, "OPENING_MAKER")
        # The ask drops to our bid: the maker buy fills.
        crossed = BookMarketView({"NVDA": (
            book("lighter_rh", "NVDA", 99.90, 100.00, 1000.0),
            book("arcus", "NVDA", 99.90, 99.95, 1000.0))})
        pm.on_tick(crossed, T0 + 2, lambda p: False)
        self.assertEqual(pair.status, "OPEN")
        self.assertIn("lighter_rh", pair.legs)
        self.assertIn("arcus", pair.legs)
        self.assertAlmostEqual(pair.legs["arcus"]["qty"], pair.qty)
        self.assertAlmostEqual(pair.legs["lighter_rh"]["qty"], pair.qty)

    # --- 2026-12-13 package 1: aggressive maker pricing (fill speed) ---

    def test_maker_buy_placed_aggressive_inside_spread(self):
        # Wide Arcus spread (20 bps): bid 100.00 / ask 100.20. The maker
        # BUY must be placed at min(ask*(1-a), bid*(1+a)) = 100.0075 --
        # 0.75 bps above the passive bid, inside the spread, still ALO.
        ex = DryRunExecutor()
        pm = PairManager(ex, exec_cfg(maker_aggress_bps=0.75))
        view = BookMarketView({"NVDA": (
            book("lighter_rh", "NVDA", 100.00, 100.20, 1000.0),
            book("arcus", "NVDA", 100.00, 100.20, 1000.0))})
        pair = pm.open_pair("NVDA", "SHORT", "maker", view, T0, 6.0)
        self.assertIsNotNone(pair)
        order = ex.orders[pair.maker_order_id]
        self.assertAlmostEqual(order.price, 100.0075, places=4)
        self.assertGreater(order.price, 100.00)  # better than passive
        self.assertLess(order.price, 100.20)     # never crosses
        self.assertEqual(order.tif, "ALO")

    def test_maker_sell_placed_aggressive_inside_spread(self):
        # Exit side: a LONG pair's Arcus leg is a short; closing it is a
        # maker BUY. Fill the LONG first, then check the exit maker.
        ex = DryRunExecutor()
        pm = PairManager(ex, exec_cfg(maker_aggress_bps=0.75))
        view = BookMarketView({"NVDA": (
            book("lighter_rh", "NVDA", 100.00, 100.20, 1000.0),
            book("arcus", "NVDA", 100.00, 100.20, 1000.0))})
        pair = pm.open_pair("NVDA", "LONG", "maker", view, T0, 6.0)
        # Maker SELL limit is 100.1925; a bid of 100.25 fills it.
        crossed = BookMarketView({"NVDA": (
            book("lighter_rh", "NVDA", 100.25, 100.35, 1000.0),
            book("arcus", "NVDA", 100.25, 100.35, 1000.0))})
        pm.on_tick(crossed, T0 + 2, lambda p: False)
        self.assertEqual(pair.status, "OPEN")
        # Exit maker BUY on the 20 bps spread: 100.0075, inside it.
        pm.request_close(pair, view, T0 + 10, "test exit")
        self.assertEqual(pair.status, "CLOSING_MAKER")
        order = ex.orders[pair.maker_order_id]
        self.assertAlmostEqual(order.price, 100.0075, places=4)
        self.assertGreater(order.price, 100.00)
        self.assertLess(order.price, 100.20)
        self.assertEqual(order.tif, "ALO")

    def test_maker_price_falls_back_to_touch_on_narrow_spread(self):
        # Spread (0.5 bp) is narrower than the 0.75 bp offset: the
        # aggressive price would cross, so fall back to the passive
        # touch (bid 100.00) rather than crossing.
        ex = DryRunExecutor()
        pm = PairManager(ex, exec_cfg(maker_aggress_bps=0.75))
        view = BookMarketView({"NVDA": (
            book("lighter_rh", "NVDA", 100.00, 100.005, 1000.0),
            book("arcus", "NVDA", 100.00, 100.005, 1000.0))})
        pair = pm.open_pair("NVDA", "SHORT", "maker", view, T0, 6.0)
        order = ex.orders[pair.maker_order_id]
        self.assertAlmostEqual(order.price, 100.00, places=4)
        self.assertEqual(order.tif, "ALO")

    def test_hedge_aborts_when_maker_position_is_zero(self):
        # Pair 009 lesson, direct test of _hedge: the maker leg never
        # filled, so the actual Arcus position is zero -- no hedge is sent.
        ex = DryRunExecutor()
        pm = PairManager(ex, exec_cfg())
        view = live_view()
        pair = pm.open_pair("NVDA", "SHORT", "maker", view, T0, 6.0)
        self.assertEqual(ex.get_position("arcus", "NVDA").qty, 0.0)
        result = pm._hedge(pair, view, T0 + 1)
        self.assertEqual(result.status, "ABORTED")
        self.assertEqual(ex.get_position("lighter_rh", "NVDA").qty, 0.0)

    def test_hedge_only_actual_qty_on_partial_fill(self):
        ex = DryRunExecutor()
        pm = PairManager(ex, exec_cfg())
        view = live_view()
        pair = pm.open_pair("NVDA", "SHORT", "maker", view, T0, 6.0)
        # Simulate a partial maker fill: only 40% of the intended qty is
        # actually long on Arcus.
        ex._apply_fill("arcus", "NVDA", BUY, pair.qty * 0.4, 99.95)
        result = pm._hedge(pair, view, T0 + 1)
        self.assertEqual(result.status, "OPEN")
        self.assertAlmostEqual(result.qty, pair.qty)
        self.assertAlmostEqual(
            ex.get_position("lighter_rh", "NVDA").qty, -pair.qty)

    def test_maker_window_expiry_aborts_without_chase(self):
        ex = DryRunExecutor()
        pm = PairManager(ex, exec_cfg())
        view = live_view()
        pair = pm.open_pair("NVDA", "SHORT", "maker", view, T0, 6.0)
        # 301 seconds later, still resting, signal no longer clears taker.
        pm.on_tick(view, T0 + 301, lambda p: False)
        self.assertEqual(pair.status, "ABORTED")
        self.assertEqual(ex.get_position("arcus", "NVDA").qty, 0.0)
        self.assertEqual(ex.get_position("lighter_rh", "NVDA").qty, 0.0)

    def test_orphan_rescue_closes_leg_and_halts(self):
        ex = DryRunExecutor()
        risk = RiskManager()
        pm = PairManager(ex, exec_cfg(), risk=risk)
        view = live_view()
        ex._apply_fill("lighter_rh", "NVDA", SELL, 0.5, 100.0)
        rescued = pm.rescue_orphans(view, T0)
        self.assertEqual(len(rescued), 1)
        self.assertAlmostEqual(ex.get_position("lighter_rh", "NVDA").qty, 0.0)
        self.assertTrue(risk.state.halted)

    def test_reconcile_flags_mismatch(self):
        ex = DryRunExecutor()
        risk = RiskManager()
        pm = PairManager(ex, exec_cfg(), risk=risk)
        view = live_view()
        pair = pm.open_pair("NVDA", "SHORT", "maker", view, T0, 6.0)
        # Force the pair OPEN with legs, then tamper with the real position.
        ex._apply_fill("arcus", "NVDA", BUY, pair.qty, 99.95)
        ex._apply_fill("lighter_rh", "NVDA", SELL, pair.qty, 100.0)
        pair.legs["arcus"] = {"side": BUY, "qty": pair.qty, "avg_price": 99.95}
        pair.legs["lighter_rh"] = {"side": SELL, "qty": pair.qty,
                                   "avg_price": 100.0}
        pair.status = "OPEN"
        self.assertEqual(pm.reconcile(), [])
        ex._apply_fill("arcus", "NVDA", SELL, pair.qty * 0.5, 100.0)
        problems = pm.reconcile()
        self.assertEqual(len(problems), 1)
        self.assertTrue(risk.state.halted)


class TestCloseCycle(unittest.TestCase):
    def test_open_then_close_settles_pnl(self):
        ex = DryRunExecutor()
        pm = PairManager(ex, exec_cfg())
        view = live_view(mid=100.0)
        pair = pm.open_pair("NVDA", "SHORT", "maker", view, T0, 6.0)
        crossed = BookMarketView({"NVDA": (
            book("lighter_rh", "NVDA", 99.90, 100.00, 1000.0),
            book("arcus", "NVDA", 99.90, 99.95, 1000.0))})
        pm.on_tick(crossed, T0 + 2, lambda p: False)
        self.assertEqual(pair.status, "OPEN")
        # Exit: Arcus maker sell at the touch (best ask). The exit maker
        # fills when the best bid reaches it.
        pm.request_close(pair, crossed, T0 + 10, "test exit")
        self.assertEqual(pair.status, "CLOSING_MAKER")
        exit_view = BookMarketView({"NVDA": (
            book("lighter_rh", "NVDA", 100.05, 100.15, 1000.0),
            book("arcus", "NVDA", 100.05, 100.15, 1000.0))})
        pm.on_tick(exit_view, T0 + 11, lambda p: False)
        self.assertEqual(pair.status, "CLOSED")
        self.assertIsNotNone(pair.net_usd)
        self.assertIsNotNone(pair.net_bps)
        self.assertAlmostEqual(ex.get_position("arcus", "NVDA").qty, 0.0)
        self.assertAlmostEqual(ex.get_position("lighter_rh", "NVDA").qty, 0.0)

    def test_settle_uses_fill_time_trade_spread_amd4(self):
        # AMD-4 (2026-12-14): SHORT, signal entry basis 11.61, but the
        # fill-time tradeable spread was 10.05 (fill-time sample
        # sell_e at 22:54:13; the actually-locked spread from fills
        # was 10.36). Exit legs: Arcus 422.57 / Lighter 423.24, so the
        # exit basis is 15.84. The journal net must use the fill-time
        # spread: about -5.79 bps (~-0.058 USD), NOT the signal-based
        # -4.23 bps (-0.042 USD) the old code recorded.
        from execution import Pair
        ex = DryRunExecutor()
        pm = PairManager(ex, exec_cfg())
        pair = Pair(pair_id="AMD-4", asset="AMD", direction="SHORT",
                    route="maker", qty=0.2353827, entry_basis_bps=11.61,
                    entry_trade_e_bps=10.05, opened_ts=T0, status="OPEN")
        pair.legs["arcus"] = {"side": SELL, "qty": 0.2353827,
                              "avg_price": 422.57}
        pair.legs["lighter_rh"] = {"side": BUY, "qty": 0.2353827,
                                   "avg_price": 423.24}
        pm._settle(pair, T0 + 100)
        self.assertEqual(pair.status, "CLOSED")
        self.assertAlmostEqual(pair.net_bps, -5.79, places=1)
        self.assertAlmostEqual(pair.net_usd, -0.058, places=2)
        # Proves the signal-time basis was NOT used: that would give
        # -4.23 bps / -0.042 USD.
        self.assertLess(pair.net_bps, -5.0)

    def test_settle_falls_back_to_signal_basis_without_trade_spread(self):
        # Legacy pairs with no entry_trade_e_bps: the net falls back
        # to the signal-time entry_basis_bps (11.61 -> -4.23 bps).
        from execution import Pair
        ex = DryRunExecutor()
        pm = PairManager(ex, exec_cfg())
        pair = Pair(pair_id="AMD-4", asset="AMD", direction="SHORT",
                    route="maker", qty=0.2353827, entry_basis_bps=11.61,
                    opened_ts=T0, status="OPEN")
        pair.legs["arcus"] = {"side": SELL, "qty": 0.2353827,
                              "avg_price": 422.57}
        pair.legs["lighter_rh"] = {"side": BUY, "qty": 0.2353827,
                                   "avg_price": 423.24}
        pm._settle(pair, T0 + 100)
        self.assertEqual(pair.status, "CLOSED")
        self.assertAlmostEqual(pair.net_bps, -4.23, places=1)
        self.assertAlmostEqual(pair.net_usd, -0.042, places=2)


class TestKeysAndLiveGate(unittest.TestCase):
    def test_key_file_must_be_0600(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "k.key"
            p.write_text("ab" * 32)
            os.chmod(p, 0o644)
            with self.assertRaises(KeyError_) as ctx:
                load_hex_key(path=str(p), env_var=None, label="test")
            self.assertIn("0600", str(ctx.exception))
            # The value itself must never appear in the message.
            self.assertNotIn("ab" * 32, str(ctx.exception))
            os.chmod(p, 0o600)
            self.assertEqual(load_hex_key(path=str(p), env_var=None,
                                          label="test"), "ab" * 32)

    def test_live_refuses_without_keys(self):
        blockers = LiveExecutor({"dry_run": True}).ensure_live_ready()
        self.assertTrue(any("dry_run" in b for b in blockers))
        blockers = LiveExecutor({
            "dry_run": False,
            "arcus": {"address": "0xabc", "key_path": "/nonexistent/k"},
            "lighter": {"account_index": 55742, "api_key_index": 0,
                        "key_path": "/nonexistent/k2"},
        }).ensure_live_ready()
        self.assertEqual(blockers, [])


class FakeArcus:
    """In-memory Arcus stand-in: open orders + positions, fills driven by
    the test. Position rows match the shape ArcusLiveClient returns."""

    def __init__(self):
        self.pos = {}      # symbol -> (signed qty, avg price)
        self.open = []     # open order dicts
        self._seq = 0
        self.calls = []

    def _row(self, symbol):
        q, avg = self.pos.get(symbol, (0.0, None))
        if abs(q) < 1e-12:
            return []
        return [{"side": "LONG" if q > 0 else "SHORT", "qty": abs(q),
                 "entry_price": avg, "mark_price": 100.0, "market": symbol}]

    def get_positions(self, symbol):
        return self._row(symbol)

    def get_open_orders(self, symbol):
        return [dict(o) for o in self.open if o["symbol"] == symbol]

    def place_maker(self, symbol, side, qty, price):
        self._seq += 1
        oid = f"arc-{self._seq}"
        self.open.append({"order_id": oid, "client_id": f"arb-{symbol}-{self._seq}",
                          "symbol": symbol, "side": side, "qty": qty,
                          "price": price})
        self.calls.append(("maker", symbol, side, qty, price))
        return {"status": "ACCEPTED", "order_id": oid,
                "client_id": f"arb-{symbol}-{self._seq}", "raw": {}}

    def fill_order(self, order_id, price):
        """Test driver: move a resting order to filled at `price`."""
        for o in list(self.open):
            if o["order_id"] == order_id:
                self.open.remove(o)
                q, avg = self.pos.get(o["symbol"], (0.0, None))
                dq = o["qty"] if o["side"] == "BUY" else -o["qty"]
                nq = q + dq
                if abs(nq) < 1e-12:
                    self.pos[o["symbol"]] = (0.0, None)
                elif q == 0 or (q > 0) == (dq > 0):
                    tot = abs(q) + o["qty"]
                    navg = ((abs(q) * (avg or price) + o["qty"] * price)
                            / tot) if tot else price
                    self.pos[o["symbol"]] = (nq, navg)
                else:
                    self.pos[o["symbol"]] = (nq, avg)
                return True
        return False

    def cancel_order(self, symbol, order_id):
        self.open = [o for o in self.open if o["order_id"] != order_id]
        return True

    def place_market(self, symbol, side, qty, reduce_only=True):
        self.calls.append(("market", symbol, side, qty, reduce_only))
        q, avg = self.pos.get(symbol, (0.0, None))
        dq = qty if side == "BUY" else -qty
        nq = q + dq
        self.pos[symbol] = ((0.0, None) if abs(nq) < 1e-12
                            else (nq, avg if q != 0 else 100.0))
        return {"status": "FILLED", "order_id": f"arc-mkt-{self._seq}",
                "filled_qty": qty, "avg_price": 100.0, "raw": {}}


class FakeLighter:
    """In-memory Lighter stand-in: IOC market orders fill immediately;
    fills are recorded per client_order_index so get_order_fill_avg works."""

    def __init__(self):
        self.pos = {}      # symbol -> signed qty
        self.avg = {}      # symbol -> avg entry price
        self.fills = {}    # client_order_index -> fill price
        self._idx = 0
        self.calls = []

    def start(self):
        pass

    def stop(self):
        pass

    def next_client_order_index(self):
        self._idx += 1
        return self._idx

    def place_market(self, symbol, side, qty, worst_price, reduce_only=False,
                     client_order_index=None):
        self.calls.append(("market", symbol, side, qty, worst_price,
                           reduce_only))
        cur = self.pos.get(symbol, 0.0)
        self.pos[symbol] = cur + (qty if side == "BUY" else -qty)
        if symbol not in self.avg:
            self.avg[symbol] = 100.0
        if client_order_index is not None:
            self.fills[client_order_index] = worst_price
        return {"tx_hash": "0xfake"}

    def get_order_fill_avg(self, client_order_index):
        return self.fills.get(client_order_index)

    def get_positions(self, symbol=None):
        rows = []
        for s, q in self.pos.items():
            if abs(q) < 1e-12:
                continue
            rows.append({"market_id": 15, "symbol": s, "qty": q,
                         "avg_entry_price": self.avg.get(s, 100.0),
                         "unrealized_pnl": 0.0})
        return rows

    def get_open_orders(self, symbol=None):
        return []


ARCUS_MAP = {"NVDA": {"symbol": "NVDA-USD", "tick_size": "0.01",
                      "step_size": "0.0001", "min_order_notional": "5",
                      "min_order_size": "0.01"}}
LIGHTER_MAP = {"NVDA": {"market_id": 15, "supported_price_decimals": 2,
                        "supported_size_decimals": 4}}
# NOTE: the fixture uses the REAL resolve_lighter_ids key names
# (supported_*). The executor used to read "size_decimals" here and got 0,
# quantizing every Lighter hedge to 0.0 -- the 2026-12-12 smoke-test failure.
# Keep the fixture on the real naming so the tests cover the production path.


def live_executor():
    return LiveExecutor(exec_cfg(), arcus=FakeArcus(), lighter=FakeLighter(),
                        arcus_map=ARCUS_MAP, lighter_map=LIGHTER_MAP)


class TestLiveExecutor(unittest.TestCase):
    def test_maker_fill_then_hedge_full_qty(self):
        ex = live_executor()
        ex.start()
        pm = PairManager(ex, exec_cfg())
        view = live_view()
        pair = pm.open_pair("NVDA", "SHORT", "maker", view, T0, 6.0)
        self.assertIsNotNone(pair)
        self.assertEqual(pair.status, "OPENING_MAKER")
        pm.on_tick(view, T0 + 1, lambda p: False)
        self.assertEqual(pair.status, "OPENING_MAKER")
        oid = ex._arcus.open[0]["order_id"]
        self.assertTrue(ex._arcus.fill_order(oid, 99.95))
        pm.on_tick(view, T0 + 2, lambda p: False)
        self.assertEqual(pair.status, "OPEN")
        self.assertIn("lighter_rh", pair.legs)
        self.assertAlmostEqual(pair.legs["arcus"]["qty"], pair.qty)
        self.assertAlmostEqual(pair.legs["lighter_rh"]["qty"], pair.qty)
        # Maker fill priced at the limit price, not a blended position avg.
        self.assertAlmostEqual(pair.legs["arcus"]["avg_price"], 99.95)
        self.assertAlmostEqual(ex.get_position("arcus", "NVDA").qty, pair.qty)
        self.assertAlmostEqual(ex.get_position("lighter_rh", "NVDA").qty,
                               -pair.qty)
        # Regression (2026-12-12 smoke test): the Lighter hedge call must
        # carry the floored qty (0.2), not 0.0 -- the executor used to read
        # "size_decimals" from the raw map (which has supported_*) and got 0.
        hedge_calls = [c for c in ex._lighter.calls if c[0] == "market"]
        self.assertTrue(hedge_calls)
        self.assertAlmostEqual(hedge_calls[0][3], 0.2)

    def test_rescue_with_never_existing_hedge_leg_is_complete(self):
        """Regression (2026-12-12 smoke test): when the hedge was rejected
        before any fill, the RH rescue close is REJECTED 'no position to
        close' -- that leg is already flat, so the rescue is complete, not
        NEEDS_REVIEW."""
        ex = live_executor()
        ex.start()
        pm = PairManager(ex, exec_cfg())
        pair = pm.open_pair("NVDA", "SHORT", "maker", live_view(), T0, 6.0)
        oid = ex._arcus.open[0]["order_id"]
        self.assertTrue(ex._arcus.fill_order(oid, 99.95))
        # Break the hedge so the Arcus leg is orphaned with no RH position.
        def _boom(*a, **k):
            raise RuntimeError("boom")

        ex._lighter.place_market = _boom
        pm.on_tick(live_view(), T0 + 2, lambda p: False)
        self.assertEqual(pair.status, "RESCUED")
        self.assertAlmostEqual(ex.get_position("arcus", "NVDA").qty, 0.0)
        self.assertAlmostEqual(ex.get_position("lighter_rh", "NVDA").qty, 0.0)

    def test_live_hedge_aborts_when_maker_position_is_zero(self):
        ex = live_executor()
        ex.start()
        pm = PairManager(ex, exec_cfg())
        pair = pm.open_pair("NVDA", "SHORT", "maker", live_view(), T0, 6.0)
        result = pm._hedge(pair, live_view(), T0 + 1)
        self.assertEqual(result.status, "ABORTED")
        self.assertEqual(ex.get_position("lighter_rh", "NVDA").qty, 0.0)

    def test_hedge_records_executed_qty_reconciles(self):
        """Regression (2026-12-12 CRCL-1): the Lighter hedge is floored
        to the venue size step (requested ~2.2548, executed 2.254). The
        recorded leg must be the executed qty, or reconcile() halts the
        bot on quantity-step dust. CRCL is the repro case: its Arcus
        step (1e-7) is finer than its Lighter size step (3 decimals)."""
        crcl_arcus = {"CRCL": {"symbol": "CRCL-USD", "tick_size": "0.01",
                               "step_size": "0.0000001",
                               "min_order_notional": "5",
                               "min_order_size": "0.01"}}
        crcl_lighter = {"CRCL": {"market_id": 24,
                                 "supported_price_decimals": 2,
                                 "supported_size_decimals": 3}}
        ex = LiveExecutor(exec_cfg(), arcus=FakeArcus(),
                          lighter=FakeLighter(), arcus_map=crcl_arcus,
                          lighter_map=crcl_lighter)
        ex.start()
        pm = PairManager(ex, exec_cfg())
        view = BookMarketView({"CRCL": (
            book("lighter_rh", "CRCL", 44.30, 44.40, 1000.0),
            book("arcus", "CRCL", 44.30, 44.40, 1000.0))})
        pair = pm.open_pair("CRCL", "LONG", "maker", view, T0, 6.0)
        self.assertIsNotNone(pair)
        # Maker filled in full on Arcus (LONG pair -> short Arcus leg).
        # Force a fresh position sync: the executor caches reads for 1s
        # and open_pair already synced the pre-fill (zero) position.
        ex._arcus.pos["CRCL-USD"] = (-pair.qty, 44.23)
        ex.sync(force=True)
        result = pm._hedge(pair, view, T0 + 1)
        self.assertEqual(result.status, "OPEN")
        # Test config uses $20/leg: requested 20/44.35 = 0.45096..., the
        # venue executes the 3-decimal floor 0.45.
        leg_qty = result.legs["lighter_rh"]["qty"]
        self.assertAlmostEqual(leg_qty, 0.45, places=6)
        self.assertLess(leg_qty, pair.qty)  # floored, not the request
        self.assertEqual(pm.reconcile(), [])

    def test_live_maker_vanishes_without_fill_is_unknown(self):
        ex = live_executor()
        ex.start()
        risk = RiskManager()
        pm = PairManager(ex, exec_cfg(), risk=risk)
        pair = pm.open_pair("NVDA", "SHORT", "maker", live_view(), T0, 6.0)
        # Venue drops the order silently: no fill, no open order left.
        ex._arcus.open.clear()
        pm.on_tick(live_view(), T0 + 1, lambda p: False)
        self.assertEqual(pair.status, "NEEDS_REVIEW")
        self.assertTrue(risk.state.halted)
        self.assertEqual(ex.get_position("arcus", "NVDA").qty, 0.0)
        self.assertEqual(ex.get_position("lighter_rh", "NVDA").qty, 0.0)

    def test_live_below_minimum_rejected_locally(self):
        ex = live_executor()
        ex.start()
        order = ex.place_maker("arcus", "NVDA", "BUY", 0.01, 100.0, T0)
        self.assertEqual(order.status, "REJECTED")
        self.assertIn("below minimum", order.error)

    def test_live_open_then_close_settles_pnl(self):
        ex = live_executor()
        ex.start()
        pm = PairManager(ex, exec_cfg())
        view = live_view()
        pair = pm.open_pair("NVDA", "SHORT", "maker", view, T0, 6.0)
        oid = ex._arcus.open[0]["order_id"]
        ex._arcus.fill_order(oid, 99.95)
        pm.on_tick(view, T0 + 2, lambda p: False)
        self.assertEqual(pair.status, "OPEN")
        # Exit: maker sell rests, then fills at its limit price.
        pm.request_close(pair, view, T0 + 3, "test")
        self.assertEqual(pair.status, "CLOSING_MAKER")
        exit_oid = ex._arcus.open[0]["order_id"]
        ex._arcus.fill_order(exit_oid, 100.05)
        pm.on_tick(view, T0 + 4, lambda p: False)
        self.assertEqual(pair.status, "CLOSED")
        self.assertIsNotNone(pair.net_usd)
        self.assertAlmostEqual(ex.get_position("arcus", "NVDA").qty, 0.0)
        self.assertAlmostEqual(ex.get_position("lighter_rh", "NVDA").qty,
                               0.0)

    def test_thresholds_use_real_account_fees(self):
        std = StrategyConfig(arcus_taker_bps=2.25, lighter_taker_bps=0.0,
                             arcus_maker_bps=0.0)
        self.assertAlmostEqual(std.maker_threshold_bps, 3.0)
        self.assertAlmostEqual(std.taker_threshold_bps, 6.5)
        plus = StrategyConfig(arcus_taker_bps=2.25, lighter_taker_bps=1.5,
                              arcus_maker_bps=0.0)
        self.assertAlmostEqual(plus.maker_threshold_bps, 6.0)
        self.assertAlmostEqual(plus.taker_threshold_bps, 9.5)
        testnet = StrategyConfig(arcus_taker_bps=4.5, lighter_taker_bps=0.0,
                                 arcus_maker_bps=1.5)
        self.assertAlmostEqual(testnet.maker_threshold_bps, 6.0)
        self.assertAlmostEqual(testnet.taker_threshold_bps, 11.0)

    def test_rehearsal_gate_refuses_mainnet_config(self):
        import json as _json
        import tempfile as _tf
        from bot import main as _main
        cfg = _json.load(open("config.json"))
        cfg["dry_run"] = True
        with _tf.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            _json.dump(cfg, f)
            path = f.name
        try:
            rc = _main(["--config", path, "--live", "--i-understand-live",
                        "--rehearsal"])
        finally:
            os.unlink(path)
        self.assertEqual(rc, 2)



class TestLighterWsBooks(unittest.IsolatedAsyncioTestCase):
    """Fake local WS server: snapshot -> update -> nonce gap -> resubscribe.

    The client runs on its own thread, so the async test only polls with
    asyncio.sleep (never a blocking wait on the event loop)."""

    def _snapshot(self, nonce: int) -> dict:
        return {"type": "subscribed/order_book", "channel": "order_book:15",
                "order_book": {"nonce": nonce, "begin_nonce": nonce,
                               "last_updated_at": 1765480000000000,
                               "bids": [{"price": "125.50", "size": "2.0"},
                                        {"price": "125.49", "size": "1.0"}],
                               "asks": [{"price": "125.51", "size": "3.0"},
                                        {"price": "125.52", "size": "1.5"}]}}

    async def _start_server(self, handler):
        import websockets as _ws
        server = await _ws.serve(handler, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        return server, f"ws://127.0.0.1:{port}"

    async def _wait_ready(self, books, timeout: float = 10.0) -> list[str]:
        deadline = asyncio.get_event_loop().time() + timeout
        while asyncio.get_event_loop().time() < deadline:
            ready = books.ready_assets()
            if ready:
                return ready
            await asyncio.sleep(0.1)
        return books.ready_assets()

    async def test_snapshot_then_update(self):
        from lighter_ws import LighterWsBooks

        async def handler(ws):
            await ws.send(json.dumps({"type": "hello"}))
            async for msg in ws:
                d = json.loads(msg)
                if d.get("type") == "subscribe":
                    await ws.send(json.dumps(self._snapshot(100)))
                    await asyncio.sleep(0.3)
                    await ws.send(json.dumps({
                        "type": "update/order_book", "channel": "order_book:15",
                        "order_book": {"nonce": 101, "begin_nonce": 100,
                                       "last_updated_at": 1765480001000000,
                                       "bids": [{"price": "125.50", "size": "1.0"}],
                                       "asks": [{"price": "125.52", "size": "0"}]}}))

        server, url = await self._start_server(handler)
        try:
            books = LighterWsBooks({"NVDA": 15}, ws_url=url)
            books.start()
            try:
                ready = await self._wait_ready(books)
                self.assertEqual(ready, ["NVDA"])
                book = books.get_book("NVDA")
                self.assertIsNotNone(book)
                self.assertEqual(book.best_bid, 125.50)
                self.assertEqual(book.best_ask, 125.51)
                await asyncio.sleep(1.0)
                book = books.get_book("NVDA")
                # bid 125.50 shrank to 1.0; ask 125.52 deleted.
                self.assertEqual([l.size for l in book.bids
                                  if l.price == 125.50], [1.0])
                self.assertEqual([l.price for l in book.asks], [125.51])
                self.assertTrue(books.connected)
            finally:
                books.stop()
        finally:
            server.close()
            await server.wait_closed()

    async def test_nonce_gap_resubscribes(self):
        from lighter_ws import LighterWsBooks
        nonce_seq = [100]

        async def handler(ws):
            await ws.send(json.dumps({"type": "hello"}))
            async for msg in ws:
                d = json.loads(msg)
                if d.get("type") == "subscribe":
                    n = nonce_seq[0]
                    nonce_seq[0] += 100
                    await ws.send(json.dumps(self._snapshot(n)))
                    if n == 100:
                        await asyncio.sleep(0.3)
                        await ws.send(json.dumps({
                            "type": "update/order_book", "channel": "order_book:15",
                            "order_book": {"nonce": 101, "begin_nonce": 999,
                                           "last_updated_at": 1765480001000000,
                                           "bids": [], "asks": []}}))

        server, url = await self._start_server(handler)
        try:
            books = LighterWsBooks({"NVDA": 15}, ws_url=url)
            books.start()
            try:
                ready = await self._wait_ready(books)
                self.assertEqual(ready, ["NVDA"])
                await asyncio.sleep(1.5)
                # gap invalidated the book; the resubscribe fetched a fresh
                # snapshot (nonce 200) and the book is usable again.
                self.assertGreaterEqual(books.resubscribes, 1)
                book = books.get_book("NVDA")
                self.assertIsNotNone(book)
                self.assertEqual(book.best_bid, 125.50)
                self.assertEqual(book.best_ask, 125.51)
            finally:
                books.stop()
        finally:
            server.close()
            await server.wait_closed()

    async def test_disconnect_returns_none(self):
        from lighter_ws import LighterWsBooks

        async def handler(ws):
            await ws.send(json.dumps({"type": "hello"}))
            async for msg in ws:
                d = json.loads(msg)
                if d.get("type") == "subscribe":
                    await ws.send(json.dumps(self._snapshot(100)))
                    await asyncio.sleep(0.3)
                    await ws.close()

        server, url = await self._start_server(handler)
        try:
            books = LighterWsBooks({"NVDA": 15}, ws_url=url)
            books.start()
            try:
                ready = await self._wait_ready(books)
                self.assertEqual(ready, ["NVDA"])
                await asyncio.sleep(1.0)
            finally:
                books.stop()
            # Server goes away entirely; the client cannot reconnect.
            server.close()
            await server.wait_closed()
            await asyncio.sleep(3.0)
            self.assertFalse(books.connected)
            self.assertIsNone(books.get_book("NVDA"))
        finally:
            try:
                server.close()
                await server.wait_closed()
            except Exception:  # noqa: BLE001
                pass

    def test_fetcher_uses_ws_when_configured(self):
        """Fetcher.lighter_book reads the WS snapshot; a missing snapshot
        raises instead of silently falling back to REST."""
        from books import Fetcher
        from lighter_ws import LighterWsBooks

        class _StubWs:
            def __init__(self, book):
                self._book = book

            def get_book(self, symbol):
                return self._book

        from basis import Book, Level
        book = Book(venue="lighter_rh", symbol="NVDA",
                    bids=[Level(125.50, 2.0)], asks=[Level(125.51, 3.0)])
        f = Fetcher(None, lighter_ws=_StubWs(book))
        got = f.lighter_book(15, "NVDA")
        self.assertEqual(got.best_bid, 125.50)
        self.assertEqual(got.best_ask, 125.51)
        f2 = Fetcher(None, lighter_ws=_StubWs(None))
        with self.assertRaises(RuntimeError):
            f2.lighter_book(15, "NVDA")


class TestQuantization(unittest.TestCase):
    """Decimal step/tick quantization (regression: the 2026-12-12 smoke test
    maker order died UNKNOWN because float math.floor(0.0838239.../1e-7)*1e-7
    gave 0.08382389999999999, which Arcus _to_int rejects)."""

    def test_floor_step_is_decimal_exact(self):
        from decimal import Decimal
        from execution import LiveExecutor
        qty = 10.75 / ((128.30 + 128.19) / 2)  # the real smoke-test qty
        q = LiveExecutor._floor_step(qty, 0.0000001)
        self.assertEqual(q, 0.0838239)
        d = Decimal(str(q)) / Decimal("0.0000001")
        self.assertEqual(d, d.to_integral_value())

    def test_quantize_price_is_tick_exact(self):
        from decimal import Decimal
        from execution import LiveExecutor
        for side, want in (("BUY", 128.20), ("SELL", 128.21)):
            p = LiveExecutor._quantize_price(128.205, 0.01, side)
            self.assertEqual(p, want)
            d = Decimal(str(p)) / Decimal("0.01")
            self.assertEqual(d, d.to_integral_value())
        # A float hair off the tick still lands exactly on a tick: a SELL
        # rounds UP (never crosses), a BUY rounds DOWN.
        self.assertEqual(LiveExecutor._quantize_price(128.20000000000002,
                                                      0.01, "SELL"), 128.21)
        self.assertEqual(LiveExecutor._quantize_price(128.20000000000002,
                                                      0.01, "BUY"), 128.2)

    def test_not_a_multiple_is_rejected_not_unknown(self):
        """A pre-send validation error means nothing reached the venue:
        clean REJECT, not ambiguous UNKNOWN."""
        arcus = FakeArcus()

        def _raise(symbol, side, qty, price):
            raise ValueError("0.08382389999999999 is not a multiple of 1E-7")

        arcus.place_maker = _raise
        ex = LiveExecutor(exec_cfg(), arcus=arcus, lighter=FakeLighter(),
                          arcus_map=ARCUS_MAP, lighter_map=LIGHTER_MAP)
        ex.start()
        order = ex.place_maker("arcus", "NVDA", "SELL", 0.0838239, 128.2, T0)
        self.assertEqual(order.status, "REJECTED")
        self.assertIn("not a multiple of", order.error)

    def test_maker_qty_price_passed_to_venue_are_decimal_clean(self):
        """End to end through place_maker with the REAL NVDA step (1e-7):
        the qty/price the venue client receives are exact multiples."""
        from decimal import Decimal
        real_map = {"NVDA": {"symbol": "NVDA-USD", "tick_size": "0.01",
                             "step_size": "0.0000001", "min_order_notional": "5",
                             "min_order_size": "0.01"}}
        arcus = FakeArcus()
        ex = LiveExecutor(exec_cfg(), arcus=arcus, lighter=FakeLighter(),
                          arcus_map=real_map, lighter_map=LIGHTER_MAP)
        ex.start()
        qty = 10.75 / ((128.30 + 128.19) / 2)
        order = ex.place_maker("arcus", "NVDA", "SELL", qty, 128.2, T0)
        self.assertEqual(order.status, "NEW")
        _, _, _, q, p = arcus.calls[-1]
        dq = Decimal(str(q)) / Decimal("0.0000001")
        self.assertEqual(dq, dq.to_integral_value())
        dp = Decimal(str(p)) / Decimal("0.01")
        self.assertEqual(dp, dp.to_integral_value())


class TestLighterFillAvg(unittest.TestCase):
    """Regression (2026-12-12 smoke test): get_order_fill_avg called
    self.api (no such attribute) instead of self._client.api via _call, so
    it always swallowed AttributeError and returned None -- every Lighter
    close priced None and pair settlement returned net_usd=None."""

    def _client_with_fill(self, filled_base, filled_quote):
        import asyncio
        from lighter_client import LighterConfig, LighterLiveClient

        class _FakeOrders:
            async def by_client_index(self, indices, account_index=None):
                self.seen = (indices, account_index)
                return {"orders": [{"filled_base_amount": filled_base,
                                    "filled_quote_amount": filled_quote}]}

        class _FakeAccount:
            def __init__(self):
                self.orders = _FakeOrders()

        class _FakeApi:
            def __init__(self):
                self.account = _FakeAccount()

        class _FakeClient:
            def __init__(self):
                self.api = _FakeApi()

        cfg = LighterConfig(account_index=55742, api_key_index=6,
                            api_private_key="00" * 40,
                            market_decimals={"NVDA": {"market_id": 15,
                                                      "price_decimals": 2,
                                                      "size_decimals": 4}})
        lc = LighterLiveClient(cfg)
        lc._client = _FakeClient()
        lc._started = True
        # Stand-in for the real _call (runs the coroutine, returns result).
        lc._call = lambda coro, timeout=30.0: (
            asyncio.new_event_loop().run_until_complete(coro))
        return lc

    def test_fill_avg_from_order_record(self):
        lc = self._client_with_fill("0.0838", "10.746512")
        avg = lc.get_order_fill_avg(1797013602428)
        self.assertIsNotNone(avg)
        self.assertAlmostEqual(avg, 128.24, places=2)

    def test_fill_avg_none_when_unfilled(self):
        lc = self._client_with_fill("0.0000", "0.000000")
        self.assertIsNone(lc.get_order_fill_avg(123))


class TestLadderSignal(unittest.TestCase):
    """Laddered entry/exit (2026-12-12 user-approved): 3 tranches per
    asset at deviation >= 3/5/7 bps, each exiting 2 bps back (1/3/5).
    One tranche per evaluate call; entries need the 1-min mean + the
    tradeable basis; exits use the tradeable basis only."""

    def _push_1min(self, eng, mid, t0=None, n=6):
        """Feed n recent samples at `mid` so the 1-min mean is ~mid."""
        base = t0 if t0 is not None else T0 + 300 * 60
        for i in range(n):
            t = sample(base + i * 5, mid=mid, sell_e=mid, buy_e=mid)
            eng.window.add(t.ts, t.mid)
            eng.one_min.add(t.ts, t.mid)
        return base + n * 5

    def test_tranche_1_opens_at_3(self):
        eng = warm_engine(mid=5.0)
        t = self._push_1min(eng, 8.5)
        sig = eng.evaluate(sample(t, mid=8.5, sell_e=8.5, buy_e=8.5))
        self.assertEqual(sig.direction, "SHORT")
        self.assertEqual(sig.route, "maker")
        self.assertEqual(sig.tranche, 1)
        self.assertAlmostEqual(sig.exit_level_bps, 1.0)

    def test_tranche_2_opens_at_5_after_1(self):
        eng = warm_engine(mid=5.0)
        t = self._push_1min(eng, 9.0)
        sig = eng.evaluate(sample(t, mid=9.0, sell_e=9.0, buy_e=9.0))
        self.assertEqual(sig.tranche, 1)
        eng.mark_open_tranche(1, "SHORT", sig.entry_basis_bps, t)
        t2 = self._push_1min(eng, 11.0, t0=t + 60)
        sig = eng.evaluate(sample(t2, mid=11.0, sell_e=11.0, buy_e=11.0))
        self.assertEqual(sig.direction, "SHORT")
        self.assertEqual(sig.tranche, 2)
        self.assertAlmostEqual(sig.exit_level_bps, 3.0)

    def test_tranche_3_opens_at_7(self):
        eng = warm_engine(mid=5.0)
        t = self._push_1min(eng, 9.0)
        sig = eng.evaluate(sample(t, mid=9.0, sell_e=9.0, buy_e=9.0))
        eng.mark_open_tranche(1, "SHORT", sig.entry_basis_bps, t)
        t2 = self._push_1min(eng, 11.0, t0=t + 60)
        sig = eng.evaluate(sample(t2, mid=11.0, sell_e=11.0, buy_e=11.0))
        eng.mark_open_tranche(2, "SHORT", sig.entry_basis_bps, t2)
        t3 = self._push_1min(eng, 13.0, t0=t2 + 60)
        sig = eng.evaluate(sample(t3, mid=13.0, sell_e=13.0, buy_e=13.0))
        self.assertEqual(sig.direction, "SHORT")
        self.assertEqual(sig.tranche, 3)
        self.assertAlmostEqual(sig.exit_level_bps, 5.0)

    def test_big_jump_opens_lowest_missing_tranche_first(self):
        # Deviation jumps straight past 5 with nothing open: tranche 1
        # opens first (ladder is sequential), not tranche 2 or 3.
        # NOTE (2026-12-13): the jump input was 12.5 (dev ~7.19) but the
        # entry cap (7.0) now blocks that; 11.5 (dev ~6.23) keeps the
        # same intent -- above level 5, below the cap.
        eng = warm_engine(mid=5.0)
        t = self._push_1min(eng, 11.5)
        sig = eng.evaluate(sample(t, mid=11.5, sell_e=11.5, buy_e=11.5))
        self.assertEqual(sig.direction, "SHORT")
        self.assertEqual(sig.tranche, 1)

    # --- 2026-12-13 package 1+2: entry cap + exit on absolute spread ---

    def test_entry_cap_blocks_extreme_deviation_amd1(self):
        # AMD-1 opened at a 10.57 bps deviation -- a level shift, not a
        # spike. The entry cap (7.0) must block such extremes.
        eng = warm_engine(mid=5.0)
        t = self._push_1min(eng, 16.0)  # dev ~10.55
        sig = eng.evaluate(sample(t, mid=16.0, sell_e=16.0, buy_e=16.0))
        self.assertEqual(sig.direction, "NONE")
        self.assertIn("cap", sig.reason)

    def test_entry_cap_allows_normal_deviation(self):
        # A normal 3.5 bps deviation (the backtest's typical signal) is
        # unaffected by the 7.0 cap.
        eng = warm_engine(mid=5.0)
        t = self._push_1min(eng, 8.65)  # dev ~3.5
        sig = eng.evaluate(sample(t, mid=8.65, sell_e=8.65, buy_e=8.65))
        self.assertEqual(sig.direction, "SHORT")
        self.assertEqual(sig.tranche, 1)

    def test_exit_blocked_when_spread_did_not_narrow_amd1(self):
        # AMD-1 replay: entry tradeable spread locked 7.5, exit tick
        # buy_e 10.87 (the tradeable spread WIDENED, not narrowed)
        # while the deviation condition is met (buy_e - mean = 0.87
        # <= 1.0). The exit must NOT fire. (2026-12-14: the rule now
        # measures the tradeable spread, not the mid -- see AMD-4.)
        eng = warm_engine(mid=10.0)
        t = T0 + 300 * 60
        eng.mark_open_tranche(1, "SHORT", 8.0, t, entry_mid=9.99,
                              entry_trade_e=7.5)
        sig = eng.evaluate(sample(t + 10, mid=10.32, sell_e=9.87,
                                  buy_e=10.87))
        self.assertEqual(sig.direction, "NONE")
        self.assertIn("spread", sig.reason)

    def test_exit_fires_when_spread_narrows(self):
        # Same setup, but the tradeable spread genuinely narrowed
        # exactly 2.0 bps (locked sell_e 10.0 -> exit buy_e 8.0) and
        # the deviation condition is met: exit fires.
        eng = warm_engine(mid=10.0)
        t = T0 + 300 * 60
        eng.mark_open_tranche(1, "SHORT", 8.0, t, entry_mid=9.99,
                              entry_trade_e=10.0)
        for i in range(3):
            sig = eng.evaluate(sample(t + 10 + i * 4, mid=7.5, sell_e=7.0,
                                      buy_e=8.0))
            self.assertEqual(sig.direction, "EXIT" if i == 2 else "NONE")
        self.assertEqual(sig.tranche, 1)

    def test_long_exit_blocked_when_spread_did_not_rise(self):
        # LONG mirror of AMD-1: deviation says exit (mean - sell_e =
        # 1.0 <= 1.0) but the tradeable spread only widened 0.5 bps
        # since entry (locked buy_e 8.5 -> exit sell_e 9.0), far under
        # the 2.0 requirement: no exit.
        eng = warm_engine(mid=10.0)
        t = T0 + 300 * 60
        eng.mark_open_tranche(1, "LONG", 2.0, t, entry_mid=7.0,
                              entry_trade_e=8.5)
        sig = eng.evaluate(sample(t + 10, mid=9.5, sell_e=9.0,
                                  buy_e=10.0))
        self.assertEqual(sig.direction, "NONE")
        self.assertIn("spread", sig.reason)

    def test_long_exit_fires_when_spread_rises(self):
        # LONG mirror of a real reversion: the tradeable spread
        # widened 2.5 bps (locked buy_e 7.0 -> exit sell_e 9.5) and
        # the deviation condition is met: exit fires. (9.2 - 7.2 is
        # 1.9999999999999996 in binary floating point, so the exact-2.0
        # boundary is covered by the SHORT fires test instead.)
        eng = warm_engine(mid=10.0)
        t = T0 + 300 * 60
        eng.mark_open_tranche(1, "LONG", 2.0, t, entry_mid=7.0,
                              entry_trade_e=7.0)
        for i in range(3):
            sig = eng.evaluate(sample(t + 10 + i * 4, mid=10.0, sell_e=9.5,
                                      buy_e=10.5))
            self.assertEqual(sig.direction, "EXIT" if i == 2 else "NONE")
        self.assertEqual(sig.tranche, 1)

    # --- 2026-12-14: exit rule 2a now measures the TRADEABLE spread ---
    # AMD-4 proved the mid is the wrong gauge: the mid narrowed 2.90
    # bps (so the mid-based rule fired) while the tradeable spread
    # widened 10.36 -> 15.84 bps and the pair lost 0.055 USD. AMD-3
    # was the mirror image (mid recovered, tradeable spread narrowed).
    # These tests FAIL on the mid-based code (it exits) and PASS on the
    # tradeable code (no exit).

    def test_exit_blocked_when_tradeable_widened_amd4(self):
        # AMD-4 replay (2026-12-14, first trade under 1+2): SHORT,
        # entry tradeable spread locked 10.36, exit tick buy_e 10.81
        # (tradeable WIDENED, not narrowed) while the mid narrowed
        # 2.90 bps (11.61 -> 8.71) and the deviation condition is met
        # (buy_e - mean = 0.55 <= 1.0). Must NOT exit.
        eng = warm_engine(mid=10.26)
        t = T0 + 300 * 60
        eng.mark_open_tranche(1, "SHORT", 11.61, t, entry_mid=11.61,
                              entry_trade_e=10.36)
        sig = eng.evaluate(sample(t + 10, mid=8.71, sell_e=7.10,
                                  buy_e=10.81))
        self.assertEqual(sig.direction, "NONE")
        self.assertIn("spread", sig.reason)

    def test_long_exit_blocked_when_tradeable_narrowed_amd3(self):
        # AMD-3 replay (2026-12-13): LONG, entry tradeable spread
        # locked 8.95, exit tick sell_e 5.40 (tradeable NARROWED -- a
        # loss for a LONG) while the mid recovered 4.95 -> 10.62 and
        # the deviation condition is met (mean - sell_e = -0.35
        # <= 1.0). Must NOT exit.
        eng = warm_engine(mid=5.05)
        t = T0 + 300 * 60
        eng.mark_open_tranche(1, "LONG", 6.58, t, entry_mid=4.95,
                              entry_trade_e=8.95)
        sig = eng.evaluate(sample(t + 10, mid=10.62, sell_e=5.40,
                                  buy_e=11.00))
        self.assertEqual(sig.direction, "NONE")
        self.assertIn("spread", sig.reason)

    def test_short_exit_blocked_when_tradeable_narrowing_under_2(self):
        # SHORT, deviation says exit, but the tradeable spread only
        # narrowed 1.0 bps (locked sell_e 10.0 -> exit buy_e 9.0),
        # under the 2.0 requirement: no exit. (Boundary: exactly 2.0
        # fires -- see test_exit_fires_when_spread_narrows.)
        eng = warm_engine(mid=10.0)
        t = T0 + 300 * 60
        eng.mark_open_tranche(1, "SHORT", 8.0, t, entry_mid=9.99,
                              entry_trade_e=10.0)
        sig = eng.evaluate(sample(t + 10, mid=7.5, sell_e=7.0,
                                  buy_e=9.0))
        self.assertEqual(sig.direction, "NONE")
        self.assertIn("spread", sig.reason)

    def test_long_exit_blocked_when_tradeable_widening_under_2(self):
        # LONG mirror: deviation says exit (mean - sell_e = 0.9
        # <= 1.0), but the tradeable spread only widened 1.9 bps
        # (locked buy_e 7.2 -> exit sell_e 9.1), under the 2.0
        # requirement: no exit.
        eng = warm_engine(mid=10.0)
        t = T0 + 300 * 60
        eng.mark_open_tranche(1, "LONG", 2.0, t, entry_mid=7.0,
                              entry_trade_e=7.2)
        sig = eng.evaluate(sample(t + 10, mid=9.5, sell_e=9.1,
                                  buy_e=9.8))
        self.assertEqual(sig.direction, "NONE")
        self.assertIn("spread", sig.reason)

    def test_exit_without_entry_trade_spread_falls_back_to_deviation(self):
        # Legacy callers that pass neither entry_mid nor entry_trade_e:
        # the spread check passes (fail-open) and the deviation-only
        # exit still fires. (Renamed 2026-12-14: the rule now keys on
        # the entry tradeable spread, not the entry mid.)
        eng = warm_engine(mid=5.0)
        t = T0 + 300 * 60
        eng.mark_open_tranche(1, "SHORT", 8.0, t)
        for i in range(3):
            sig = eng.evaluate(sample(t + 10 + i * 4, mid=5.0, sell_e=4.5,
                                      buy_e=5.5))
            self.assertEqual(sig.direction, "EXIT" if i == 2 else "NONE")
        self.assertEqual(sig.tranche, 1)

    def test_timeout_exit_bypasses_spread_check(self):
        # The 24h safety exit must never be blocked by the spread rule,
        # even when the spread never narrowed since entry. The entry
        # tradeable spread (8.0) is passed so the spread check would
        # genuinely fail (8.0 - 10.87 < 2.0) -- only the timeout lets
        # this exit fire.
        eng = warm_engine(mid=10.0)
        t = T0 + 300 * 60
        eng.mark_open_tranche(1, "SHORT", 8.0, t - 25 * 3600,
                              entry_mid=9.99, entry_trade_e=8.0)
        sig = eng.evaluate(sample(t + 10, mid=10.32, sell_e=9.87,
                                  buy_e=10.87))
        self.assertEqual(sig.direction, "EXIT")
        self.assertEqual(sig.tranche, 1)
        self.assertIn("timeout", sig.reason)

    def test_tranches_exit_at_1_3_5(self):
        # SHORT tranches exit when (buy_e - mean) falls back to 1/3/5.
        eng = warm_engine(mid=5.0)
        t = T0 + 300 * 60
        eng.mark_open_tranche(1, "SHORT", 8.0, t)
        eng.mark_open_tranche(2, "SHORT", 10.0, t)
        eng.mark_open_tranche(3, "SHORT", 12.0, t)
        # Window mean is ~5.0; buy_e 5.5 -> exit deviation 0.5 <= 1.
        # Confirmation: tranche 1 needs 3 ticks (tranches 2/3 also
        # accumulate counts meanwhile -- their conditions hold too).
        for i in range(3):
            sig = eng.evaluate(sample(t + 10 + i * 4, mid=5.5, sell_e=5.5,
                                      buy_e=5.5))
            self.assertEqual(sig.direction, "EXIT" if i == 2 else "NONE")
        self.assertEqual(sig.tranche, 1)
        eng.mark_closed_tranche(1)
        # buy_e 7.5 -> deviation 2.5 <= 3: tranche 2 exits (already
        # confirmed during tranche 1's confirming ticks).
        sig = eng.evaluate(sample(t + 30, mid=7.5, sell_e=7.5, buy_e=7.5))
        self.assertEqual(sig.direction, "EXIT")
        self.assertEqual(sig.tranche, 2)
        eng.mark_closed_tranche(2)
        # buy_e 9.5 -> deviation 4.5 <= 5: tranche 3 exits.
        sig = eng.evaluate(sample(t + 40, mid=9.5, sell_e=9.5, buy_e=9.5))
        self.assertEqual(sig.direction, "EXIT")
        self.assertEqual(sig.tranche, 3)

    def test_long_exit_uses_sell_e(self):
        # LONG tranche exits when (mean - sell_e) falls back to 1.
        eng = warm_engine(mid=5.0)
        t = T0 + 300 * 60
        eng.mark_open_tranche(1, "LONG", 2.0, t)
        for i in range(3):
            sig = eng.evaluate(sample(t + 10 + i * 4, mid=5.0, sell_e=4.5,
                                      buy_e=5.5))
            self.assertEqual(sig.direction, "EXIT" if i == 2 else "NONE")
        self.assertEqual(sig.tranche, 1)

    def test_opposite_direction_never_opens_while_holding(self):
        # A LONG tranche is open and the basis swings to SHORT territory:
        # the LONG tranche exits on its own exit condition; no SHORT
        # tranche is opened on the same tick (the exit is evaluated
        # first, and the entry side is blocked while holding LONG).
        eng = warm_engine(mid=5.0)
        t = T0 + 300 * 60
        eng.mark_open_tranche(1, "LONG", 2.0, t)
        t2 = self._push_1min(eng, 9.0, t0=t + 60)
        for i in range(3):
            sig = eng.evaluate(sample(t2 + i * 4, mid=9.0, sell_e=9.0,
                                      buy_e=9.0))
            # Confirming ticks are NONE, never a SHORT open.
            self.assertEqual(sig.direction, "EXIT" if i == 2 else "NONE")
        self.assertEqual(sig.tranche, 1)

    def test_tranche_timeout_is_per_tranche(self):
        eng = warm_engine(mid=5.0)
        t = T0 + 300 * 60
        eng.mark_open_tranche(1, "SHORT", 8.0, t - 25 * 3600)
        eng.mark_open_tranche(2, "SHORT", 10.0, t)
        # Tranche 1 is past 24h; tranche 2 is not. Basis shows no exit.
        sig = eng.evaluate(sample(t + 10, mid=5.0, sell_e=9.0, buy_e=9.0))
        self.assertEqual(sig.direction, "EXIT")
        self.assertEqual(sig.tranche, 1)
        self.assertIn("timeout", sig.reason)

    def test_maker_threshold_guards_ladder_level(self):
        # Plus tier: maker threshold is 6.0, so the 3 bps ladder level
        # must not open below cost (effective level = max(3, 6) = 6).
        eng = warm_engine(mid=5.0, **{"arcus_taker_bps": 2.25,
                                      "lighter_taker_bps": 1.5,
                                      "arcus_maker_bps": 0.0})
        self.assertAlmostEqual(eng.cfg.maker_threshold_bps, 6.0)
        t = self._push_1min(eng, 10.0)
        sig = eng.evaluate(sample(t, mid=10.0, sell_e=10.0, buy_e=10.0))
        self.assertEqual(sig.direction, "NONE")
        t2 = self._push_1min(eng, 11.5, t0=t + 60)
        sig = eng.evaluate(sample(t2, mid=11.5, sell_e=11.5, buy_e=11.5))
        self.assertEqual(sig.direction, "SHORT")
        self.assertEqual(sig.tranche, 1)

    def test_mark_open_compat_still_exits(self):
        # Old mark_open/mark_closed API (used by the pre-ladder test):
        # opens tranche 1, exit still fires.
        eng = warm_engine(mid=5.0)
        eng.mark_open("SHORT", 9.0, T0 + 300 * 60)
        for i in range(3):
            s = sample(T0 + 300 * 60 + 10 + i * 4, mid=5.0, sell_e=4.0,
                       buy_e=5.0)
            sig = eng.evaluate(s)
            self.assertEqual(sig.direction, "EXIT" if i == 2 else "NONE")
        self.assertEqual(sig.tranche, 1)


class TestMarginGate(unittest.TestCase):
    """check_margin: one tranche at 5x needs $20 free on each side."""

    def test_both_sufficient(self):
        from risk import check_margin
        ok, _, kind = check_margin(25.0, 30.0, 20.0)
        self.assertTrue(ok)
        self.assertEqual(kind, "ok")

    def test_lighter_short(self):
        from risk import check_margin
        ok, reason, kind = check_margin(15.0, 90.0, 20.0)
        self.assertFalse(ok)
        self.assertEqual(kind, "lighter")
        self.assertIn("Lighter", reason)

    def test_arcus_short(self):
        from risk import check_margin
        ok, reason, kind = check_margin(90.0, 15.0, 20.0)
        self.assertFalse(ok)
        self.assertEqual(kind, "arcus")
        self.assertIn("Arcus", reason)

    def test_unreadable_is_fail_closed(self):
        from risk import check_margin
        ok, _, kind = check_margin(None, 90.0, 20.0)
        self.assertFalse(ok)
        self.assertEqual(kind, "unreadable")
        ok, _, kind = check_margin(90.0, None, 20.0)
        self.assertFalse(ok)
        self.assertEqual(kind, "unreadable")

    def test_reserved_margin_counts(self):
        # $45 free, $20 required, $30 already reserved this cycle by an
        # earlier tranche open -> the next tranche must not open.
        from risk import check_margin
        ok, _, _ = check_margin(45.0, 45.0, 20.0, reserved_usd=30.0)
        self.assertFalse(ok)
        ok, _, _ = check_margin(50.0, 50.0, 20.0, reserved_usd=30.0)
        self.assertTrue(ok)


class TestPairIdSeeding(unittest.TestCase):
    """Pair IDs never repeat across restarts (2026-12-12 CRCL-1
    collision: the new CRCL-1 overwrote the closed morning CRCL-1)."""

    def _journal_with(self, rows):
        from state import TradeJournal
        d = tempfile.mkdtemp()
        j = TradeJournal(Path(d) / "t.db")
        for pid, asset in rows:
            j.conn.execute(
                "INSERT INTO pairs (pair_id, asset, direction, route, qty,"
                " status, entry_basis_bps, opened_ts, dry_run)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (pid, asset, "LONG", "maker", 1.0, "CLOSED", 1.0, T0, 0))
        j.conn.commit()
        return j

    def test_max_pair_suffix(self):
        j = self._journal_with([("CRCL-1", "CRCL"), ("CRCL-2", "CRCL"),
                                ("SMOKE-1", "NVDA")])
        self.assertEqual(j.max_pair_suffix("CRCL"), 2)
        # SMOKE-1 does not count as an NVDA- sequence id.
        self.assertEqual(j.max_pair_suffix("NVDA"), 0)
        self.assertEqual(j.max_pair_suffix("SNDK"), 0)
        j.close()

    def test_pair_manager_seeds_from_journal(self):
        ex = DryRunExecutor()
        pm = PairManager(ex, exec_cfg(), id_seed={"CRCL": 2, "NVDA": 0})
        view = live_view(asset="CRCL", mid=45.0)
        pair = pm.open_pair("CRCL", "LONG", "maker", view, T0, 6.0)
        self.assertEqual(pair.pair_id, "CRCL-3")
        pair2 = pm.open_pair("CRCL", "LONG", "maker", view, T0, 6.0)
        self.assertEqual(pair2.pair_id, "CRCL-4")
        view_nvda = live_view(asset="NVDA", mid=100.0)
        pair3 = pm.open_pair("NVDA", "LONG", "maker", view_nvda, T0, 6.0)
        self.assertEqual(pair3.pair_id, "NVDA-1")


class TestLadderPairs(unittest.TestCase):
    """Two tranches on the same asset, dry-run: both hedge, reconcile
    aggregates legs per (venue, asset), no dust halt."""

    def test_two_tranches_same_asset_reconcile(self):
        ex = DryRunExecutor()
        pm = PairManager(ex, exec_cfg(), id_seed={"NVDA": 0})
        view = live_view(mid=100.0)
        p1 = pm.open_pair("NVDA", "SHORT", "maker", view, T0, 6.0,
                          tranche=1)
        crossed = BookMarketView({"NVDA": (
            book("lighter_rh", "NVDA", 99.90, 100.00, 1000.0),
            book("arcus", "NVDA", 99.90, 99.95, 1000.0))})
        pm.on_tick(crossed, T0 + 2, lambda p: False)
        self.assertEqual(p1.status, "OPEN")
        self.assertEqual(p1.pair_id, "NVDA-1")
        # Second tranche, same direction, same asset. Its maker rests at
        # the crossed touch (99.90); it fills only when the ask drops
        # to 99.90, so the next tick uses a lower book.
        p2 = pm.open_pair("NVDA", "SHORT", "maker", crossed, T0 + 3, 8.0,
                          tranche=2)
        self.assertEqual(p2.pair_id, "NVDA-2")
        crossed2 = BookMarketView({"NVDA": (
            book("lighter_rh", "NVDA", 99.85, 99.95, 1000.0),
            book("arcus", "NVDA", 99.85, 99.90, 1000.0))})
        pm.on_tick(crossed2, T0 + 4, lambda p: False)
        self.assertEqual(p2.status, "OPEN")
        # Each pair's legs are its own qty; the venues hold the sum.
        self.assertAlmostEqual(ex.get_position("arcus", "NVDA").qty,
                               p1.qty + p2.qty)
        self.assertAlmostEqual(ex.get_position("lighter_rh", "NVDA").qty,
                               -(p1.qty + p2.qty))
        # The second hedge must be exactly p2.qty, not the running total.
        self.assertAlmostEqual(p2.legs["lighter_rh"]["qty"], p2.qty)
        self.assertEqual(pm.reconcile(), [])

    def test_close_one_tranche_leaves_other_intact(self):
        ex = DryRunExecutor()
        pm = PairManager(ex, exec_cfg(), id_seed={"NVDA": 0})
        view = live_view(mid=100.0)
        crossed = BookMarketView({"NVDA": (
            book("lighter_rh", "NVDA", 99.90, 100.00, 1000.0),
            book("arcus", "NVDA", 99.90, 99.95, 1000.0))})
        crossed2 = BookMarketView({"NVDA": (
            book("lighter_rh", "NVDA", 99.85, 99.95, 1000.0),
            book("arcus", "NVDA", 99.85, 99.90, 1000.0))})
        p1 = pm.open_pair("NVDA", "SHORT", "maker", view, T0, 6.0,
                          tranche=1)
        pm.on_tick(crossed, T0 + 2, lambda p: False)
        p2 = pm.open_pair("NVDA", "SHORT", "maker", crossed, T0 + 3, 8.0,
                          tranche=2)
        pm.on_tick(crossed2, T0 + 4, lambda p: False)
        self.assertEqual(p1.status, "OPEN")
        self.assertEqual(p2.status, "OPEN")
        # Close tranche 1 only: Arcus maker sell at the touch fills when
        # the best bid reaches it.
        pm.request_close(p1, crossed2, T0 + 10, "tranche 1 exit")
        exit_view = BookMarketView({"NVDA": (
            book("lighter_rh", "NVDA", 100.05, 100.15, 1000.0),
            book("arcus", "NVDA", 100.05, 100.15, 1000.0))})
        pm.on_tick(exit_view, T0 + 11, lambda p: False)
        self.assertEqual(p1.status, "CLOSED")
        self.assertIsNotNone(p1.net_usd)
        self.assertEqual(p2.status, "OPEN")
        self.assertAlmostEqual(ex.get_position("arcus", "NVDA").qty, p2.qty)
        self.assertAlmostEqual(ex.get_position("lighter_rh", "NVDA").qty,
                               -p2.qty)
        self.assertEqual(pm.reconcile(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestEntryReprice(unittest.TestCase):
    """Entry fill-speed (2026-12-14, user: '提速').

    Live fills: AMD-1 71 s (repriced once at 60 s, filled 8 s later),
    AMD-3 12 s (no reprice), AMD-4 100 s (repriced once at 60 s, filled
    40 s later). The fills came soon AFTER a reprice; the 60 s dead time
    before the first reprice is the bottleneck. Fix: reprice every 10 s
    (bot cycle ~3 s), cap 30 = window 300 s / interval 10 s, window
    measured from the original open, and abort (never chase) when the
    entry gate no longer clears.
    """

    def test_entry_reprices_within_10s_and_fills(self):
        # AMD-4 shape: the market moves away, the resting buy cannot
        # fill, the 10 s reprice tracks the book, and the repriced buy
        # fills when the market comes back -- 12 s after open, not 100 s.
        ex = DryRunExecutor()
        pm = PairManager(ex, exec_cfg(maker_reprice_sec=10,
                                      max_maker_reprices=30,
                                      maker_aggress_bps=0.75))
        view = live_view()
        pair = pm.open_pair("NVDA", "SHORT", "maker", view, T0, 6.0)
        self.assertEqual(pair.status, "OPENING_MAKER")
        self.assertAlmostEqual(ex.orders[pair.maker_order_id].price,
                               99.9575, places=4)
        # Market moves away (Arcus ask 100.05 -> 100.10): the resting
        # buy at 99.9575 cannot fill. At T0+1 no reprice yet (age < 10).
        moved = BookMarketView({"NVDA": (
            book("lighter_rh", "NVDA", 100.00, 100.10, 1000.0),
            book("arcus", "NVDA", 100.00, 100.10, 1000.0))})
        pm.on_tick(moved, T0 + 1, lambda p: False, lambda p: True)
        self.assertEqual(pair.reprices, 0)
        self.assertEqual(pair.status, "OPENING_MAKER")
        # At T0+11 the reprice fires (age 11 >= 10): the buy moves to
        # 100.0075, tracking the book. The gate still clears (entry_ok).
        pm.on_tick(moved, T0 + 11, lambda p: False, lambda p: True)
        self.assertEqual(pair.reprices, 1)
        self.assertEqual(pair.status, "OPENING_MAKER")
        self.assertAlmostEqual(ex.orders[pair.maker_order_id].price,
                               100.0075, places=4)
        # The market comes back (ask 100.10 -> 100.00): the repriced buy
        # fills at T0+12 -- 12 s after open, not 60+ s.
        fill_view = BookMarketView({"NVDA": (
            book("lighter_rh", "NVDA", 99.95, 100.00, 1000.0),
            book("arcus", "NVDA", 99.95, 100.00, 1000.0))})
        pm.on_tick(fill_view, T0 + 12, lambda p: False, lambda p: True)
        self.assertEqual(pair.status, "OPEN")
        self.assertIn("lighter_rh", pair.legs)

    def test_entry_aborts_when_gate_fails_on_reprice(self):
        # The market moves so the locked spread would fall below the
        # entry gate: the entry must be aborted, not chased to a worse
        # spread. (Hard constraint for this change.)
        ex = DryRunExecutor()
        pm = PairManager(ex, exec_cfg(maker_reprice_sec=10,
                                      max_maker_reprices=30,
                                      maker_aggress_bps=0.75))
        view = live_view()
        pair = pm.open_pair("NVDA", "SHORT", "maker", view, T0, 6.0)
        self.assertEqual(pair.status, "OPENING_MAKER")
        # Market moves away and the entry gate no longer clears
        # (entry_ok False): at the reprice time the order is cancelled
        # and the pair aborted -- no hedge, no chase.
        moved = BookMarketView({"NVDA": (
            book("lighter_rh", "NVDA", 100.00, 100.10, 1000.0),
            book("arcus", "NVDA", 100.00, 100.10, 1000.0))})
        pm.on_tick(moved, T0 + 11, lambda p: False, lambda p: False)
        self.assertEqual(pair.status, "ABORTED")
        self.assertEqual(ex.get_position("arcus", "NVDA").qty, 0.0)
        self.assertEqual(ex.get_position("lighter_rh", "NVDA").qty, 0.0)
        self.assertEqual(ex.orders[pair.maker_order_id].status, "CANCELLED")

    def test_reprice_cap_covers_full_window(self):
        # Window 300 s / interval 10 s = 30 reprices: the cap must cover
        # the full window, and the window (from the original open) must
        # expire at 300 s -- the order must never sit stale for a full
        # window after the cap is exhausted.
        ex = DryRunExecutor()
        pm = PairManager(ex, exec_cfg(maker_reprice_sec=10,
                                      max_maker_reprices=30,
                                      maker_window_sec=300,
                                      maker_aggress_bps=0.75))
        view = live_view()
        pair = pm.open_pair("NVDA", "SHORT", "maker", view, T0, 6.0)
        # Every 10 s the book ticks up 0.01, so each reprice moves the
        # buy price and the cap is exercised. The gate still clears.
        for step in range(1, 30):
            t = T0 + step * 10
            mid = 100.0 + step * 0.01
            v = BookMarketView({"NVDA": (
                book("lighter_rh", "NVDA", mid - 0.05, mid + 0.05, 1000.0),
                book("arcus", "NVDA", mid - 0.05, mid + 0.05, 1000.0))})
            pm.on_tick(v, t, lambda p: False, lambda p: True)
            self.assertEqual(pair.status, "OPENING_MAKER",
                             f"step {step} t={t}")
            self.assertEqual(pair.reprices, step, f"step {step}")
        # At T0+300 the window (from the original open) expires: the
        # pair aborts (taker_ok False) instead of sitting stale.
        v = BookMarketView({"NVDA": (
            book("lighter_rh", "NVDA", 100.29, 100.39, 1000.0),
            book("arcus", "NVDA", 100.29, 100.39, 1000.0))})
        pm.on_tick(v, T0 + 300, lambda p: False, lambda p: True)
        self.assertEqual(pair.status, "ABORTED")
        self.assertEqual(pair.reprices, 29)

    def test_no_reprice_when_book_unchanged(self):
        # Guard (passes on old and new by design): a faster reprice
        # interval must not churn cancel/replace when the book has not
        # moved. The reprice only fires when the new maker price differs
        # from the resting order's price.
        ex = DryRunExecutor()
        pm = PairManager(ex, exec_cfg(maker_reprice_sec=10,
                                      max_maker_reprices=30,
                                      maker_aggress_bps=0.75))
        view = live_view()
        pair = pm.open_pair("NVDA", "SHORT", "maker", view, T0, 6.0)
        first_id = pair.maker_order_id
        for t in (T0 + 11, T0 + 21, T0 + 31):
            pm.on_tick(view, t, lambda p: False, lambda p: True)
            self.assertEqual(pair.status, "OPENING_MAKER")
            self.assertEqual(pair.reprices, 0)
            self.assertEqual(pair.maker_order_id, first_id)
            self.assertEqual(ex.orders[first_id].status, "NEW")


class TestGlitchGuards(unittest.TestCase):
    """2026-12-14 CRCL glitch exit + settle-price bug.

    CRCL-3/4 LONG exited on one tick where sell_e printed ~9.34 with
    mid ~7 (sell_e > mid is impossible for fresh consistent books).
    Guards: crossed-book samples never signal and are never recorded;
    price exits need 3 consecutive confirming cycles; timeout exits
    bypass both; stop-loss skips crossed samples and needs 2
    consecutive breaches; a taker fill price is never the remaining
    position's entry price (settle net is None when unknown)."""

    def test_crossed_sample_never_exits_crcl_replay(self):
        # CRCL-3 replay: LONG, locked buy_e 7.23, 4h mean ~4.72. The
        # glitch tick (mid 7.0, sell_e 9.34) satisfies BOTH exit
        # conditions (dev_exit -4.62 <= 1, spread move +2.11 >= 2) but
        # is crossed (sell_e > mid): no exit, means untouched.
        eng = warm_engine(mid=4.72)
        t = T0 + 300 * 60
        eng.mark_open_tranche(1, "LONG", 4.38, t, entry_mid=4.38,
                              entry_trade_e=7.23)
        n_win, n_1m = eng.window.n, eng.one_min.n
        sig = eng.evaluate(sample(t + 10, mid=7.0, sell_e=9.34,
                                  buy_e=9.57))
        self.assertEqual(sig.direction, "NONE")
        self.assertIn("crossed", sig.reason)
        self.assertEqual(eng.window.n, n_win)
        self.assertEqual(eng.one_min.n, n_1m)
        # Mirror glitch for SHORT: buy_e below mid.
        eng2 = warm_engine(mid=10.0)
        eng2.mark_open_tranche(1, "SHORT", 8.0, t, entry_mid=9.99,
                               entry_trade_e=10.0)
        sig = eng2.evaluate(sample(t + 10, mid=7.5, sell_e=6.0,
                                   buy_e=5.0))
        self.assertEqual(sig.direction, "NONE")
        self.assertIn("crossed", sig.reason)

    def test_crossed_sample_never_enters(self):
        eng = warm_engine(mid=5.0)
        for i in range(6):
            t = sample(T0 + 300 * 60 + i * 5, mid=9.0, sell_e=9.0,
                       buy_e=9.0)
            eng.window.add(t.ts, t.mid)
            eng.one_min.add(t.ts, t.mid)
        n_win = eng.window.n
        # Would be a SHORT entry (dev ~4) if the tick were valid.
        sig = eng.evaluate(sample(T0 + 300 * 60 + 40, mid=9.0,
                                  sell_e=9.5, buy_e=9.5))
        self.assertEqual(sig.direction, "NONE")
        self.assertIn("crossed", sig.reason)
        self.assertEqual(eng.window.n, n_win)

    def test_timeout_fires_on_crossed_sample(self):
        eng = warm_engine(mid=5.0)
        t = T0 + 300 * 60
        eng.mark_open_tranche(1, "LONG", 2.0, t - 25 * 3600,
                              entry_trade_e=7.23)
        sig = eng.evaluate(sample(t + 10, mid=7.0, sell_e=9.34,
                                  buy_e=9.57))
        self.assertEqual(sig.direction, "EXIT")
        self.assertEqual(sig.tranche, 1)
        self.assertIn("timeout", sig.reason)

    def test_exit_confirmation_and_reset(self):
        # SHORT exit condition holds on ticks 1-2, breaks on tick 3,
        # holds again 4-5: still no exit; tick 6 (3rd consecutive)
        # exits. A crossed tick also breaks the run.
        eng = warm_engine(mid=10.0)
        t = T0 + 300 * 60
        eng.mark_open_tranche(1, "SHORT", 8.0, t, entry_mid=9.99,
                              entry_trade_e=10.0)
        good = dict(mid=7.5, sell_e=7.0, buy_e=8.0)   # narrowed 2.0
        bad = dict(mid=9.5, sell_e=9.0, buy_e=10.0)   # narrowed 0
        seq = [good, good, bad, good, good]
        for i, kw in enumerate(seq):
            sig = eng.evaluate(sample(t + 10 + i * 4, **kw))
            self.assertEqual(sig.direction, "NONE", f"tick {i}")
        sig = eng.evaluate(sample(t + 40, **good))
        self.assertEqual(sig.direction, "EXIT")
        # Crossed tick resets: 2 good, 1 crossed, 2 good -> NONE,
        # one more good -> EXIT.
        eng2 = warm_engine(mid=10.0)
        eng2.mark_open_tranche(1, "SHORT", 8.0, t, entry_mid=9.99,
                               entry_trade_e=10.0)
        seq2 = [good, good, dict(mid=7.0, sell_e=9.34, buy_e=9.57),
                good, good]
        for i, kw in enumerate(seq2):
            sig = eng2.evaluate(sample(t + 10 + i * 4, **kw))
            self.assertEqual(sig.direction, "NONE", f"tick {i}")
        sig = eng2.evaluate(sample(t + 40, **good))
        self.assertEqual(sig.direction, "EXIT")

    def _arcus_no_avg_price(self, ex):
        orig = ex._arcus.place_market
        def no_avg(symbol, side, qty, reduce_only=True):
            resp = orig(symbol, side, qty, reduce_only=reduce_only)
            resp.pop("avg_price", None)  # real venue reported none
            return resp
        ex._arcus.place_market = no_avg

    def test_partial_taker_close_price_is_none_not_entry(self):
        # CRCL-3 repro: short 0.4 (two tranches) avg entry 45.61,
        # taker-close 0.2 with no venue fill price reported. The
        # recorded avg_price must be None, never the surviving
        # position's 45.61 entry.
        ex = live_executor()
        ex.start()
        ex._arcus.pos["NVDA-USD"] = (-0.4, 45.61)
        ex.sync(force=True)
        self._arcus_no_avg_price(ex)
        order = ex.market_close("arcus", "NVDA", 0.2, live_view(), T0)
        self.assertEqual(order.status, "FILLED")
        self.assertIsNone(order.avg_price)

    def test_taker_open_from_flat_uses_position_avg(self):
        ex = live_executor()
        ex.start()
        self._arcus_no_avg_price(ex)
        order = ex.place_taker("arcus", "NVDA", BUY, 0.2, live_view(),
                               T0)
        self.assertEqual(order.status, "FILLED")
        self.assertAlmostEqual(order.avg_price, 100.0)

    def test_lighter_close_without_fill_avg_is_none(self):
        ex = live_executor()
        ex.start()
        ex._lighter.pos["NVDA"] = 0.4
        ex._lighter.avg["NVDA"] = 45.61
        ex.sync(force=True)
        ex._lighter.get_order_fill_avg = lambda idx: None
        order = ex.market_close("lighter_rh", "NVDA", 0.2, live_view(),
                                T0)
        self.assertEqual(order.status, "FILLED")
        self.assertIsNone(order.avg_price)

    def test_settle_net_none_when_close_price_unknown(self):
        pm = PairManager(DryRunExecutor(), exec_cfg())
        pair = Pair(pair_id="CRCL-3", asset="CRCL", direction="LONG",
                    route="maker", qty=2.1925, status="OPEN",
                    entry_basis_bps=4.38, entry_trade_e_bps=7.23)
        pair.legs = {
            "arcus": {"side": BUY, "qty": 2.1925, "avg_price": None},
            "lighter_rh": {"side": SELL, "qty": 2.1925,
                           "avg_price": 45.03},
        }
        pm._settle(pair, T0)
        self.assertEqual(pair.status, "CLOSED")
        self.assertIsNone(pair.net_usd)
        self.assertIsNone(pair.net_bps)

    def _bot_with_open_pair(self, direction="LONG"):
        bot = Bot.__new__(Bot)
        bot.pairs = PairManager(DryRunExecutor(), exec_cfg())
        bot.risk = RiskManager(RiskConfig())
        bot._stop_breach = {}
        pair = Pair(pair_id="NVDA-1", asset="NVDA", direction=direction,
                    route="maker", qty=1.0, status="OPEN",
                    entry_basis_bps=0.0)
        bot.pairs.pairs[pair.pair_id] = pair
        return bot, pair

    def _act_none(self, bot, s, now):
        sig = Signal("NVDA", "NONE", "-", 0.0, None, 3.0, 5.0, "test")
        bot._act("NVDA", sig, s, live_view(), now)

    def test_stop_loss_needs_two_consecutive_breaches(self):
        bot, pair = self._bot_with_open_pair("LONG")
        # unreal = sell_e - entry = -250 bps -> -$2.50 <= -$2 stop.
        breach = sample(T0, mid=-240.0, sell_e=-250.0, buy_e=-230.0)
        ok = sample(T0, mid=0.0, sell_e=-1.0, buy_e=1.0)
        self._act_none(bot, breach, T0)
        self.assertEqual(pair.status, "OPEN")      # 1st: glitch guard
        self._act_none(bot, ok, T0 + 4)
        self.assertEqual(pair.status, "OPEN")      # reset
        self._act_none(bot, breach, T0 + 8)
        self.assertEqual(pair.status, "OPEN")      # 1st again
        self._act_none(bot, breach, T0 + 12)
        self.assertNotEqual(pair.status, "OPEN")   # 2nd consecutive

    def test_stop_loss_skips_crossed_samples(self):
        bot, pair = self._bot_with_open_pair("SHORT")
        # Crossed (sell_e > mid) tick that would breach if evaluated:
        # unreal = entry - buy_e = -250 bps.
        crossed = sample(T0, mid=0.0, sell_e=10.0, buy_e=250.0)
        self._act_none(bot, crossed, T0)
        self._act_none(bot, crossed, T0 + 4)
        self.assertEqual(pair.status, "OPEN")
        self.assertEqual(bot._stop_breach, {})
        # Valid breach ticks still stop it out (2 consecutive).
        breach = sample(T0, mid=240.0, sell_e=230.0, buy_e=250.0)
        self._act_none(bot, breach, T0 + 8)
        self.assertEqual(pair.status, "OPEN")
        self._act_none(bot, breach, T0 + 12)
        self.assertNotEqual(pair.status, "OPEN")



class TestSubAccountReads(unittest.TestCase):
    """Bot #2 (sub-accounts): Arcus balance reads must carry accountIndex
    (without it the venue returns sub-account 0), and --pidfile writes
    our PID for the watchdog. Bot #1 defaults unchanged."""

    def _client(self, account_index):
        from arcus_client import ArcusLiveClient
        c = ArcusLiveClient.__new__(ArcusLiveClient)
        c.address = "0x2a323c1233c5d008c70eabcc9316c8539d1aca17"
        c.account_index = account_index
        c.urls = []
        c._get_json = lambda url: (c.urls.append(url),
                                   {"freeCollateral": "80"})[1]
        return c

    def test_get_balance_carries_account_index(self):
        c = self._client(1)
        self.assertEqual(str(c.get_balance()), "80")
        self.assertIn("accountIndex=1", c.urls[0])

    def test_get_balance_index0_unchanged(self):
        c = self._client(0)
        c.get_balance()
        self.assertIn("accountIndex=0", c.urls[0])

    def test_preflight_whitelist_carries_account_index(self):
        c = self._client(1)
        ok, _ = c.preflight_whitelist()
        self.assertTrue(ok)
        self.assertIn("accountIndex=1", c.urls[0])

    def test_pidfile_arg_default_off(self):
        from bot import parse_args
        self.assertEqual(parse_args([]).pidfile, "")
        self.assertEqual(parse_args(["--pidfile", "/tmp/x.pid"]).pidfile,
                         "/tmp/x.pid")
