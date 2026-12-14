"""Unit tests for the shadow comparison bot (paper accounting only)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basis import Sample
from shadow_bot import (ShadowBot, ShadowJournal, build_shadow_engines)

LIVE_CFG = {
    "assets": ["NVDA", "AMD", "CRCL"],
    "strategy": {"window_hours": 4.0, "min_window_minutes": 30.0,
                 "one_min_seconds": 60.0, "one_min_min_samples": 5,
                 "target_profit_bps": 2.0, "adverse_selection_bps": 1.0,
                 "max_hold_hours": 24.0, "entry_dev_cap_bps": 7.0,
                 "exit_spread_narrow_bps": 0.0},
    "ladder": {"levels_bps": [3.0, 5.0, 7.0], "exit_drop_bps": 2.0,
               "per_tranche_notional_usd": 100.0},
    "fees_bps": {"arcus_taker": 2.25, "lighter_taker": 0.0,
                 "arcus_maker": 0.0},
    "risk": {"max_open_assets": 2, "cooldown_after_close_sec": 120.0,
             "market_open_guard_min": 5},
}

T0 = 1_797_000_000.0  # arbitrary epoch base for synthetic samples


def S(ts, asset, mid, sell_e, buy_e):
    return Sample(ts=ts, asset=asset, mid=mid, sell_e=sell_e,
                  buy_e=buy_e, e_spread=2.0, a_spread=2.0,
                  notional=500.0)


class ShadowTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "shadow_trades.db"
        self.logs = []

    def tearDown(self):
        self.tmp.cleanup()

    def make_bot(self, cooldown=0.0, guard=0):
        engines = build_shadow_engines(LIVE_CFG["assets"], LIVE_CFG)
        journal = ShadowJournal(self.db)
        return ShadowBot(engines, journal,
                         cooldown_after_close_sec=cooldown,
                         market_open_guard_min=guard,
                         log=self.logs.append)

    def prime(self, bot, asset, t0=T0):
        """60 min of flat samples: window ready, mean ~0."""
        for i in range(61):
            bot.on_sample(asset, S(t0 + i * 60, asset, 0.0, -1.0, 1.0))
        return t0 + 3600

    def feed(self, bot, asset, t_start, n, mid, sell_e, buy_e, step=10):
        t = t_start
        for _ in range(n):
            t += step
            bot.on_sample(asset, S(t, asset, mid, sell_e, buy_e))
        return t

    def open_long(self, bot, asset="NVDA", t0=T0):
        t = self.prime(bot, asset, t0)
        t = self.feed(bot, asset, t, 12, -7.0, -8.0, -6.0)
        pair = bot.open.get((asset, 1))
        self.assertIsNotNone(pair, f"LONG tranche 1 did not open: {self.logs}")
        self.assertEqual(pair.direction, "LONG")
        self.assertEqual(pair.entry_spread_bps, -6.0)
        return pair, t

    def open_short(self, bot, asset="NVDA", t0=T0):
        t = self.prime(bot, asset, t0)
        t = self.feed(bot, asset, t, 12, 7.0, 6.0, 8.0)
        pair = bot.open.get((asset, 1))
        self.assertIsNotNone(pair, f"SHORT tranche 1 did not open: {self.logs}")
        self.assertEqual(pair.direction, "SHORT")
        self.assertEqual(pair.entry_spread_bps, 6.0)
        return pair, t


class TestConfig(ShadowTestBase):
    def test_shadow_overrides_only_ladder_and_cap(self):
        engines = build_shadow_engines(LIVE_CFG["assets"], LIVE_CFG)
        cfg = next(iter(engines.values())).cfg
        self.assertEqual(cfg.ladder_levels_bps, (5.0, 7.0))
        self.assertEqual(cfg.entry_dev_cap_bps, 9.0)
        self.assertEqual(cfg.exit_spread_narrow_bps, 0.0)  # from live cfg
        self.assertEqual(cfg.ladder_exit_drop_bps, 2.0)
        self.assertEqual(cfg.exit_confirm_cycles, 3)
        self.assertEqual(cfg.maker_threshold_bps, 3.0)
        self.assertEqual(cfg.max_hold_hours, 24.0)


class TestAccounting(ShadowTestBase):
    def test_long_entry_exit_net_math(self):
        bot = self.make_bot()
        pair, t = self.open_long(bot)
        self.assertEqual(pair.pair_id, "SH-NVDA-1")
        # Spread reverts: exit needs 3 confirming cycles.
        t = self.feed(bot, "NVDA", t, 2, 0.0, -1.0, 1.0)
        self.assertIn(("NVDA", 1), bot.open)  # not yet confirmed
        t = self.feed(bot, "NVDA", t, 3, 0.0, -1.0, 1.0)
        self.assertNotIn(("NVDA", 1), bot.open)
        self.assertEqual(pair.status, "CLOSED")
        self.assertEqual(pair.exit_spread_bps, -1.0)
        self.assertAlmostEqual(pair.net_bps, 5.0)       # -1 - (-6)
        self.assertAlmostEqual(pair.net_usd, 0.05)      # 5bps on $100
        self.assertGreater(pair.hold_sec, 0)

    def test_short_entry_exit_net_math(self):
        bot = self.make_bot()
        pair, t = self.open_short(bot)
        t = self.feed(bot, "NVDA", t, 5, 0.0, -1.0, 1.0)
        self.assertEqual(pair.status, "CLOSED")
        self.assertEqual(pair.exit_spread_bps, 1.0)    # buy_e
        self.assertAlmostEqual(pair.net_bps, 5.0)       # 6 - 1
        self.assertAlmostEqual(pair.net_usd, 0.05)

    def test_exit_blocked_while_spread_not_narrowed(self):
        # Threshold 0: exit requires tradeable P&L >= 0. Deviation
        # reverts but sell_e stays below entry buy_e -> held.
        bot = self.make_bot()
        pair, t = self.open_long(bot)  # entry buy_e -6
        # mid back to ~mean but sell_e -6.5 < entry -6: pnl -0.5 < 0.
        t = self.feed(bot, "NVDA", t, 10, -5.5, -6.5, -4.5)
        self.assertEqual(pair.status, "OPEN")

    def test_timeout_close(self):
        bot = self.make_bot()
        pair, t = self.open_long(bot)
        # Spread stays wide (narrowed < 0 blocks price exit); feed
        # 30-min steps past 24h: timeout must close it.
        deadline = pair.opened_ts + 24 * 3600
        while t < deadline + 1800 and pair.status == "OPEN":
            t += 1800
            bot.on_sample("NVDA", S(t, "NVDA", -7.0, -8.0, -6.0))
        self.assertEqual(pair.status, "CLOSED")
        self.assertIn("timeout", pair.close_reason)
        self.assertAlmostEqual(pair.net_bps, -2.0)  # sell_e -8 vs entry -6

    def test_stop_loss_close(self):
        # Production cooldown (120s) blocks crash-tick re-entry, as live.
        bot = self.make_bot(cooldown=120.0)
        pair, t = self.open_long(bot)  # entry buy_e -6
        bot.on_sample("NVDA", S(t + 10, "NVDA", -205.0, -210.0, -200.0))
        self.assertEqual(pair.status, "CLOSED")
        self.assertTrue(pair.close_reason.startswith("stop_loss"))
        self.assertAlmostEqual(pair.net_bps, -204.0)
        self.assertAlmostEqual(pair.net_usd, -2.04)
        # Cooldown blocks immediate tranche-1 re-entry on the crash tick.
        self.assertEqual(len(bot.open), 0)

    def test_crossed_sample_never_prices_stop_or_exit(self):
        bot = self.make_bot()
        pair, t = self.open_long(bot)
        # Crossed: sell_e > mid (glitch spike up) -- no exit.
        bot.on_sample("NVDA", S(t + 10, "NVDA", 0.0, 50.0, 51.0))
        self.assertEqual(pair.status, "OPEN")
        # Crossed: sell_e far below mid but buy_e < mid -- no stop.
        bot.on_sample("NVDA", S(t + 20, "NVDA", 0.0, -500.0, -1.0))
        self.assertEqual(pair.status, "OPEN")

    def test_second_tranche_ladder(self):
        bot = self.make_bot()
        pair1, t = self.open_long(bot)
        # Deviation deepens to ~-8: tranche 2 (level 7) opens.
        t = self.feed(bot, "NVDA", t, 12, -9.0, -10.0, -9.0)
        pair2 = bot.open.get(("NVDA", 2))
        self.assertIsNotNone(pair2, f"tranche 2 did not open: {self.logs}")
        self.assertEqual(pair2.direction, "LONG")
        self.assertEqual(pair2.entry_spread_bps, -9.0)
        self.assertEqual(pair2.level_bps, 7.0)
        self.assertEqual(len(bot.open), 2)


class TestGuards(ShadowTestBase):
    def test_third_asset_skipped_then_allowed(self):
        bot = self.make_bot()
        _, t1 = self.open_long(bot, "NVDA")
        _, t2 = self.open_long(bot, "AMD")
        # CRCL entry conditions while 2 assets open -> skipped.
        t = self.prime(bot, "CRCL")
        t = self.feed(bot, "CRCL", t, 12, -7.0, -8.0, -6.0)
        self.assertNotIn(("CRCL", 1), bot.open)
        self.assertGreaterEqual(bot.skipped_entries, 1)
        # Close NVDA; CRCL may now open.
        self.feed(bot, "NVDA", t1, 5, 0.0, -1.0, 1.0)
        self.assertNotIn(("NVDA", 1), bot.open)
        t = self.feed(bot, "CRCL", t, 12, -9.0, -10.0, -8.0)
        self.assertIn(("CRCL", 1), bot.open)

    def test_cooldown_blocks_reentry(self):
        bot = self.make_bot(cooldown=120.0)
        pair, t = self.open_long(bot)
        t = self.feed(bot, "NVDA", t, 5, 0.0, -1.0, 1.0)
        self.assertEqual(pair.status, "CLOSED")
        closed_ts = pair.closed_ts
        # Entry conditions again immediately: blocked during cooldown,
        # allowed after it expires.
        t = self.feed(bot, "NVDA", closed_ts, 25, -9.0, -10.0, -8.0)
        pair2 = bot.open.get(("NVDA", 1))
        self.assertIsNotNone(pair2)
        self.assertGreaterEqual(pair2.opened_ts, closed_ts + 120)

    def test_market_open_guard_blocks_entry(self):
        guard_ts = datetime(2026, 12, 14, 9, 30,
                            tzinfo=ZoneInfo("America/New_York")).timestamp()
        bot = self.make_bot(guard=5)
        t = self.prime(bot, "NVDA", t0=guard_ts - 7200)
        # Entry conditions only inside the guard window (09:25-09:35 ET).
        t = self.feed(bot, "NVDA", guard_ts - 60, 30, -7.0, -8.0, -6.0)
        self.assertNotIn(("NVDA", 1), bot.open)
        self.assertGreaterEqual(bot.skipped_entries, 1)


class TestResume(ShadowTestBase):
    def test_resume_open_pair_and_id_non_collision(self):
        bot1 = self.make_bot()
        pair, _ = self.open_long(bot1)
        self.assertEqual(pair.pair_id, "SH-NVDA-1")
        bot1.journal.close()

        bot2 = self.make_bot()
        self.assertEqual(bot2.resume(), 1)
        resumed = bot2.open[("NVDA", 1)]
        self.assertEqual(resumed.entry_spread_bps, -6.0)
        tr = bot2.engines["NVDA"].tranches[1]
        self.assertEqual(tr.entry_trade_e, -6.0)
        self.assertEqual(tr.opened_ts, pair.opened_ts)
        # Prime the window; reversion closes the resumed pair.
        t = self.prime(bot2, "NVDA", t0=pair.opened_ts + 600)
        self.assertEqual(resumed.status, "CLOSED")
        self.assertAlmostEqual(resumed.net_bps, 5.0)
        # Next entry gets a fresh ID, never reusing SH-NVDA-1.
        t = self.feed(bot2, "NVDA", t, 12, -7.0, -8.0, -6.0)
        pair2 = bot2.open.get(("NVDA", 1))
        self.assertIsNotNone(pair2)
        self.assertEqual(pair2.pair_id, "SH-NVDA-2")


class TestReport(ShadowTestBase):
    def test_report_smoke(self):
        import sqlite3
        bot = self.make_bot()
        bot.journal.set_meta("shadow_started_ts", str(T0))
        pair, t = self.open_long(bot)
        self.feed(bot, "NVDA", t, 5, 0.0, -1.0, 1.0)
        bot.journal.close()
        live_db = Path(self.tmp.name) / "trades.db"
        conn = sqlite3.connect(str(live_db))
        conn.execute(
            "CREATE TABLE pairs (pair_id TEXT PRIMARY KEY, asset TEXT,"
            " direction TEXT, route TEXT, qty REAL, status TEXT,"
            " entry_basis_bps REAL, opened_ts REAL, closed_ts REAL,"
            " close_reason TEXT, net_bps REAL, net_usd REAL,"
            " net_usd_bps_math REAL, events_json TEXT, dry_run INTEGER)")
        conn.execute(
            "INSERT INTO pairs VALUES ('AMD-9','AMD','LONG','maker',0.2,"
            "'CLOSED',5.0,?,?,'exit',NULL,NULL,NULL,'[]',0)",
            (T0 + 100, T0 + 700))
        conn.commit()
        conn.close()
        out = subprocess.run(
            [sys.executable,
             str(Path(__file__).resolve().parent / "shadow_report.py"),
             "--shadow-db", str(self.db), "--live-db", str(live_db),
             "--sampler-db", str(Path(self.tmp.name) / "none.db")],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("影子 5/7", out.stdout)
        self.assertIn("实盘 3/5/7", out.stdout)
        self.assertIn("净值缺失", out.stdout)  # live net None flagged


if __name__ == "__main__":
    unittest.main()
