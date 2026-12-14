"""Side-by-side report: shadow (ladder 5/7, paper) vs live (3/5/7).

Read-only on both journals and the sampler DB. Default period starts
at the shadow's first start (meta.shadow_started_ts).

Biases to keep in mind when reading this (see shadow_bot.py header):
shadow fills book at $500-VWAP sampler tradeable spreads, taker both
legs, no maker price improvement, no partial-fill/hedge-reject risk,
no funding. Live nets are journal values (balance/fill reconciled;
some are None when the venue close price was unavailable -- counted
and flagged, never guessed).
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

CST = timezone(timedelta(hours=8))
HERE = Path(__file__).resolve().parent


def cst_str(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=CST).strftime("%Y-%m-%d %H:%M")


def _ro(path: str) -> sqlite3.Connection | None:
    if not Path(path).exists():
        return None
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2.0)


def _stats(rows: list[tuple]) -> dict:
    """rows: (net_bps, net_usd, hold_sec) with possible Nones."""
    nets_usd = [r[1] for r in rows if r[1] is not None]
    nets_bps = [r[0] for r in rows if r[0] is not None]
    holds = [r[2] for r in rows if r[2] is not None]
    wins = sum(1 for v in nets_usd if v > 0)
    return {
        "closed": len(rows),
        "with_net": len(nets_usd),
        "net_none": len(rows) - len(nets_usd),
        "wins": wins,
        "win_rate": (wins / len(nets_usd)) if nets_usd else None,
        "total_usd": sum(nets_usd),
        "avg_usd": (sum(nets_usd) / len(nets_usd)) if nets_usd else None,
        "total_bps": sum(nets_bps),
        "avg_bps": (sum(nets_bps) / len(nets_bps)) if nets_bps else None,
        "avg_hold_sec": (sum(holds) / len(holds)) if holds else None,
    }


def _fmt_stats(title: str, st: dict) -> list[str]:
    lines = [f"【{title}】已平仓 {st['closed']} 单"]
    if st["closed"] == 0:
        lines.append("  (本时段无平仓)")
        return lines
    wr = (f"{st['win_rate'] * 100:.0f}% ({st['wins']}/{st['with_net']})"
          if st["win_rate"] is not None else "无数据")
    lines.append(f"  胜率 {wr}")
    if st["avg_bps"] is not None:
        lines.append(f"  净价差 合计 {st['total_bps']:+.2f} bps, "
                     f"平均 {st['avg_bps']:+.2f} bps/单")
    if st["avg_usd"] is not None:
        lines.append(f"  净盈亏 合计 ${st['total_usd']:+.4f}, "
                     f"平均 ${st['avg_usd']:+.4f}/单")
    if st["avg_hold_sec"] is not None:
        lines.append(f"  平均持仓 {st['avg_hold_sec'] / 60:.1f} 分钟")
    if st["net_none"]:
        lines.append(f"  注: {st['net_none']} 单 journal 净值缺失 (None),"
                     f"未计入盈亏统计")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description="Shadow vs live report")
    ap.add_argument("--since", default=None,
                    help="epoch seconds or 'YYYY-MM-DD HH:MM' (CST); "
                         "default: shadow first start")
    ap.add_argument("--shadow-db", default=str(HERE / "shadow_trades.db"))
    ap.add_argument("--live-db", default=str(HERE / "trades.db"))
    ap.add_argument("--sampler-db",
                    default="/root/sampling/basis_lighter_rh.db")
    args = ap.parse_args()

    shadow = _ro(args.shadow_db)
    if shadow is None:
        print(f"影子数据库不存在: {args.shadow_db} (影子还没跑过?)")
        return 1

    if args.since is None:
        row = shadow.execute(
            "SELECT value FROM meta WHERE key='shadow_started_ts'"
        ).fetchone()
        since = float(row[0]) if row else 0.0
    else:
        try:
            since = float(args.since)
        except ValueError:
            since = datetime.strptime(
                args.since, "%Y-%m-%d %H:%M").replace(
                    tzinfo=CST).timestamp()

    print(f"对照时段: {cst_str(since)} CST 起 "
          f"(影子阶梯 5/7 纸面 vs 实盘阶梯 3/5/7)")
    print()

    rows = shadow.execute(
        "SELECT net_bps, net_usd, hold_sec FROM pairs"
        " WHERE status='CLOSED' AND closed_ts>=?", (since,)).fetchall()
    for line in _fmt_stats("影子 5/7", _stats(rows)):
        print(line)

    open_rows = shadow.execute(
        "SELECT pair_id, asset, direction, tranche, entry_spread_bps,"
        " opened_ts FROM pairs WHERE status='OPEN'"
        " ORDER BY opened_ts").fetchall()
    sampler = _ro(args.sampler_db)
    print(f"  当前影子持仓 {len(open_rows)} 档:")
    for pid, asset, direction, tranche, entry, opened in open_rows:
        unreal = ""
        if sampler is not None:
            r = sampler.execute(
                "SELECT sell_e, buy_e FROM samples WHERE asset=?"
                " ORDER BY ts DESC LIMIT 1", (asset,)).fetchone()
            if r and r[0] is not None and r[1] is not None:
                pnl = (r[0] - entry) if direction == "LONG" \
                    else (entry - r[1])
                unreal = f" 浮盈 {pnl:+.2f} bps"
        print(f"    {pid} {direction} 第{tranche}档 进场 {entry:.2f} bps"
              f" {cst_str(opened)} 开{unreal}")
    print()

    live = _ro(args.live_db)
    if live is None:
        print(f"实盘 journal 不存在: {args.live_db}")
        return 0
    rows = live.execute(
        "SELECT net_bps, net_usd,"
        " CASE WHEN closed_ts IS NOT NULL AND opened_ts IS NOT NULL"
        " THEN closed_ts - opened_ts END"
        " FROM pairs WHERE status='CLOSED' AND closed_ts>=?",
        (since,)).fetchall()
    for line in _fmt_stats("实盘 3/5/7", _stats(rows)):
        print(line)
    rescued = live.execute(
        "SELECT COUNT(*) FROM pairs WHERE status='RESCUED'"
        " AND closed_ts>=?", (since,)).fetchone()[0]
    aborted = live.execute(
        "SELECT COUNT(*) FROM pairs WHERE status='ABORTED'"
        " AND opened_ts>=?", (since,)).fetchone()[0]
    if rescued or aborted:
        print(f"  (另有救援平仓 {rescued} 单、进场中止 {aborted} 单,"
              f"不计入上表)")
    print()
    print("注: 影子按 $500 采样可成交价差、双边吃单记账,比实盘 $100 "
          "挂单+吃单保守;未计资金费。样本少时结论仅供参考。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
