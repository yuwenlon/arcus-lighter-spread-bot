import sqlite3
from collections import deque, Counter
from datetime import datetime, timezone, timedelta

DB = "/root/sampling/basis_lighter_rh.db"
SYMBOLS = ["AMD", "NVDA", "CRCL", "SNDK", "SPY", "AAPL", "QQQ"]
CST = timezone(timedelta(hours=8))

def fmt(t):
    return datetime.fromtimestamp(t, CST).strftime("%m-%d %H:%M")

con = sqlite3.connect(DB)
results = []
for sym in SYMBOLS:
    rows = con.execute("SELECT ts, mid FROM samples WHERE asset=? ORDER BY ts", (sym,)).fetchall()
    win4 = deque(); s4 = 0.0
    win1 = deque(); s1 = 0.0
    series = []
    for ts, mid in rows:
        win4.append((ts, mid)); s4 += mid
        while win4 and win4[0][0] <= ts - 14400:
            s4 -= win4.popleft()[1]
        win1.append((ts, mid)); s1 += mid
        while win1 and win1[0][0] <= ts - 60:
            s1 -= win1.popleft()[1]
        if len(win4) >= 3000 and len(win1) >= 10:
            m4 = s4 / len(win4); m1 = s1 / len(win1)
            series.append((ts, mid, m4, m1 - m4))
    n = len(series)
    i = 0
    last_event_end = -1e18
    while i < n:
        ts, mid, m4, dev = series[i]
        if ts < last_event_end:
            i += 1; continue
        if dev >= 3.0 or dev <= -3.0:
            direction = "SHORT" if dev > 0 else "LONG"
            exit_idx = None
            j = i + 1
            while j < n and series[j][0] <= ts + 86400:
                d2 = series[j][3]
                if (direction == "SHORT" and d2 <= 1.0) or (direction == "LONG" and d2 >= -1.0):
                    exit_idx = j; break
                j += 1
            if exit_idx is None:
                exit_idx = j - 1 if j - 1 > i else i
            ets, emid, em4, edev = series[exit_idx]
            hold_h = (ets - ts) / 3600
            if direction == "SHORT":
                mid_move = mid - emid
                dev_move = dev - edev
            else:
                mid_move = emid - mid
                dev_move = edev - dev
            if mid_move >= 2:
                cls = "reverted"
            elif dev_move >= 2 and mid_move < 2:
                cls = "level-shift"
            elif mid_move < -2:
                cls = "ran-further"
            else:
                cls = "flat"
            results.append((sym, ts, direction, dev, mid, m4, ets, emid, edev, hold_h, mid_move, dev_move, cls))
            last_event_end = ets + 3600
            i = exit_idx + 1
        else:
            i += 1

print("total events:", len(results))
print(Counter(e[12] for e in results))
if results:
    print("avg mid_move (bps): %.2f" % (sum(e[10] for e in results)/len(results)))
    print("avg hold (h): %.2f" % (sum(e[9] for e in results)/len(results)))
for sym in SYMBOLS:
    ev = [e for e in results if e[0] == sym]
    if not ev:
        print(sym, "no events"); continue
    print(sym, "n=%d" % len(ev), dict(Counter(e[12] for e in ev)),
          "avg mid_move=%.2f" % (sum(e[10] for e in ev)/len(ev)),
          "avg entry dev=%.2f" % (sum(abs(e[3]) for e in ev)/len(ev)))
print("\nlevel-shift + ran-further detail:")
for e in results:
    if e[12] in ("level-shift", "ran-further"):
        print(" %s %s %s entry dev %.2f mid %.2f -> exit %s mid %.2f hold %.1fh mid_move %.2f dev_move %.2f %s" % (
            e[0], fmt(e[1]), e[4], e[3], e[5], fmt(e[6]), e[7], e[9], e[10], e[11], e[12]))
print("\nentry dev distribution:")
print(" 3-5:", sum(1 for e in results if 3 <= abs(e[3]) < 5),
      " 5-7:", sum(1 for e in results if 5 <= abs(e[3]) < 7),
      " >7:", sum(1 for e in results if abs(e[3]) >= 7))
for bucket in [(3, 5), (5, 7), (7, 100)]:
    ev = [e for e in results if bucket[0] <= abs(e[3]) < bucket[1]]
    if ev:
        print("  dev %.0f-%.0f: n=%d avg mid_move=%.2f reverted=%d level-shift=%d ran-further=%d flat=%d" % (
            bucket[0], bucket[1], len(ev), sum(e[10] for e in ev)/len(ev),
            sum(1 for e in ev if e[12] == "reverted"),
            sum(1 for e in ev if e[12] == "level-shift"),
            sum(1 for e in ev if e[12] == "ran-further"),
            sum(1 for e in ev if e[12] == "flat")))
print("\nall events (chronological):")
for e in sorted(results, key=lambda x: x[1]):
    print(" %s %s %s dev %.2f mid %.2f -> %s mid %.2f hold %.1fh mid_move %.2f %s" % (
        e[0], fmt(e[1]), e[4], e[3], e[5], fmt(e[6]), e[7], e[9], e[10], e[12]))
