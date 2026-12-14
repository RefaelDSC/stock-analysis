"""
Daily moving-average setups from docs/data.json -> docs/insights.json (no network).

The main yardstick is MA 150 (also MA 50 / MA 200 crosses). Setups:
  cross_up   crossed ABOVE MA 150 / 200 / 50 in the last 1-3 days after >= 10 days below
  knocking   just below MA 150 (0-3%) and rising (up today and over 5 days): trying to break it
  retest     crossed above MA 150 4-10 days ago and today's low touched/dipped under it, close above it
  retest_slip same, but one daily close in between was up to 1% below MA 150 and the next close was back
             above it (the slip does not reset the day count); today tested the MA or is the recovery day
  defend     above MA 150 for >= 10 days, now within 0-2.5% of it or tested it intraday and held
  momentum   turnaround momentum: 5-40 days above MA150, MA50 rising, 20-day return >= SPY + 15 pts, at a 3-month closing high
  strong     leaders: above MA 50 and MA 150, MA 150 rising, within 8% of the 52-week high,
             best 20-day return vs SPY
  rs_today   relative strength today: green on a red SPY day, or beating SPY by 2%+ on volume on a green day
  support    on a rising trend-line support (Touching/Near, 3+ touches) while above MA 150
  breakout   pressing (Touching) or just broke (0-2 days) a falling resistance while above MA 150
  warning    lost MA 150 in the last 1-2 days after >= 20 days above, or broke a 4+ touch support

Each idea carries a mechanical plan: entry = last close, stop under the MA / line by 0.5 ATR
(at least 0.75 ATR, at most 15%), targets at 2R and 3R. Screening aid, not advice.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "data.json"
OUT = ROOT / "docs" / "insights.json"
TOP = 10
NO_CAP = ("retest", "retest_slip")  # never truncated: these must not be missed


def mx(r, n):
    return (r.get("mx") or {}).get(str(n))


def ma(r, n):
    return r["ma"].get(str(n))


def plan(r: dict, stop: float) -> dict | None:
    entry, atr = r["p"], r["atr"] or 0
    stop = min(stop, entry - 0.75 * atr)
    risk = entry - stop
    if risk <= 0 or risk / entry > 0.15:
        return None
    return {"entry": round(entry, 2), "stop": round(stop, 2), "risk_pct": round(risk / entry * 100, 2),
            "t2": round(entry + 2 * risk, 2), "t3": round(entry + 3 * risk, 2),
            "t2_pct": round(2 * risk / entry * 100, 2), "t3_pct": round(3 * risk / entry * 100, 2)}


def card(r: dict, setup: str, why: str, stop: float | None, score: float, **extra) -> dict:
    m150 = mx(r, 150) or {}
    m50 = mx(r, 50) or {}
    c = {"setup": setup, "why": why, "s": r["s"], "n": r["n"], "p": r["p"], "c": r["c"], "r5": r.get("r5"),
         "r20": r.get("r20"), "rsi": r["rsi"], "atr": r["atr"], "vr": r.get("vr"), "hi52": r.get("hi"),
         "rk": r["rk"], "mine": r["x"], "ma150": ma(r, 150), "ma50": ma(r, 50),
         "vs150": m150.get("d"), "days150": m150.get("x"), "slope150": m150.get("sl"),
         "vs50": m50.get("d"), "days50": m50.get("x"),
         "sup": r["sup"], "res": r["res"], "score": round(score, 2),
         "plan": plan(r, stop) if stop is not None else None}
    c.update(extra)
    return c


def main() -> None:
    d = json.loads(DATA.read_text())
    rows = d["rows"]
    spy = next((r for r in rows if r["s"] == "SPY"), None)
    spy_c = (spy or {}).get("c") or 0.0
    spy_r20 = (spy or {}).get("r20") or 0.0
    day = "weak" if spy_c <= -0.3 else "strong" if spy_c >= 0.3 else "flat"

    out = {k: [] for k in ("cross_up", "retest", "retest_slip", "knocking", "defend", "momentum", "strong", "rs_today", "support", "breakout", "warning")}
    for r in rows:
        if r["s"] in ("SPY", "QQQ"):
            continue
        atr, rsi, c = r["atr"] or 0, r["rsi"], r["c"] or 0
        if not atr or rsi is None:
            continue
        m150, m50 = mx(r, 150), mx(r, 50)
        if not m150:
            continue
        vr = r.get("vr") or 0
        r5, r20, hi = r.get("r5") or 0, r.get("r20") or 0, r.get("hi")

        # crossed above an MA in the last 1-3 days after >= 10 days below (150 first, then 200, then 50)
        for n in (150, 200, 50):
            m = mx(r, n)
            if m and 1 <= m["x"] <= 3 and m["pr"] >= 10 and c > -1:
                out["cross_up"].append(card(
                    r, "cross_up", f"חצתה מעל MA{n} לפני {m['x']} ימים אחרי {m['pr']} ימים מתחת",
                    ma(r, n) - 0.5 * atr, (3 if n == 150 else 2 if n == 200 else 1) * 10 + min(vr, 3) * 3 + (m["sl"] or 0),
                    ma=n, vol_ratio=vr))
                break

        # knocking on MA150 from below
        if m150["x"] < 0 and -3 <= m150["d"] < 0 and c > 0 and r5 > 0 and rsi >= 45:
            out["knocking"].append(card(
                r, "knocking", f"{abs(m150['d']):.1f}% מתחת ל־MA150, עלתה היום ו־{r5:.1f}% ב־5 ימים",
                r["p"] - 1.5 * atr, -abs(m150["d"]) * 3 + r5 + min(vr, 3) * 2))

        # recent cross now retesting MA150: low touched or dipped below it, close back above
        if 4 <= m150["x"] <= 10 and m150["lo"] <= 0.3 and m150["d"] > 0:
            low_px = ma(r, 150) * (1 + m150["lo"] / 100)
            out["retest"].append(card(
                r, "retest", (f"חצתה את MA150 לפני {m150['x']} ימים; היום ירדה עד {low_px:.2f} "
                              f"({m150['lo']:+.1f}% מהממוצע) וסגרה {m150['d']:.1f}% מעליו"),
                min(low_px, ma(r, 150)) - 0.5 * atr,
                m150["d"] * 2 + max(c, 0) + min(vr, 3) * 2 + (2 if (m150["sl"] or 0) > 0 else 0),
                low=round(low_px, 2), ma=150))

        # same retest, but one close in between slipped (<= 1%) below MA150 and recovered the next day
        elif 4 <= m150.get("x2", 0) <= 10 and m150["d"] > 0 and (m150["lo"] <= 0.3 or m150["sg"] == 1):
            low_px = ma(r, 150) * (1 + m150["lo"] / 100)
            ago = "ביום המסחר הקודם" if m150["sg"] == 1 else f"לפני {m150['sg']} ימי מסחר"
            out["retest_slip"].append(card(
                r, "retest_slip", (f"חצתה את MA150 לפני {m150['x2']} ימים, ירדה ליום אחד וחזרה (סגרה מתחתיו {ago}); "
                                   f"היום נמוך {low_px:.2f} וסגירה {m150['d']:.1f}% מעליו"),
                min(low_px, ma(r, 150)) - 0.5 * atr,
                m150["d"] * 2 + max(c, 0) + min(vr, 3) * 2 + (2 if (m150["sl"] or 0) > 0 else 0),
                low=round(low_px, 2), ma=150, days_since_cross=m150["x2"], slip_days_ago=m150["sg"]))

        # defending MA150 from above
        if m150["x"] >= 10 and (0 <= m150["d"] <= 2.5 or (m150["lo"] <= 0.3 and m150["d"] > 0)) and (m150["sl"] or 0) >= 0:
            tested = m150["lo"] <= 0.3
            out["defend"].append(card(
                r, "defend", (f"בדקה את MA150 תוך יומי ({m150['lo']:+.1f}%) וסגרה מעליו"
                              if tested else f"{m150['d']:.1f}% מעל MA150 אחרי {m150['x']} ימים מעליו"),
                ma(r, 150) - 0.5 * atr, (5 if tested else 0) + (2 if c > 0 else 0) + min(m150["x"], 60) / 10))

        # momentum turnaround: recently reclaimed MA150 (5-40 days), MA50 rising, crushing SPY over 20 days,
        # at a fresh 3-month closing high - even if still far below the 52-week high (e.g. RBLX Dec 2026)
        sp = r.get("sp") or []
        if m50 and 5 <= m150["x"] <= 40 and m50["d"] > 0 and (m50["sl"] or 0) > 0 and r20 - spy_r20 >= 15 \
                and len(sp) >= 60 and r["p"] >= 0.97 * max(sp[-60:]):
            ma20 = ma(r, 20) or r["p"]
            out["momentum"].append(card(
                r, "momentum", (f"מומנטום מתחתית: {m150['x']} ימים מעל MA150, {r20:+.1f}% ב־20 יום מול SPY {spy_r20:+.1f}%, "
                                f"בשיא 3 חודשים; {abs(hi or 0):.1f}% מתחת לשיא שנתי"),
                max(ma20 - 0.5 * atr, r["p"] - 2.5 * atr), min(r20 - spy_r20, 40) + min(vr, 3) * 3 - (r["rk"] / 300),
                rel20=round(r20 - spy_r20, 2)))

        # leaders
        if m50 and m50["d"] > 0 and m150["d"] > 0 and (m150["sl"] or 0) > 0 and hi is not None and hi >= -8 \
                and r20 > spy_r20 and rsi < 80 and m150["d"] < 40:
            out["strong"].append(card(
                r, "strong", f"{r20:+.1f}% ב־20 יום מול SPY {spy_r20:+.1f}%, {abs(hi):.1f}% מתחת לשיא שנתי",
                max(ma(r, 50) - 0.5 * atr, r["p"] - 2.5 * atr), min(r20 - spy_r20, 30) + hi - (r["rk"] / 500),
                rel20=round(r20 - spy_r20, 2)))

        # relative strength today
        if m150["d"] > 0 and ((day == "weak" and c > 0.5) or (day != "weak" and c - spy_c >= 2 and vr >= 1.3)):
            out["rs_today"].append(card(
                r, "rs_today", f"{c:+.2f}% היום מול SPY {spy_c:+.2f}%, נפח פי {vr:.1f} מהממוצע",
                r["p"] - 1.5 * atr, (c - spy_c) + min(vr, 4), rel_today=round(c - spy_c, 2)))

        sup, res = r["sup"], r["res"]
        if sup and sup["st"] in ("touch", "near") and sup["t"] >= 3 and m150["d"] > 0 and 35 <= rsi <= 65:
            out["support"].append(card(
                r, "support", f"על תמיכה עולה ({sup['t']} נגיעות, {sup['d']:+.1f} ATR) ו־{m150['d']:.1f}% מעל MA150",
                sup["y1"] - 0.5 * atr, sup["t"] * 2 - abs(sup["d"]) + (2 if c > 0 else 0)))
        if res and m150["d"] > 0 and rsi < 75 and (res["st"] == "touch" or (res["st"] == "broke" and (res["bd"] or 99) <= 2 and c > 0)):
            broke = res["st"] == "broke"
            out["breakout"].append(card(
                r, "breakout", (f"פרצה התנגדות יורדת ({res['t']} נגיעות) לפני {res['bd']} ימים" if broke
                                else f"לוחצת על התנגדות יורדת ({res['t']} נגיעות), מעל MA150"),
                (res["y1"] - 0.5 * atr) if broke else (sup["y1"] - 0.5 * atr if sup and sup["st"] != "broke" else r["p"] - 1.5 * atr),
                res["t"] * 2 + (5 if broke else 0) + min(vr, 3) * 2))

        # warnings
        if -2 <= m150["x"] <= -1 and m150["pr"] >= 20:
            out["warning"].append(card(r, "warning", f"איבדה את MA150 אחרי {m150['pr']} ימים מעליו", None,
                                       m150["pr"] / 10 + abs(m150["d"])))
        elif sup and sup["st"] == "broke" and (sup["bd"] or 99) <= 1 and sup["t"] >= 4:
            out["warning"].append(card(r, "warning", f"שברה תמיכה עולה עם {sup['t']} נגיעות", None, sup["t"] / 2))

    counts, members = {}, {}
    for k, lst in out.items():
        counts[k] = len(lst)
        lst.sort(key=lambda x: (-x["score"], x["rk"]))
        members[k] = [x["s"] for x in lst]          # full ranked list for the site's setup buttons
        out[k] = [x for x in lst if x["plan"] or k == "warning" or k in NO_CAP][:None if k in NO_CAP else TOP]

    def breadth(n):
        vals = [v for v in (mx(r, n) for r in rows) if v]
        return round(sum(1 for v in vals if v["d"] > 0) / len(vals) * 100, 1) if vals else None

    mine = [{"s": r["s"], "p": r["p"], "c": r["c"], "r5": r.get("r5"), "r20": r.get("r20"), "rsi": r["rsi"],
             "vs150": (mx(r, 150) or {}).get("d"), "days150": (mx(r, 150) or {}).get("x"),
             "vs50": (mx(r, 50) or {}).get("d"), "sup": r["sup"], "res": r["res"]} for r in rows if r["x"]]
    OUT.write_text(json.dumps({
        "asof": d["asof"], "built": d["built"], "universe": d["count"],
        "market": {"spy_c": spy_c, "spy_r20": spy_r20, "day": day,
                   "pct_above_ma50": breadth(50), "pct_above_ma150": breadth(150), "pct_above_ma200": breadth(200)},
        "counts": counts, "members": members, "setups": out, "mine": mine}, ensure_ascii=False, indent=1))
    print("insights:", counts, "day:", day)


if __name__ == "__main__":
    main()
