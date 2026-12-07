"""
Daily setups from docs/data.json -> docs/insights.json (no network).

Setups (all use the trend lines found by build.py):
  bounce     rising support Touching, >=4 touches, price above MA150, RSI 35-60, up today
  breakout   falling resistance broken in the last 0-2 days, >=3 touches, up today, above MA50, RSI < 75
  oversold   RSI < 35 while sitting on a rising support (Touching/Near)
  squeeze    pressing a falling resistance (Touching) while above MA150, RSI 50-70
  warning    rising support with >=4 touches broken in the last 0-1 days (risk list)

Each idea carries a mechanical plan: entry = last close, stop = line - 0.5 ATR (at least 0.75 ATR below entry),
targets at 2R and 3R. This is a screening aid, not advice.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "data.json"
OUT = ROOT / "docs" / "insights.json"
TOP = 8


def plan(r: dict, stop: float) -> dict | None:
    entry = r["p"]
    stop = min(stop, entry - 0.75 * (r["atr"] or 0))   # never closer than 0.75 ATR
    risk = entry - stop
    if risk <= 0 or risk / entry > 0.15:      # skip stops more than 15% away
        return None
    return {
        "entry": round(entry, 2),
        "stop": round(stop, 2),
        "risk_pct": round(risk / entry * 100, 2),
        "t2": round(entry + 2 * risk, 2),
        "t3": round(entry + 3 * risk, 2),
        "t2_pct": round(2 * risk / entry * 100, 2),
        "t3_pct": round(3 * risk / entry * 100, 2),
    }


def ma(r, n):
    return r["ma"].get(str(n))


def card(r: dict, setup: str, line: dict, side: str, stop: float | None) -> dict:
    m50, m150 = ma(r, 50), ma(r, 150)
    return {
        "setup": setup, "s": r["s"], "n": r["n"], "p": r["p"], "c": r["c"], "rsi": r["rsi"],
        "atr": r["atr"], "dv": r["dv"], "rk": r["rk"], "mine": r["x"],
        "vs50": round((r["p"] / m50 - 1) * 100, 2) if m50 else None,
        "vs150": round((r["p"] / m150 - 1) * 100, 2) if m150 else None,
        "side": side, "line_now": line["y1"], "dist_atr": line["d"], "touches": line["t"],
        "broke_days": line["bd"], "status": line["st"],
        "plan": plan(r, stop) if stop is not None else None,
    }


def main() -> None:
    d = json.loads(DATA.read_text())
    rows = d["rows"]
    out = {k: [] for k in ("bounce", "breakout", "oversold", "squeeze", "warning")}
    for r in rows:
        sup, res, rsi, atr = r["sup"], r["res"], r["rsi"], r["atr"] or 0
        m50, m150 = ma(r, 50), ma(r, 150)
        if rsi is None or not atr:
            continue
        if sup and sup["st"] == "touch" and sup["t"] >= 4 and m150 and r["p"] > m150 and 35 <= rsi <= 60 and (r["c"] or 0) > 0:
            out["bounce"].append(card(r, "bounce", sup, "sup", sup["y1"] - 0.5 * atr))
        if res and res["st"] == "broke" and res["bd"] is not None and res["bd"] <= 2 and res["t"] >= 3 \
                and (r["c"] or 0) > 0 and m50 and r["p"] > m50 and rsi < 75:
            out["breakout"].append(card(r, "breakout", res, "res", res["y1"] - 0.5 * atr))
        if sup and sup["st"] in ("touch", "near") and rsi < 35:
            out["oversold"].append(card(r, "oversold", sup, "sup", sup["y1"] - 0.5 * atr))
        if res and res["st"] == "touch" and m150 and r["p"] > m150 and 50 <= rsi <= 70:
            stop = sup["y1"] - 0.5 * atr if sup and sup["st"] != "broke" else r["p"] - 1.5 * atr
            out["squeeze"].append(card(r, "squeeze", res, "res", stop))
        if sup and sup["st"] == "broke" and sup["bd"] is not None and sup["bd"] <= 1 and sup["t"] >= 4:
            out["warning"].append(card(r, "warning", sup, "sup", None))

    for k, lst in out.items():
        lst.sort(key=lambda x: (-x["touches"], x["rk"]))
        out[k] = [x for x in lst if x["plan"] or k == "warning"][:TOP]

    mine = []
    for r in rows:
        if r["x"]:
            mine.append({"s": r["s"], "p": r["p"], "c": r["c"], "rsi": r["rsi"],
                         "vs150": round((r["p"] / ma(r, 150) - 1) * 100, 2) if ma(r, 150) else None,
                         "sup": r["sup"], "res": r["res"]})
    counts = {k: len(v) for k, v in out.items()}
    OUT.write_text(json.dumps({"asof": d["asof"], "built": d["built"], "universe": d["count"],
                               "counts": counts, "setups": out, "mine": mine}, indent=1))
    print("insights:", counts)


if __name__ == "__main__":
    main()
