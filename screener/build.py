"""
Nightly builder for the trend-line screener.

1. Builds the US stock universe from NASDAQ Trader symbol files (free).
2. Downloads ~14 months of daily bars with yfinance (free).
3. Keeps liquid common stocks (price >= MIN_PRICE, 20d avg $ volume >= MIN_DOLLAR_VOL)
   plus the EXTRA_TICKERS (always included).
4. Computes MAs, RSI 14, ATR 14 and the best rising-support / falling-resistance
   trend line over the last 6 months.
5. Writes docs/data.json for the static web page (GitHub Pages).

Run:  python screener/build.py              (full run, needs internet)
      python screener/build.py --sample     (synthetic data, offline test)
"""
from __future__ import annotations

import io
import json
import math
import re
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from trendlines import best_lines, rsi_wilder, atr_wilder

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "data.json"

MIN_PRICE = 5.0
MIN_DOLLAR_VOL = 10_000_000      # 20-day average close*volume
MA_LIST = [10, 20, 21, 50, 100, 150, 200]
LOOKBACK = 126                   # ~6 months of trading days for trend lines + sparkline
HISTORY_DAYS = 430               # calendar days to download (enough for MA 200 + 6m)
CHUNK = 150
SLIP_MAX_PCT = 1.0               # a one-day close up to this % below an MA does not reset "days since cross"
EXTRA_TICKERS = ["SOXL", "TQQQ", "NVDL", "BITU", "SQQQ", "NBIS", "SPY", "QQQ"]

NASDAQ_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
BAD_NAME_RE = re.compile(r"\b(warrants?|rights?|units?|preferred|depositary shares?|notes due|debentures?|"
                         r"acquisition corp(oration)?|etns?|exchange traded notes?|inverse|leveraged|[123]x)\b|\d%", re.I)


def _fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def load_market_caps() -> dict[str, float]:
    """Market cap (USD) for every US-listed stock from Nasdaq's free screener API (one request).
    Returns {} on any failure - the site then shows '-' instead of a market cap."""
    url = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=25&offset=0&download=true"
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
            "Accept": "application/json, text/plain, */*", "Accept-Language": "en-US,en;q=0.9"})
        with urllib.request.urlopen(req, timeout=60) as r:
            j = json.loads(r.read().decode("utf-8", "replace"))
        caps = {}
        for row in (j.get("data") or {}).get("rows") or []:
            sym = (row.get("symbol") or "").strip().replace("/", "-").replace(".", "-")
            try:
                mc = float(str(row.get("marketCap") or "").replace(",", ""))
            except ValueError:
                continue
            if sym and mc > 0:
                caps[sym] = mc
        print(f"market caps: {len(caps)}", flush=True)
        return caps
    except Exception as e:
        print(f"market caps unavailable: {e}", flush=True)
        return {}


def load_universe() -> dict[str, str]:
    """Return {yahoo_symbol: company name} for US-listed common stocks."""
    names: dict[str, str] = {}
    nas = pd.read_csv(io.StringIO(_fetch(NASDAQ_URL)), sep="|", dtype=str)
    nas = nas[(nas["Test Issue"] == "N") & (nas["ETF"] == "N")]
    for sym, name in zip(nas["Symbol"], nas["Security Name"]):
        names[sym] = name
    oth = pd.read_csv(io.StringIO(_fetch(OTHER_URL)), sep="|", dtype=str)
    oth = oth[(oth["Test Issue"] == "N") & (oth["ETF"] == "N")]
    for sym, name in zip(oth["ACT Symbol"], oth["Security Name"]):
        names[sym] = name
    clean: dict[str, str] = {}
    for sym, name in names.items():
        if not isinstance(sym, str) or not isinstance(name, str):
            continue
        if "File Creation" in sym or "$" in sym or len(sym) > 6:
            continue
        if BAD_NAME_RE.search(name):
            continue
        ysym = sym.replace(".", "-")
        short = name.split(" - ")[0].replace(" Common Stock", "").replace(" Class A", " Cl A").strip()
        clean[ysym] = short[:60]
    return clean


def download(tickers: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    start = (datetime.now(timezone.utc) - timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%d")
    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), CHUNK):
        batch = tickers[i:i + CHUNK]
        for attempt in range(3):
            try:
                df = yf.download(batch, start=start, interval="1d", group_by="ticker",
                                 auto_adjust=False, threads=True, progress=False)
                break
            except Exception as e:  # network hiccup / rate limit
                print(f"  batch {i} attempt {attempt + 1} failed: {e}", flush=True)
                time.sleep(10 * (attempt + 1))
        else:
            continue
        for t in batch:
            try:
                sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
            except KeyError:
                continue
            sub = sub.dropna(subset=["Close"])
            if len(sub) >= 60:
                out[t] = sub[["Open", "High", "Low", "Close", "Volume"]].copy()
        print(f"  downloaded {min(i + CHUNK, len(tickers))}/{len(tickers)} -> {len(out)} with data", flush=True)
        time.sleep(1.5)
    return out


def r2(x) -> float | None:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), 2)


def run_with_slip(close: np.ndarray, ma_s: np.ndarray) -> tuple[int, int]:
    """Days above the MA, forgiving ONE single-day close below it (by at most SLIP_MAX_PCT).

    Returns (days, slip): days since the cross including the slip day, and how many trading
    days ago the slip was (1 = yesterday, 0 = none). (0, 0) when the last close is not above.
    """
    days, slip, k = 0, 0, len(close) - 1
    while k >= 0 and np.isfinite(ma_s[k]):
        if close[k] <= ma_s[k]:
            ok = (days > 0 and slip == 0 and k > 0 and np.isfinite(ma_s[k - 1])
                  and close[k - 1] > ma_s[k - 1]
                  and (1 - close[k] / ma_s[k]) * 100 <= SLIP_MAX_PCT)
            if not ok:
                break
            slip = days
        days += 1
        k -= 1
    return days, slip


def analyse(sym: str, name: str, df: pd.DataFrame, extra: bool) -> dict | None:
    close = df["Close"].to_numpy(float)
    high = df["High"].to_numpy(float)
    low = df["Low"].to_numpy(float)
    vol = df["Volume"].to_numpy(float)
    n = len(close)
    if n < 60 or not np.isfinite(close[-1]):
        return None
    price = close[-1]
    dollar_vol = float(np.nanmean(close[-20:] * vol[-20:]))
    if not extra and (price < MIN_PRICE or dollar_vol < MIN_DOLLAR_VOL):
        return None

    mas = {}
    for m in MA_LIST:
        mas[str(m)] = r2(close[-m:].mean()) if n >= m else None
    rsi = rsi_wilder(close, 14)
    atr = atr_wilder(high, low, close, 14)

    w = min(LOOKBACK, n)
    sup, res = best_lines(high[-w:], low[-w:], close[-w:], atr[-w:])

    # moving-average state: distance, days since the last cross, 10-day slope, today's low vs MA
    mx = {}
    for m in MA_LIST:
        if n < m + 12:
            continue
        ma_s = pd.Series(close).rolling(m).mean().to_numpy()
        above = close > ma_s
        valid = np.isfinite(ma_s)
        run = 0
        for k in range(n - 1, -1, -1):
            if not valid[k] or above[k] != above[-1]:
                break
            run += 1
        prev = 0                                              # length of the run before the current one
        for k in range(n - 1 - run, -1, -1):
            if not valid[k] or above[k] == above[-1]:
                break
            prev += 1
        days2, slip = run_with_slip(close, ma_s)
        mx[str(m)] = {
            "d": r2((price / ma_s[-1] - 1) * 100),            # % above (+) / below (-) the MA
            "x": run if above[-1] else -run,                  # +k: above for k days, -k: below for k days
            "sl": r2((ma_s[-1] / ma_s[-11] - 1) * 100),       # MA change over 10 days, %
            "lo": r2((low[-1] / ma_s[-1] - 1) * 100),         # today's low vs MA, %
            "pr": prev,                                       # days spent on the other side before the cross
        }
        if slip:
            mx[str(m)]["x2"] = days2                          # days since the cross, ignoring a one-day slip
            mx[str(m)]["sg"] = slip                           # the slip was this many trading days ago

    def ret(k):
        return r2((price / close[-1 - k] - 1) * 100) if n > k else None
    vol20 = float(np.nanmean(vol[-21:-1])) if n > 21 else float("nan")

    step = 1
    spark = [round(float(c), 2) for c in close[-w::step]]
    return {
        "s": sym,
        "n": name,
        "p": r2(price),
        "c": r2((price / close[-2] - 1) * 100) if n > 1 else None,
        "ma": mas,
        "mx": mx,
        "r5": ret(5),
        "r20": ret(20),
        "vr": r2(vol[-1] / vol20) if vol20 and np.isfinite(vol20) and vol20 > 0 else None,
        "hi": r2((price / np.nanmax(high[-252:]) - 1) * 100),   # % below the 52-week high
        "rsi": r2(rsi[-1]),
        "atr": r2(atr[-1]),
        "dv": round(dollar_vol / 1e6, 1),
        "sup": sup,
        "res": res,
        "sp": spark,
        "x": 1 if extra else 0,
    }


def sample_data() -> tuple[dict[str, str], dict[str, pd.DataFrame]]:
    """Synthetic stocks with known trend lines, for offline testing."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range(end=datetime.now().date(), periods=300)
    names, data = {}, {}
    for k in range(40):
        t = np.arange(300)
        base = 50 + 0.08 * t * (1 if k % 2 == 0 else -1) + 8 * np.sin(t / (9 + k % 5))
        noise = rng.normal(0, 0.6, 300).cumsum() * 0.15
        close = np.maximum(base + noise + 60, 6)
        high = close + rng.uniform(0.2, 1.2, 300)
        low = close - rng.uniform(0.2, 1.2, 300)
        df = pd.DataFrame({"Open": close, "High": high, "Low": low, "Close": close,
                           "Volume": rng.uniform(5e5, 3e6, 300)}, index=idx)
        sym = f"TST{k:02d}"
        names[sym], data[sym] = f"Synthetic {k}", df
    return names, data


def main() -> None:
    sample = "--sample" in sys.argv
    t0 = time.time()
    caps: dict[str, float] = {}
    if sample:
        names, data = sample_data()
    else:
        caps = load_market_caps()
        names = load_universe()
        print(f"universe: {len(names)} symbols", flush=True)
        tickers = sorted(set(names) | set(EXTRA_TICKERS))
        for e in EXTRA_TICKERS:
            names.setdefault(e, e + " (ETF)")
        data = download(tickers)

    rows = []
    last_date = None
    for sym, df in data.items():
        try:
            row = analyse(sym, names.get(sym, sym), df, sym in EXTRA_TICKERS)
        except Exception as e:
            print(f"  {sym}: {e}", flush=True)
            continue
        if row:
            rows.append(row)
            d = df.index[-1]
            if last_date is None or d > last_date:
                last_date = d
    rows.sort(key=lambda r: -r["dv"])
    for i, r in enumerate(rows, 1):
        r["rk"] = i  # rank by liquidity (the "#" column)
        mc = caps.get(r["s"])
        r["mc"] = round(mc / 1e9, 3) if mc else None   # market cap in $ billions

    if not sample and len(rows) < 500:
        # Yahoo throttled or failed: keep yesterday's file instead of publishing a broken one
        sys.exit(f"only {len(rows)} stocks built - keeping the previous data.json")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "asof": last_date.strftime("%Y-%m-%d") if last_date is not None else None,
        "built": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "count": len(rows),
        "lookback": LOOKBACK,
        "mas": MA_LIST,
        "rows": rows,
    }
    OUT.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {len(rows)} stocks to {OUT} ({OUT.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
