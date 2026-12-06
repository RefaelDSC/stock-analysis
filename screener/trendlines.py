"""Indicators and trend-line detection (pure numpy, no network)."""
from __future__ import annotations

import numpy as np

PIVOT_K = 3            # bars on each side for an anchor pivot
TOUCH_K = 2            # bars on each side for counting touches
TOUCH_ATR = 0.5        # a pivot within 0.5 ATR of the line is a touch
BREAK_ATR = 0.5        # a close beyond the line by > 0.5 ATR is a break
WICK_ATR = 1.0         # before a break, wicks may not pierce the line by > 1 ATR
MIN_TOUCHES = 3
MAX_BREAK_DAYS = 20    # broken lines older than this are dropped
NEAR_ATR = 1.5


def rsi_wilder(close: np.ndarray, n: int = 14) -> np.ndarray:
    d = np.diff(close, prepend=close[0])
    up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    out = np.full(len(close), np.nan)
    if len(close) <= n:
        return out
    au, ad = up[1:n + 1].mean(), dn[1:n + 1].mean()
    for i in range(n + 1, len(close)):
        au = (au * (n - 1) + up[i]) / n
        ad = (ad * (n - 1) + dn[i]) / n
        out[i] = 100.0 if ad == 0 else 100 - 100 / (1 + au / ad)
    return out


def atr_wilder(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int = 14) -> np.ndarray:
    pc = np.roll(close, 1)
    pc[0] = close[0]
    tr = np.maximum(high - low, np.maximum(abs(high - pc), abs(low - pc)))
    out = np.full(len(close), np.nan)
    if len(close) <= n:
        return out
    a = tr[1:n + 1].mean()
    out[n] = a
    for i in range(n + 1, len(close)):
        a = (a * (n - 1) + tr[i]) / n
        out[i] = a
    return out


def pivots(x: np.ndarray, k: int, partial: bool = False) -> np.ndarray:
    """Indices where x is the minimum of the window [i-k, i+k].
    partial=True also accepts the last k bars with a truncated right side."""
    n = len(x)
    idx = []
    last_i = n if partial else n - k
    for i in range(k, last_i):
        lo, hi = i - k, min(n, i + k + 1)
        if x[i] <= x[lo:hi].min():
            if idx and i - idx[-1] <= 1:
                continue
            idx.append(i)
    return np.array(idx, dtype=int)


def _best_rising(lowv: np.ndarray, closev: np.ndarray, atr: np.ndarray) -> dict | None:
    """Best rising line under `lowv` (support). Resistance is found by passing negated highs."""
    n = len(lowv)
    anchors = pivots(lowv, PIVOT_K)
    touch_piv = pivots(lowv, TOUCH_K, partial=True)
    if len(anchors) < 2:
        return None
    t = np.arange(n)
    best, best_key = None, None
    for a in range(len(anchors)):
        i = anchors[a]
        for b in range(a + 1, len(anchors)):
            j = anchors[b]
            if j - i < 5:
                continue
            slope = (lowv[j] - lowv[i]) / (j - i)
            if slope <= 0:
                continue
            line = lowv[i] + slope * (t - i)
            seg = slice(i, n)
            viol = np.nonzero(closev[seg] < line[seg] - BREAK_ATR * atr[seg])[0]
            f = i + viol[0] if len(viol) else n          # first break bar (n = never)
            if f <= j:
                continue
            if f < n and (n - 1 - f) > MAX_BREAK_DAYS:
                continue
            # wicks before the break must respect the line
            if np.any(lowv[i:f] < line[i:f] - WICK_ATR * atr[i:f]):
                continue
            tp = touch_piv[(touch_piv >= i) & (touch_piv < f)]
            near = tp[np.abs(lowv[tp] - line[tp]) <= TOUCH_ATR * atr[tp]]
            touches, last = 0, -10
            for p in near:                                 # de-duplicate clustered pivots
                if p - last > 3:
                    touches += 1
                    last = p
            if touches < MIN_TOUCHES:
                continue
            intact = f == n
            key = (touches, int(intact), last, j - i)
            if best_key is None or key > best_key:
                best_key = key
                d = (closev[-1] - line[-1]) / atr[-1]
                if not intact:
                    st = "broke"
                elif abs(d) <= TOUCH_ATR:
                    st = "touch"
                elif d <= NEAR_ATR:
                    st = "near"
                else:
                    st = "hold"
                best = {
                    "st": st,
                    "d": round(float(d), 2),
                    "t": int(touches),
                    "bd": None if intact else int(n - 1 - f),
                    "i": int(i),
                    "y0": float(line[i]),
                    "y1": float(line[-1]),
                }
    return best


def best_lines(high, low, close, atr):
    atr = np.asarray(atr, float).copy()
    fill = np.nanmedian(atr) if np.isfinite(atr).any() else 1.0
    atr[~np.isfinite(atr) | (atr <= 0)] = fill
    sup = _best_rising(np.asarray(low, float), np.asarray(close, float), atr)
    res = _best_rising(-np.asarray(high, float), -np.asarray(close, float), atr)
    for ln, sign in ((sup, 1), (res, -1)):
        if ln:
            ln["y0"] = round(sign * ln["y0"], 2)
            ln["y1"] = round(sign * ln["y1"], 2)
    return sup, res
