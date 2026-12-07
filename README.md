# Trend-line Screener

A free nightly screener for US stocks: trend lines (rising support / falling resistance), moving averages and RSI.

- **Data:** NASDAQ Trader symbol lists + daily bars from Yahoo Finance (`yfinance`).
- **Universe:** US common stocks with price ≥ $5 and 20-day average dollar volume ≥ $10M, plus the tickers in `EXTRA_TICKERS` (always included, marked "mine").
- **Schedule:** GitHub Actions, Mon–Fri at 21:17 UTC, writes `docs/data.json` and `docs/insights.json` (daily setups).
- **Site:** GitHub Pages serving `docs/`.

## Trend-line rules (`screener/trendlines.py`)

- Lines are fitted over the last 126 trading days (≈6 months) through two swing pivots (3 bars each side).
- Touch = a swing pivot within 0.5 × ATR(14) of the line; clustered pivots (≤3 bars apart) count once. Minimum 3 touches.
- Break = a close beyond the line by more than 0.5 × ATR. Broken lines are kept for 20 trading days.
- Status: Touching ≤ 0.5 ATR, Near ≤ 1.5 ATR, Holding beyond that, Broke ≤ 20d.
- The best line per side is the one with the most touches, then intact over broken, then the most recent touch.

Edit the constants at the top of the files to tune it. Run `python screener/build.py --sample` for an offline test.

## Cost

$0: standard GitHub-hosted runners are free in public repositories, and so is GitHub Pages.
