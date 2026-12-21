# Quant Lab

## Overview
A modular quantitative research and backtesting platform for equity markets.

## Architecture
- Data ingestion
- Feature engineering
- Strategy signals
- Backtesting engine
- Performance metrics
- Visualization

## Roadmap
- [x] Data loading & exploration
- [ ] Backtesting engine v1
- [ ] Risk metrics
- [ ] Multi-asset portfolios
- [ ] ML-based strategies

## Futures and forex engines (in progress)

Two isolated engines are being added on top of the research backtester:

- `quant_lab.core`: shared `Bar`/`Signal` models, the `BaseStrategy.on_bar(bar, state) -> Signal` contract, time windows and risk-based sizing math.
- `quant_lab.futures`: CME futures (MES, MNQ, MGC, 6E) contract specs, Globex/RTH sessions and risk limits.
- `quant_lab.forex`: spot FX pair specs (pip size, pip value conversion, swaps), UTC session windows and risk limits.

`futures` and `forex` never import each other. See `docs/milestone-1-audit.md` `docs/milestone-2-futures.md` (futures backtester, strategies, walk-forward and Monte Carlo) `docs/theory/milestone-3-forex.md` (forex engine, with the theory and maths behind it) and `docs/theory/milestone-4-live-bots.md` (live bots: paper broker, brackets, state machine, crash recovery, breakers, OANDA and IB adapters). Run the bots with `python run_futures_bot.py` and `python run_forex_bot.py` (paper by default; `--help` for brokers).

**Dashboard:** `pip install -e ".[dashboard]"` once, then `python run_dashboard.py` opens a local web page to start/stop the bots and watch their state, positions, signals, orders, rejections and P&L, and to read the HTML backtest reports. See `docs/theory/milestone-4b-dashboard.md`.

**On your phone:** `python run_dashboard.py --phone` runs a read-only, password-protected copy on port 8502 with an Overview of every bot and the memecoin collector; `tailscale serve --bg 8502` makes it reachable from your phone only. See `docs/theory/phone-dashboard.md`.

## Current Results
(Coming soon)

## How to Run

```bash
pip install -e ".[dev]"
pytest
```
