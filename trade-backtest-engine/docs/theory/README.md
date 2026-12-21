# Quant Lab theory notes

A teaching companion to the code. Each chapter explains the ideas behind what
has been built (intuition first, then the maths, a worked example, common
pitfalls and self-check questions) and points to the file where each idea
lives.

| Chapter | Covers |
|---|---|
| [0. How to review a pull request](00-how-to-review-a-pr.md) | A four-pass review method and a checklist for quant code |
| [1. Foundations](01-foundations.md) | Simple vs log returns, the bar-by-bar loop, next-bar fills, look-ahead bias, futures ticks and point value, fees, slippage, margin, sessions, continuous contracts and rolls |
| [2. Risk and sizing](02-risk-and-sizing.md) | Fixed-fractional sizing, R-multiples, expectancy, the 1.5R scale-out, circuit breakers |
| [3. Indicators and strategies](03-indicators-and-strategies.md) | EMA, Wilder smoothing, ATR, Donchian, Keltner, ADX, RSI(2), anchored VWAP and bands, ATR percentile; Trend Momentum, VWAP Reversion, ORB, the regime hybrid |
| [4. Measuring and validating](04-measuring-and-validating.md) | Tear sheet metrics (CAGR, Sharpe, Sortino, Calmar, MaxDD, profit factor, expectancy), walk-forward optimisation, Monte Carlo reshuffling, overfitting |
| [5. Forex preview](05-forex-preview.md) | Pips, pip value conversion (GBP account), bid/ask, spreads, swaps, UK margin, for Milestone 3 |
| [Milestone 4b: bot dashboard](milestone-4b-dashboard.md) | Processes vs threads, stopping a process with signals (Ctrl+C / Ctrl+Break), SQLite WAL and read-only readers, Streamlit's rerun model, win rate, profit factor, equity curve and drawdown |
| [Phone dashboard](phone-dashboard.md) | Loopback vs open ports, private networks (Tailscale/WireGuard), defence in depth, constant-time password checks, HMAC remember keys, heartbeat liveness rules, cheap queries on a big SQLite file |
| [Milestone 5a: macro and event filters](milestone-5-macro-filters.md) | Point-in-time data and look-ahead, the economic calendar and daylight saving, carry and rate differentials, the DXY formula, COT positioning index, why filters can't create an edge (the √f effect), random-filter controls, block bootstrap p-values, multiple testing |
| [Milestone 5b: Donchian paper bot](milestone-5b-donchian-paper-bot.md) | Running the macro-filtered Donchian bot on OANDA practice, live filter checks and fail-open, the daily refresh job, why a separate sub-account, how long a paper test takes to mean anything (Sharpe standard error) |
| [Telegram trade alerts](telegram-alerts.md) | BotFather setup, producer/consumer queues and why alerts can't block the bot, retries and back-off, keeping tokens out of logs, sizing a copy at the same risk %, prop-firm daily and trailing loss limits in R |
| [Prop-account alerts](prop-account-alerts.md) | Lot sizing for a $2,500 Alpha Direct copy from the bot's own risk, rounding down, when to skip, daily/per-asset/trailing room as formulas, news windows and Friday closes |
| [Milestone 5c: volume profile ledges](milestone-5c-volume-profile-ledges.md) | Volume profiles from 1-minute bars, POC and value area, LVNs ("ledges"), 30-minute TPO and acceptance, single prints, SMT/ISMT divergence, turning a discretionary model into rules, random-level and random-direction controls, the how-to-review guide for that PR |
| [Milestone 5d: wider trend universe](milestone-5d-wider-trend-universe.md) | Where trades per week come from, the currency-exposure cap, correlation and the effective number of bets (N_eff), OANDA-style financing from policy rates, prop-firm trailing and daily loss rules, the "past winners" selection test, the how-to-review guide for that PR |
| [Gold RSI + rising STD](strategy-gold-rsi-std.md) | RSI and rolling standard deviation as equations, spread cost in R (`spread / stop`), break-even win rates, why a filter that changes nothing shows up in a no-filter baseline, rules to limit damage on a prop account |
| [Trade memory](strategy-trade-memory.md) | k-nearest-neighbour "similar past trades" filter as equations, a worked example, how a random walk caught a look-ahead bug, why a filter can't rescue negative-expectancy trades |
| [Gold overnight-range breakout](strategy-gold-overnight-breakout.md) | the "12 exact rules" as equations, a worked trade, why 15 trades a year can't confirm 11 tuned numbers, cherry-picked years vs walk-forward |
| [Copying Congress trades](strategy-congress-copy.md) | the STOCK Act filing delay, excess return over SPY, same-date random-stock baselines, what longer studies found |
| [Three SMC setups](strategy-smc-three.md) | sweep, supply/demand and retest as equations, why a 2R target nets zero without an edge, how spread eats tight stops |
| [ORB vs 12 EMA with a trailing stop](strategy-orb-ema-trail.md) | trailing stops as equations, why a wide trail equals a fixed target, always-long as the baseline that bites |
| [EMA9 / VWAP cross](strategy-vwap-ema9.md) | VWAP and EMA as equations, separating "when" from "which way", why prop-challenge simulations repeat a backtest's luck |
| [Quarterly theory / quarter sequence](strategy-quarter-sequence.md) | AMDX quarters as equations, shifted-clock baselines, why the best of 24 settings at t ≈ 2 is chance |
| [Powell model (leaked Powell notes)](strategy-powell-model.md) | London sweep bias, NY sweep + CISD, trailing stops; why a 5-point stop can't pay a 1.5-point spread |
| [Adaptive candle pattern (EUR/USD 1h)](strategy-adaptive-candle.md) | Ranking candle parts against the last 5 days, same-hour random baselines, a real but sub-spread signal |
| [Gold around US news](strategy-gold-news.md) | Follow vs fade the first move after CPI/NFP/PCE/FOMC, news spreads, same-clock-time baselines |
| [Intraday index momentum and gap fade](strategy-intraday-momentum.md) | Gao et al. (2018) last-half-hour momentum and the overnight gap fade as equations, local-time sessions across daylight saving, why a ~1 bp academic edge can't pay a CFD spread |
| [The dollar around the FX fixes](strategy-fx-fix-flow.md) | Krohn-Mueller-Whelan (2024) dollar drift into the ECB and London 4pm fixes, London-time windows across daylight saving, why a real 1.3 bp daily effect loses to a 1.5 bp spread |
| [Multi-asset trend on CFDs](strategy-multi-asset-trend.md) | Time-series momentum with vol sizing as equations, CFD funding vs futures, why financing on large notional turns a real signal negative |
| [Research anomalies, round 2](strategy-anomalies.md) | IBS and RSI(2) mean reversion, deciding before the close, turn of the month, volatility-managed exposure vs equal-leverage buy-and-hold, FX carry, pre-FOMC drift, why combining weak pieces didn't help |
| [Sequential SMT](strategy-ssmt.md) | Quarterly-theory cycles in New York time, SMT divergence as an equation, why a common pattern carries little information, a random-time baseline that doesn't peek at the future, costs in R with tight stops, the before-the-news sub-test |
| [Rerun on 10 years of ES/NQ futures](rerun-lse-futures.md) | Futures costs as a bid/ask, why 57 → 2,488 sessions shrinks error bars ~6.6x, a statistically real level effect that is still smaller than costs, what the rerun means for the ORB paper bot |
| [Strategy test: OTE pullback](strategy-ote.md) | Fractal swings and why they're confirmed late, the 62-79% Fibonacci entry and its reward-to-risk, limit-order fills, the random-depth baseline, the how-to-review guide for that PR |
| [Strategy test: ORB + 12 EMA filter](strategy-orb-ema.md) | The EMA as a trend filter and as a direction rule, why a 12-bar EMA at the open mostly measures the pre-market, why always-long is the baseline that matters for index strategies, the how-to-review guide for that PR |
| [Strategy test: HVN failed break](strategy-hvn-break.md) | Volume profile from candles (tick volume spread over each bar's range), HVNs as smoothed local maxima, rejection-wick rules, the random-level baseline, why tight stops make costs in R large, the how-to-review guide for that PR |
| [Strategy test: IFVG](strategy-ifvg.md) | Fair value gaps and inversions as rules, cost per trade in R (spread / stop), expectancy at mid vs after costs, coin-flip direction baselines, the how-to-review guide for that PR. Running results for every idea: [strategy scoreboard](../strategy-scoreboard.md) |
| [Strategy search tab](strategy-search-tab.md) | The dashboard's view of the strategy search, walk-forward Sharpe, deflated Sharpe and PBO in one page, the grade rules, recording results with `log_strategy.py`, the how-to-review guide for that PR |
| [ORB paper bot](orb-paper-bot.md) | Forward-testing one frozen setting, why not the best-looking one, the standard error of average R and how many trades it takes, comparing live fills with the backtest (`orb_compare.py`), the how-to-review guide for that PR. The backtest itself: [strategy-orb.md](strategy-orb.md) |
| [Gold paper bot](gold-paper-bot.md) | Why a $25 per-asset limit forces an hourly stop on gold (0.01 lot = 1 oz), the session-breakout rule, cost in R for tight stops, always-long and coin-flip baselines, why a break-even strategy almost surely breaks a 5% trailing limit (σ√n), the how-to-review guide for that PR |
| [Research: three AI trading papers](research-ai-trading-papers.md) | LLM trading agents (TradingAgents), RL plus FinBERT sentiment (HARLF), LLM alpha discovery; data-level vs model-level look-ahead, Sharpe error bars on short tests, best-of-k selection bias, daily vs annual Sharpe, what costs do to factor portfolios, the how-to-review guide for that PR |

Code paths are relative to `trade-backtest-engine/`. Chapters 1 to 4 describe
the Milestone 2 code (PR #2), so some linked files only exist on `main` once
that PR is merged.

**Suggested order:** chapter 0, then 1 to 4 while reviewing PR #2, then 5
before Milestone 3.
