# Strategy test: gold RSI + rising standard deviation (1-15 minutes)

**Verdict: no edge.** None of the 18 settings made money after the spread on
8 years of OANDA gold candles. Before the spread, the best of them
broke even (+0.007R a trade). Rising standard deviation added nothing: RSI
alone did the same, and the best setting beat random entry times by only a
hair. On a $2.5k prop account at 0.03 lots, every version lost about $60-75 a
month.

Code: `src/quant_lab/forex/rsi_std.py` (rules and simulator), `rsi_std_lab.py`
(the test), `tests/forex/test_rsi_std.py`. Report on Praise's PC:
`%TEMP%\ql-lse\trade-backtest-engine\reports\rsi_std.html` (49 seconds).

---

## 1. The idea

Praise trades gold by hand like this: RSI spiking towards or above 70 while
the standard deviation (STD) of price is rising means buy. RSI falling while
the STD rises means sell. Trades last minutes, with stops of about $5-8 and a
target around 1.5R.

The reasoning: rising STD means volatility is expanding, so a strong RSI move
should be the start of a push, not an overstretched market.

## 2. The rules as equations

On closed bars of 1, 5 or 15 minutes (mid prices):

```
RSI_t   = 100 − 100 / (1 + avg_gain / avg_loss)      (Wilder, 14 bars)
STD_t   = standard deviation of the last N closes     (N = 20 or 50)
rising  = STD_t > STD_{t−3}
buy     : RSI_{t−1} < L ≤ RSI_t        and rising     (L = 60, 65, 70)
sell    : RSI_{t−1} > 100−L ≥ RSI_t    and rising
```

* Market entry at the next bar's open: buys pay the ask, sells hit the bid.
* Stop 1 × ATR(14) of that timeframe, target 1.5 × the stop, out after 60
  minutes. One trade at a time.
* The stop is checked before the target on every bar (pessimistic).

## 3. Why the spread decides this

A trade's cost in R is the spread divided by the stop distance:

```
cost_R = spread / stop
```

Gold's median OANDA spread was $0.35. A 1-minute ATR is often about $0.50, so
a 1-minute trade starts about 0.65R behind. That's exactly what the test
found: 1-minute settings lost about 0.67R a trade, and only 13% won.

| Timeframe | Typical stop (1 ATR) | Spread in R | R after spread (all settings) |
|---|---|---|---|
| 1 minute | ~$0.5 | ~0.65R | −0.66 to −0.67 |
| 5 minutes | ~$1 | ~0.33R | −0.33 to −0.37 |
| 15 minutes | ~$2 (more in 2025-26) | ~0.17R | −0.16 to −0.21 |

**Worked example.** Gold is at $2,650 and the 15-minute ATR is $2.10. A buy
signal fills at the ask, $2,650.20. The stop is at $2,648.10 and the target at
$2,653.35. Before anything moves, the $0.35 spread is already 0.17R of the
$2.10 risk. To break even at a 1.5R target you need to win `1 / 2.5 = 40%` of
trades before costs, and about 47% after them. The setup won 36%.

## 4. Results

**Grid (18 settings, Dec 2018 to Dec 2026):**

| | |
|---|---|
| Walk-forward Sharpe | −3.84 |
| Deflated Sharpe | 0.00 |
| PBO | 0.00 (the same losing setting wins every window) |
| Settings positive before the spread | 1 of 18 (+0.007R) |
| Settings positive after the spread | 0 of 18 |

Walk-forward picked 15 minutes, RSI 70, STD 50 in every window.

**Baselines for that setting:**

| Version | Trades/yr | Avg R at mid | Avg R after spread |
|---|---|---|---|
| RSI 70 + rising STD (frozen) | 505 | +0.007 | −0.161 |
| Random bars, same count (30 seeds) | 487 | −0.002 | −0.187 |
| Coin-flip direction, same bars | 502 | +0.001 | −0.170 |
| Every trade reversed | 497 | −0.001 | −0.174 |
| RSI cross, no STD filter | 609 | +0.002 | −0.167 |
| RSI cross with *falling* STD | 106 | −0.014 | −0.190 |
| Buys only | 273 | +0.023 | −0.146 |
| Random buys, same count | 267 | +0.008 | −0.177 |
| Sells only | 232 | −0.013 | −0.179 |

The real setting beat 70% of the random-bar runs, but the gap is 0.009R. With
4,178 trades, the standard error of the mean is about 0.02R, so the gap is
noise. Dropping the STD filter changed almost nothing. Buys did better than
sells because gold rose from about $1,250 to over $4,000 in these years.

**By year** (R after spread): every year lost. 2024 (−0.05R) and 2025
(−0.02R) came closest, during gold's strongest trend.

**By session:** no session made money after the spread. New York was the
worst at mid (−0.013R).

## 5. On Praise's prop account

At 0.03 lots (3 oz), stopping gold for the day after a $25 loss:

| Stop | Avg $ risk | R after spread | $ / month | Worst day | Days at the limit |
|---|---|---|---|---|---|
| $2 price move | $6 | −0.29 | −$75 | −$48 | 2% |
| $6 price move | $18 | −0.10 | −$67 | −$125 | 12% |
| 1 × ATR (15 min) | $12 | −0.16 | −$59 | −$225 | 11% |

"Worst day" is without the limit. With it, trading stops once gold is down
$25 for the day, though the trade that crosses the line still counts.

A wider stop cuts the spread's share (−0.29R with $2, −0.10R with $6) but
doesn't create an edge. It only loses less per trade.

## 6. Rules Praise could follow

None of the versions tested makes money, so there are no rules to trade this
for profit. If Praise keeps trading gold by hand on the prop account, these
limit the damage and keep the record honest:

1. **Don't trade 1-minute or 5-minute signals.** The spread alone costs
   0.3-0.65R a trade there.
2. **Keep stops at $6 or more of price** (about $18 at 0.03 lots). Smaller
   stops make the spread a bigger share of each trade.
3. **Stop for the day after two losses.** Two $18 losses already pass the $25
   gold limit.
4. **Log every trade** (time, direction, RSI, stop, result). After 100
   trades we can test Praise's discretion against these mechanical rules. If
   Praise's picks do better than the rules, the edge is in the judgement, and
   that judgement can be studied.

## 7. Self-check questions

1. Gold's spread is $0.35 and your stop is $1.50. What does each trade cost
   in R, and what win rate do you need at a 1.5R target to break even?
2. Why does a falling-STD version that also loses tell us the STD filter
   isn't what's missing?
3. Why do buys look better than sells in 2018-2026, and why doesn't that
   make them an edge?

---

## How to review this PR

1. **Rules:** `src/quant_lab/forex/rsi_std.py`: `rsi`, `signals` (cross plus
   rising STD), `simulate` (ask/bid fills, stop first, one trade at a time,
   60-minute exit), `daily_dollars` (the $25 day limit).
2. **Tests:** `python -m pytest tests/forex/test_rsi_std.py` (6 tests).
3. **Numbers:** compare sections 4-5 with the console output in the PR.
4. **Strategy log:** `python log_strategy.py list` shows `gold-rsi-std` as
   No edge. `python log_strategy.py check` passes.
5. **Rerun:** `python fetch_forex_history.py --pairs XAU_USD --granularity
   M1,M5,M15 --days 2920`, then `python rsi_std_lab.py`.
