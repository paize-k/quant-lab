# Strategy test: EMA9 crossing session VWAP (algo.jan Instagram reel)

**Verdict: no edge.** Over 8 years of Nasdaq and S&P 5-minute candles, none of
the 16 settings made money after costs. The best one made +0.077R a trade
before costs and exactly 0.000R after them, with a 46% drawdown. Walk-forward
Sharpe was −0.40 and deflated Sharpe 0.00. In 2025 and 2026, the window the
reel showed, it made −4.2% and −0.1%. It lost on the untouched Dow and DAX.

Code: `src/quant_lab/forex/strategies/vwap_ema.py` (rules),
`vwap_ema_lab.py` (the test), `tests/forex/test_vwap_ema.py` (7 tests).
Runtime on Praise's PC: about 45 minutes. Output: `reports/vwap_ema.html`.

---

## 1. The idea

The reel (@algo.jan, reacting to @austin.daytrades) says: add VWAP anchored to
the session with source OHLC4, and a 9-period EMA. When they cross, follow the
EMA: long (calls) when EMA9 goes above VWAP, short (puts) when it goes below.
Stop when a candle breaks back through EMA9. Jan's automated version on MES
3-minute bars, about 2025–2026, showed +200%, profit factor 2.17, Sharpe 1.80,
174 trades, and an 86% simulated chance of passing a $50k prop challenge.

The intuition: VWAP is the day's average traded price. When the fast average
(EMA9) moves above it, buyers have taken control for the day, and momentum
tends to continue.

## 2. The rules as equations

On 5-minute bars (our finest index data; the reel used 3-minute bars):

```
typical price  P_i = (open + high + low + close) / 4
VWAP_t         = Σ v_i P_i / Σ v_i      over bars since the anchor
EMA9_t         = EMA9_{t−1} + 2/10 × (close_t − EMA9_{t−1})
d_t            = EMA9_t − VWAP_t
long  when d_{t−1} ≤ 0 < d_t        short when d_{t−1} ≥ 0 > d_t
```

`v_i` is OANDA's tick count (weight 1 if missing). The anchor is the cash open
(`session`) or the previous cash close (`extended`, close to the futures
session TradingView uses for MES).

* Entry: next bar's open. At most 1 or 3 trades a day, entries 09:30–15:30
  New York, flat by 16:00.
* Initial stop (defines 1R): beyond the signal bar's low/high (minus 0.1 bar
  ATR), or 1 bar ATR from the close.
* Exit: next open after a close back through EMA9 (`close`), or a stop that
  follows EMA9 every bar and only tightens (`ema_stop`). No target.

## 3. Worked example

S&P at 10:20. VWAP is 5,010, EMA9 was 5,009 and now 5,011: a long cross at a
close of 5,012. Bar ATR is 3, so with the ATR stop the stop is 5,009 (R = 3
points). With `ema_stop`, the stop is raised to EMA9 each bar: 5,011, 5,013,
5,016 as price climbs to 5,025. When price dips and hits 5,016, the trade
closes at +4 points = +1.3R.

The spread is about 0.5 points, about 0.17R on a 3-point risk. The best
setting averaged +0.077R before costs, so costs take all of it.

## 4. Results

| Version (discovery: NAS100 + SPX500, 8y) | Avg R at mid | Avg R after costs | Sharpe |
|---|---|---|---|
| Best: session VWAP, EMA stop, ATR stop, 1/day | +0.077 | −0.000 | −0.06 |
| Same crosses, random direction (30 seeds) | +0.060 | −0.015 | −0.23 |
| Random moments, side of EMA9 vs VWAP (30 seeds) | +0.014 | −0.054 | −0.87 |
| Long crosses only | | −0.027 | −0.38 |
| Every trade reversed | | | −0.51 |
| Dow (untouched) | −0.006 | −0.073 | −1.07 |
| DAX (untouched) | −0.003 | −0.105 | −1.16 |

* Walk-forward Sharpe −0.40, DSR 0.00, PBO 0.02, blend −1.14.
* By year (best setting, % at 0.5% risk per trade per index): 2018 +2.4,
  2019 −40.1, 2020 −4.7, 2021 −8.2, 2022 +4.4, 2023 −1.6, 2024 +43.7,
  2025 −4.2, 2026 −0.1.
* Session VWAP beat the futures-style anchor in every version. One trade a
  day beat three.

## 5. Why it fails

The cross does pick slightly better moments than chance: +0.077R vs +0.014R
for random entries. But most of that gain stays even when the direction is a
coin flip (+0.060R). That points to the timing, not the direction: crosses
happen when the market starts moving, and a trailing exit lets either side
ride a move. Either way the gain is smaller than the spread on stops this
tight. One great year (2024) and one terrible one (2019) dominate the total.

The reel's backtest covers about 18 months, has 174 trades, and doesn't show
its filters. A raw cross fires about twice a day per index, so Jan must have
filtered heavily. On our data, the same months were flat to negative. Prop
simulators like the one shown resample the same backtest trades, so an "86%
pass rate" just repeats the backtest's luck.

## 6. Self-check questions

1. Why compare with a coin flip at the same crosses, not just random times?
   (It separates "when" from "which way". Here most of the small gain survives
   the coin flip, so the direction call isn't doing the work.)
2. Why can a bootstrap prop-challenge simulation of a backtest give 86% when
   the strategy has no edge? (It resamples the same trades, so it inherits
   whatever luck those 174 trades had.)
3. What happens to costs in R when you switch from 5-minute to 3-minute bars?
   (Stops get tighter, so the same spread is a bigger share of R.)

## How to review this PR

1. `src/quant_lab/forex/strategies/vwap_ema.py`: the VWAP reset (cash open or
   previous close), OHLC4 weighting, the cross test on `d_{t−1}` and `d_t`,
   the two exits (close through EMA9, or the stop following EMA9 via
   `SignalAction.MODIFY`, only tightening), and the random-entry baseline.
2. `tests/forex/test_vwap_ema.py`: VWAP maths, a long on the upward cross
   that rides the rise, max trades and the short side, the EMA stop only
   tightening, random entries on the EMA side, and flat by the close.
3. `vwap_ema_lab.py`: the 16 settings, baselines, by-year line, holdouts.
4. Run it: `python -m pytest -q tests/forex/test_vwap_ema.py`, then
   `python vwap_ema_lab.py` (about 45 minutes), and compare with the table.
