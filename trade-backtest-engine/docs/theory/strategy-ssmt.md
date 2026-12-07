# Strategy test: Sequential SMT (ES vs NQ, consecutive quarters)

**Verdict: no edge.** Every one of the 48 settings lost money after costs on
10 years of ES and NQ futures. Only a quarter of them made money even before
costs, and none did on Dow vs S&P. The setting walk-forward picked every
time did no better than the same trades at **random minutes**. Divergence
also did little better than a plain sweep where both indices broke the
level. Q3 to Q4 was not the strongest pair. The "SMT before the news"
version wasn't different from other days either.

Code: `src/quant_lab/futures/ssmt.py` (rules and trade simulator),
`ssmt_lab.py` (the test), `tests/futures/test_ssmt.py`. Report on Praise's
PC: `%TEMP%\ql-lse\trade-backtest-engine\reports\ssmt_lse.html` (44 seconds
to run).

---

## 1. The idea in plain words

Praise's TikToks from @apollommxm (4 Dec) teach "Sequential SMT", based on ICT
quarterly theory:

* Time runs in cycles: a day, a 6-hour session, 90 minutes. Each cycle splits
  into **four equal quarters**. In New York time the day's quarters are Asia
  (18:00), London (00:00), NY AM (06:00) and NY PM (12:00), and NY AM's
  90-minute quarters start at 06:00, 07:30, 09:00 and 10:30.
* Compare each quarter **only with the one just before it**. If NQ takes
  out the previous quarter's low but ES doesn't (or the other way round), the
  sell-off isn't confirmed, so buy the reversal. At the highs, sell.
* Q3 to Q4 is said to work best, and you should only trade with the
  higher-timeframe bias.
* The second TikTok says the divergence shows up in the 90 minutes before
  big news (CPI or jobs at 08:30 New York) and predicts the move after it.

## 2. The rules as equations

Take quarter `q` of a cycle, with the previous quarter's lows `L_NQ`, `L_ES`.
Let `low_X(t)` be market X's lowest low in quarter `q` up to minute `t`.

```
NQ swept at t:   low_NQ(t) < L_NQ
ES held at t:    low_ES(t) ≥ L_ES
bullish SSMT at the first minute t where exactly one market has swept
```

* **Entry:** the next minute's open (`now`), or once the market that swept
  closes back above its level while the other still holds (`confirm`).
* **Which index:** the one that swept, or the one that held.
* **Stop (buy):** `min(L_X, low_X(t)) − 0.1 × ATR_X`, where ATR is the
  average daily range of the previous 14 days. For the index that swept, that
  is just under the sweep. For the one that held, it's just under the level it
  held.
* **Target:** `entry + 2 × risk`, or the other side of the previous quarter
  (`H_X`). A range target worth less than 0.5R skips the trade.
* **Exit:** target, stop, after one quarter's length, or at the end of the
  cycle. At most one trade per quarter.
* **Bias filter:** only buy if the previous higher cycle (week for the
  daily cycle, day for sessions, session for 90 minutes) closed up, and only
  sell if it closed down.
* **Costs:** one tick plus $4.50 a round trip, in R: `cost_R = cost_points /
  risk_points`. ES costs 0.34 points, NQ 0.475 and YM 1.9.

**Worked example.** In the 09:00-10:30 90-minute cycle, Q1 (09:00-09:22) has
lows NQ 21,050 and ES 6,010. At 09:31 NQ trades 21,046 but ES's low so far is
6,012. That's a bullish SSMT. Trading NQ ("swept") with the `now` entry, you
buy at 09:32's open, say 21,049. NQ's ATR is 300, so the stop is
21,046 − 30 = 21,016. Risk is 33 points and the target is 21,049 + 66 =
21,115. Costs are 0.475 / 33 = 0.014R. If neither level is hit, the trade
closes at about 09:54, one quarter later.

## 3. The grid

cycle (day, session, 90m) × entry (now, confirm) × index (swept, held) ×
target (2R, range) × bias (off, on) = **48 settings**. The data is ES and NQ
1-minute futures from London Strategic Edge, from Dec 2016 to Dec 2026: 3.5
million minutes in common.

## 4. Results

| | |
|---|---|
| Walk-forward Sharpe (unseen years) | −1.02 |
| Naive best / median / all-settings blend | −0.59 / −2.24 / −6.15 |
| Deflated Sharpe | 0.00 |
| PBO | 0.00 (the same losing setting wins every split) |
| Settings profitable before costs | 12 of 48 (all 90-minute) |
| Settings profitable after costs | 0 of 48 |

Walk-forward picked the same setting in all five windows: daily cycle,
confirm entry, trade the index that **held**, 2R target, bias on. It made
2,522 trades over 10 years (about 5 a week).

**Baselines for that setting:**

| Version | Trades | Avg R at mid | Avg R after costs |
|---|---|---|---|
| SSMT (frozen) | 2,522 | −0.013 | −0.046 |
| Same trades at random minutes (30 seeds) | 2,522 | −0.002 | −0.035 |
| Sweeps where both indices broke (no SMT) | 2,910 | −0.024 | −0.063 |
| Coin-flip direction (30 seeds) | 2,522 | −0.028 | −0.061 |
| Every trade reversed | 2,522 | −0.036 | −0.070 |
| Random quarter pairs (Q1 vs Q3, Q2 vs Q4) | 1,268 | −0.032 | −0.057 |
| Same rules, Q2→Q3 and Q3→Q4 only | 1,710 | −0.014 | −0.044 |
| Buys only | 1,379 | +0.038 | +0.004 |
| Sells only | 1,143 | −0.075 | −0.107 |
| Bias filter off | 5,147 | −0.026 | −0.060 |

The SSMT trades did worse than random minutes (they beat only 40% of the 30
seeds). Divergence beat "both swept" by about 0.01R, well within noise. The
buys-versus-sells split is the index uptrend again (lesson 7): the bias
filter helped a little mostly because it lets through more buys.

**Is Q3 to Q4 the strongest?** No.

| Cycle | Q1→Q2 | Q2→Q3 | Q3→Q4 |
|---|---|---|---|
| Day (R at mid) | −0.011 | −0.012 | −0.017 |
| Session | −0.012 | −0.007 | −0.030 |
| 90 minutes | −0.005 | +0.002 | +0.000 |

(These use the frozen setting's choices for each cycle.)

**Untouched pair, Dow vs S&P (YM vs ES):** 0 of 48 settings make money after
costs (22 before). The frozen setting: −0.015R at mid, −0.054R after costs.

**Before the news (07:00-08:30 New York, held to 09:30 at most):**

| | Trades | Avg R at mid | Avg R after costs | Win |
|---|---|---|---|---|
| CPI and jobs-report days | 365 | +0.028 | −0.019 | 39% |
| Every other weekday | 3,253 | +0.011 | −0.039 | 45% |

An SSMT showed up before 08:30 on 87% of news days and 83% of other days, so
it isn't special to news. Its direction matched the 08:30-09:00 move on 48% of
news days, which is a coin flip. The +0.028R has a standard error of about
0.07R over 365 trades, so it's noise.

## 5. Reading this honestly

* **The pattern is everywhere, so it can't be special.** In a 90-minute cycle,
  one index breaks the previous quarter's level before the other in most
  quarters. That's 7,000 signals a year. Two correlated random walks do the
  same, because they never move in exact lockstep.
* **The 90-minute settings were slightly positive before costs** (+0.01 to
  +0.02R). The same rules made about +0.01R on two simulated random walks
  while the lab was being tested. Most likely that's a quirk of fills and
  1-minute bars, not an edge. Either way, costs are about 0.05R.
* **What it doesn't test:** discretionary filters such as "only at key
  levels" or "only after a displacement candle". Any rule that can be written
  down can be added to `ssmt.py` and run again in under a minute.

## 6. Pitfalls this test avoids

* **The random-time baseline must be blind to the future.** The first version
  drew the random minute from the signal's own quarter. On a random walk that
  made SSMT look 0.06R better than chance. A buy drawn *before* the signal
  "knows" price is about to fall to the sweep low, so it loses. The fixed
  version draws a random minute from a random cycle's quarter with the same
  number, and scales the stop and target distances by ATR. On the random walk
  the gap disappeared (step 6 of the review guide).
* **Look-ahead in the signal:** the running low only uses minutes up to `t`,
  and the trade enters at `t + 1`.
* **Same-bar ambiguity:** a bar that touches both the stop and the target
  counts as a loss. Real, coin and reversed trades all get this, and random
  trades too.
* **Daylight saving:** quarters are in New York wall-clock time, so 09:00 is
  09:00 all year.

## 7. Self-check questions

1. Why would two random walks that are 85% correlated still show an "SMT"
   in most quarters?
2. A random-time baseline that draws minutes from the signal's own quarter
   makes the real signal look better. Why?
3. Costs are `cost_points / risk_points` in R. Why does a 90-minute cycle with
   tight stops pay so much more in R than the daily cycle?

---

## How to review this PR

This PR also holds the rerun write-up (`rerun-lse-futures.md`). For the SSMT
part:

1. **Rules:** read `src/quant_lab/futures/ssmt.py`. `quarters` maps minutes
   to quarters, `sweep_events` finds the first break of the previous
   quarter's level per index and side, `pick` keeps the earliest signal per
   quarter, `build_trades` sets the entry, stop and target, and `simulate`
   walks the 1-minute bars.
2. **Tests:** `python -m pytest tests/futures/test_ssmt.py` checks the quarter
   boundaries (winter and summer), divergence vs both sweeping, the confirm
   entry, stop and target levels, the stop-first rule and the random-time
   distances.
3. **Numbers:** compare section 4 with the console output in the PR
   description.
4. **Strategy log:** `python log_strategy.py list` shows `smt-quarterly` as
   No edge. `python log_strategy.py check` passes.
5. **Optional rerun** (under a minute): `python ssmt_lab.py --data-dir
   data/lse` after `lse_convert.py`, with `data/macro/calendar.csv` for the
   news sub-test.
6. **Random-walk check:** run the lab on two simulated correlated random
   walks. The frozen setting and its random-minute baseline should agree
   within noise.
