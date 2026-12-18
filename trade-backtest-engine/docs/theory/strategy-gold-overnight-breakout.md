# Strategy test: gold overnight-range breakout ("12 exact rules")

**Verdict: weak, and not tradeable.** With the video's exact numbers, the
strategy made +0.03R a trade over 8 years of gold (118 trades, t = 0.24). That
is no better than random: it beat 67% of 1,000 random traders and lost to a
coin flip on direction. It lost 10.9R from 2019 to 2023, the years the
viewer's backtest didn't show, and made 14.5R from 2024 to 2026, the years it
did show. With settings picked fairly year by year (walk-forward), the Sharpe
was 0.15. Deflated Sharpe was 0.35 and PBO 0.42. The same rules lost money on
the Nasdaq and the S&P.

Code: `src/quant_lab/forex/overnight_breakout.py` (rules and simulator),
`overnight_lab.py` (the test), `tests/forex/test_overnight_breakout.py`
(6 tests). Runtime on Praise's PC: 10 seconds. Output: `reports/overnight.txt`.

---

## 1. The idea

A quantlabs TikTok (Dec 2026) showed a viewer's gold strategy as "12 exact
rules". It had a profit factor of 2.4 from 2024 to 2026, and it beat all 1,000
random traders. The video's point was that the backtest skipped earlier years,
and going back to 2020-2023 showed a −17.9R year in 2023. The four suspiciously
precise numbers (0.30, 3.4×, 0.82, 61) look like curve fitting.

## 2. The rules as equations

On M5 gold candles (UTC), each day:

```
H, L, W   = high, low, width of the 00:00-05:55 range
candle    = the 06:00 five-minute candle (o, h, l, c)
d         = sign(c − o)                                  (rule 3)
trend     = sign(close_{yesterday} − close_{61 days before})  must equal d   (rule 4)
body      = |c − o| / (h − l) ≥ 0.30                     (rule 5)
W         < 3.4 × median W of the last 20 days           (rule 6)
L ≤ c ≤ H                                                (rule 7, still inside)
position  = (c − L)/W for longs, (H − c)/W for shorts ≥ 0.82   (the "0.82")
entry     = stop order at H (long) or L (short), 06:05-12:00 UTC   (rule 9)
stop      = 0.75 × W from the fill                       (rule 10)
target    = 3 × stop                                     (rule 11)
lock      = once +2R is reached, stop moves to +1R       (rule 12)
exit      = 21:00 UTC at the latest
```

Rule 8 ("score 1+") was never explained, so it is left out. Rule 12 ("lock at
+2") could also mean "move the stop to breakeven at +2R". The difference only
matters for the few trades that reach +2R.

## 3. Worked example

The range from 00:00 to 05:55 is 2,650 to 2,660, so W = $10. The 06:00 candle
opens at 2,655 and closes at 2,659, with a high of 2,659.5 and a low of
2,654.5. It is green, so d = +1. Body = 4/5 = 0.8. Position = (2,659 − 2,650)/10
= 0.9. Gold is above its close from 61 days ago, so every filter passes.

A buy stop goes in at 2,660. The stop loss is 0.75 × 10 = $7.50 below the fill
(2,652.50), and the target is $22.50 above it (2,682.50). If gold gets to
2,675 (+2R), the stop moves up to 2,667.50 (+1R). The spread is about $0.35, so
each trade costs about 0.05R.

## 4. Results

| | Result |
|---|---|
| Grid of 243 settings around the exact numbers | WF Sharpe 0.15, DSR 0.35, PBO 0.42 (lab grade: Weak) |
| Exact rules, 2018-2026 | 118 trades, +0.030R net (+0.125R at mid), t 0.24 |
| 2019-2023 (not in his backtest) | 85 trades, −10.9R |
| 2024-2026 (his backtest years) | 33 trades, +14.5R, +0.44R a trade |
| 1,000 random traders, same count | exact rules beat 67% (the video's own rebuild said 100% for 2024-2026) |
| Random direction on the same days | exact rules beat 46%, so the direction rules add nothing |
| Every day, no filters | −0.071R, −82.5R in total |
| Nasdaq / S&P, exact rules | −0.096R / −0.066R a trade |

By year: 2019 −3.1R, 2020 +0.5, 2021 +8.6, 2022 −9.3, 2023 −7.7, 2024 +6.5,
2025 +0.8, 2026 +7.2. The video showed 2020 +3.5, 2021 +9.0, 2022 +11.7 and
2023 −17.9. Our 2021 and 2023 roughly match, but 2022 doesn't. The rules
weren't spelled out fully (the trend measure, rule 8, the lock), so the
reconstruction can't be exact.

**The tempting part:** settings with position 0.9 and a 0.5 or 1.0 stop made
+0.3 to +0.5R a trade (t ≈ 2). That is the best of 243 settings on 50-75
trades, and the walk-forward, which picks the setting each year using only
earlier years, didn't keep its edge (Sharpe 0.15). On pure random walks the
same grid's best setting also reached t ≈ 2, and its walk-forward Sharpe
ranged from −0.70 to +1.15 across four random seeds. So with only ~15 trades
a year, a walk-forward number this size is within noise.

## 5. Why it fails

* **Too few trades for 11 knobs.** About 15 trades a year means each year's
  result is ±1.5 × √15 ≈ ±6R of pure luck. A great 3-year stretch needs no
  edge at all.
* **The filters pick days, not direction.** Random directions on the same days
  did as well.
* **Gold's 2024-2026 rally.** Breakouts in the trend's direction did well in a
  strong trend. In 2022-2023, when gold went sideways, they lost.

## 6. Self-check questions

1. Why is "beat 1,000 random traders" weak evidence on 33 trades? (Out of
   many rule sets tried, some will beat random on a short sample. The test only
   counts on years nobody looked at.)
2. If every year's result is ±6R of noise, how many good years in a row would
   convince you? (Several years that were never used to choose the numbers.)
3. Why does a −0.071R "every day" baseline with +0.03R filtered not prove the
   filters help? (Random subsets of the same size averaged −0.04R and the 95th
   percentile was +0.22R, so +0.03R is ordinary.)

## How to review this PR

1. `src/quant_lab/forex/overnight_breakout.py`: check `build_days` (only bars
   opening before 06:00 build the range, and the trend uses yesterday's close),
   `mask` (rules 3-7 plus position), and `_trade` (stop first on ambiguous bars,
   only the stop checked on the fill bar, gap fills at the open).
2. `tests/forex/test_overnight_breakout.py`: a 3R winner, stop first, the
   spread missing a target that mid touches, the +2R → +1R lock, no fill after
   12:00, and the range filter.
3. `overnight_lab.py`: the grid, exact rules by year, baselines and holdouts.
4. Run it: `python -m pytest -q tests/forex/test_overnight_breakout.py`, then
   `python overnight_lab.py` (about 10 seconds), and compare with the table
   above.
