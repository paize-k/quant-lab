# Strategy test: quarterly theory and the "quarter sequence" (ICT enigma TikTok)

**Verdict: no edge.** The video gives no rules, so I tested the standard
mechanical version of Daye's quarterly theory: Q2 sweeps one side of Q1's
range, so short (or buy) the reversal in Q3. Over 8 years of Nasdaq and S&P,
15 of 24 settings made a little money after costs. But choosing a setting
year by year (walk-forward) lost money (Sharpe −0.23), and the deflated
Sharpe was 0.01. The best setting was the day cycle on Wednesdays only, the
"Q3 + Q3" alignment. It made +0.27R a trade (t = 1.9). That's not
significant after trying 24 settings, and it was flat on the Dow, DAX and
gold. A clock 30 minutes off the official times did slightly better.

There is one small, consistent effect worth knowing about. A morning (06:00 to
12:00 New York) reversal of whichever side the overnight session swept is
slightly positive before costs in most settings. It's too small and too
irregular to trade.

Code: `src/quant_lab/forex/quarters.py` (rules and simulator),
`quarters_lab.py` (the test), `tests/forex/test_quarters.py` (5 tests).
Runtime on Praise's PC: a few minutes. Output: `reports/quarters.txt`.

---

## 1. The idea

A chronoscrt TikTok (Dec 2026) explains "quarter sequence" and "ICT's
enigma". Every cycle (year, month, week, day, session) splits into four
quarters with roles: accumulation, manipulation, distribution, and an X
factor (AMDX). You trade when the small cycle's quarter role lines up with
the big cycle's, e.g. a Q3 distribution on the 1-minute chart inside a Q3 on
the daily. It mentions the golden spiral and 0.618 for timing. It shows no
chart, rules or results, and the creator says on camera "don't believe
anything I say".

## 2. The rules as equations

Clocks in New York time. The day cycle runs 18:00 to 18:00, with 6-hour
quarters:

```
Q1 18:00-00:00   Q2 00:00-06:00   Q3 06:00-12:00   Q4 12:00-18:00
```

Each 6-hour block is a session cycle with 90-minute quarters. The week's
quarters are Monday to Thursday.

For one cycle, with Q1's range `[L1, H1]` and Q2's extremes `H2, L2`:

```
H2 > H1 and L2 ≥ L1  →  short at Q3's first open, stop = H2
L2 < L1 and H2 ≤ H1  →  long at Q3's first open,  stop = L2
otherwise            →  no trade
1R = |entry − stop|      (skip if under 0.05% of price)
exit = end of Q3 or Q4, or a 2R target if set
```

Alignment (the "Q3 + Q3"):

* `q3`: the cycle must be its parent's Q3. A session must be 06:00 to 12:00,
  and a day must be Wednesday.
* `q3dir`: the parent's own Q1/Q2 signal must also point the same way. That
  means Tuesday vs Monday for a day, or the day's 00:00 to 06:00 vs 18:00 to
  00:00 for a session.

## 3. Worked example

Wednesday, Nasdaq. From 18:00 to 00:00 the range is 20,000 to 20,060. From
00:00 to 06:00 price runs to 20,085 (above 20,060) but never below 20,000:
manipulation up. At 06:00 Nasdaq opens at 20,050. Short there, with the stop
at 20,085, so 1R = 35 points. At 12:00 it's at 20,010, so the trade closes
for +40 points = +1.14R, less about 1 point of spread (0.03R).

## 4. Results (discovery: NAS100 + SPX500, Dec 2018 to Dec 2026)

| | Trades/yr | Avg R at mid | Avg R after costs | Sharpe |
|---|---|---|---|---|
| Best: day cycle, Wednesday only, exit 12:00 | 64 | +0.346 | +0.265 | 0.58 |
| Same, clocks shifted 30–330 min (11 shifts, mean) | | +0.048 | −0.004 | |
| Same moments, random direction (30 seeds) | | +0.109 | | 0.07 |
| Same moments, manipulation continues | 64 | −0.057 | −0.131 | −0.36 |
| Same moments, always long | 64 | +0.080 | −0.020 | −0.05 |
| Dow (untouched), best setting | 29 | +0.188 | +0.012 | 0.03 |
| DAX (untouched), best setting | 25 | +0.012 | −0.028 | −0.07 |
| Gold (untouched), best setting | 35 | +0.194 | +0.057 | 0.12 |

* Walk-forward Sharpe −0.23, DSR 0.01, PBO 0.45, median setting 0.13.
* Best setting by year (R): 2018 −6.4, 2019 +4.6, 2020 +17.6, 2021 +43.4,
  2022 −5.6, 2023 +38.0, 2024 −3.2, 2025 +29.2, 2026 +18.5. It won 26% of
  the time, so its result hangs on a few big winners.
* The official clock beat 91% of the shifted clocks, but the 30-minute shift
  did better (Sharpe 0.67 vs 0.58).
* Day-cycle settings were mostly positive; session (90-minute) settings were
  mostly negative after costs, and every 2R-target version of them lost.
* Holdouts: 11/24 settings positive on the Dow, 0/24 on the DAX, 6/24 on gold.

## 5. Why it's not an edge

Picking the best of 24 settings with t = 1.9 is what chance gives: with 24
tries, one is expected to reach about t = 2. The fair test, picking each year
from earlier years only, lost money. The best setting also doesn't survive
the other markets.

What does show up, faintly, is a classic effect: the US morning often
reverses the overnight move. The "manipulation continues" version loses and
the reversal makes a little before costs in most day settings. That's
ordinary short-term mean reversion around the New York open, and it doesn't
need quarters to describe it. It's too weak here to trade after the spread.

## 6. Self-check questions

1. Why test the same rules on shifted clocks? (If the official times really
   matter, moving them should break the effect. Here a 30-minute shift did
   at least as well.)
2. Out of 24 random settings, how many would you expect with |t| above 2? (About
   one, since 5% of 24 ≈ 1.2.)
3. Why do the 90-minute versions with a 2R target do worst? (Smaller cycles
   mean tighter stops, so the spread is a bigger share of each R.)

## How to review this PR

1. `src/quant_lab/forex/quarters.py`: `frame` (18:00 New York day start,
   6-hour and 90-minute quarters, weekday), `signals` (Q2 sweeps exactly one
   side of Q1), `setups` (entry at Q3's first bar, only after Q2 has ended;
   alignment uses the parent's finished Q1/Q2) and `simulate` (bid/ask fills,
   gaps, stop before target on the same bar).
2. `tests/forex/test_quarters.py`: the clock mapping, the signal table, a
   short that wins and one that's stopped, costs and the flip, the target and
   the Wednesday filter.
3. `quarters_lab.py`: the grid, shifted clocks, coin flips, holdouts.
4. Run it: `python -m pytest -q tests/forex/test_quarters.py`, then
   `python quarters_lab.py`, and compare with the table above.
