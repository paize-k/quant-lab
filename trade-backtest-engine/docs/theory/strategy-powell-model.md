# Strategy test: the "Powell model" (leaked Powell notes TikTok)

**Verdict: no edge.** The TikTok is a photo post of 10 slides from an
ICT-style NQ course, and only one slide is a complete model. I wrote it as
rules and tested 24 versions over 8 years of Nasdaq and S&P 5-minute data.
The rules: London sweeps a key level and rejects it, so New York trades toward
the other side; enter on a New York sweep followed by a CISD; trail the stop
to each new swing. Choosing a version year by year (walk-forward) lost money
(Sharpe −1.07). The deflated Sharpe was 0.00 and 5 of 24 versions made money
after the spread. The version walk-forward ended on made +0.027R a trade
(t = 0.6), and it lost on the Dow, the DAX and gold. The "5 to 10 point" stops
are too tight for the spread: every fixed-stop version lost after costs.

Code: `src/quant_lab/forex/powell.py` (rules and simulator), `powell_lab.py`
(the test), `tests/forex/test_powell.py` (6 tests). Runtime on Praise's PC:
about 20 minutes. Output: `reports/powell.txt`.

---

## 1. The idea

The ronin_ce TikTok (15 Dec 2026), "Powell notes LEAKED", is 10 slides and
ends with a Discord ad. Most slides define terms: AMD and daily bias, CISD,
key opens (18:00, 00:00, 10:00, then 08:30, 09:30, 13:00), rejection blocks,
IFVGs, fib levels and NWOG/NDOG. The "Powell model" slide is the one with an
entry and exit:

* a rejection block that sweeps liquidity and rejects a PDA;
* there must be a draw on liquidity, and SMT is preferred;
* a 5 to 10 point stop on NQ, trailed to the new highs or lows that get made;
* entry on a 1 to 3 minute CISD, IFVG or rejection-block trigger.

The bias slide says: if London took a key level and rejected it, expect New
York to trade away from it, toward the other side.

## 2. The rules as equations

All times are New York (the bar's open). The trading day starts at 18:00.
`PDH/PDL` are the previous day's high and low, and Asia is 20:00 to 00:00.
London is 02:00 to 05:00 and `LC` is its last close.

```
took_up   = some L in {PDH, Asia high}: London high > L and LC < L
took_down = some L in {PDL, Asia low}:  London low  < L and LC > L
bias = short if took_up only, long if took_down only, else no trade
```

New York setup (short; longs mirror it), scanning 08:00 to 11:00:

```
sweep:  bar i's high > highest NY high so far       → extreme X = high_i
        level C = open of the first up-close candle in the run into the sweep
CISD:   a later close < C (08:30-11:00), before any new NY high
entry:  next bar's open (bid);  one trade a day
stop:   X ("swing"), or entry × (1 + 0.03% / 0.06%)  (≈ 5 / 10 NQ points)
DOL:    nearest of PDL / Asia low not taken by London, below the entry
```

Exits (flat at 16:00 at the latest):

* `trail`: after entry, whenever a 3-bar swing high `h[s] > h[s−1], h[s] > h[s+1]`
  forms below the stop, move the stop to `h[s]` once bar `s+1` has closed;
* `dol`: target at the DOL (a trade with no DOL is skipped);
* `dol_trail`: both;
* `rr2`: a 2R target.

Premium/discount filter: a short's sweep must be above the 00:00 open, and a
long's below it. SMT filter: on the sweep bar the other index (NQ vs ES) must
not also make a new New York high or low.

## 3. Worked example

The previous day's high is 21,000. London runs to 21,020, then closes at 05:00
at 20,980, so it took the PDH and rejected it. The bias is short, and the DOL
is the untouched Asia low at 20,850. At 09:40 New York, two up candles (the
first opens at 20,960) push to 20,995, above the morning's high. At 09:50 a
candle closes at 20,955, below 20,960, which is the CISD. Short at 09:55's
open, 20,954, with the stop at 20,995, so 1R = 41 points. A swing high at
20,940 forms at 10:20, so the stop moves there. Price falls to 20,890, then
rallies through 20,940. The trade is out at 20,940 for +14 points = +0.34R,
less about 1.5 points of spread (0.04R).

With the slide's 5-point stop instead, the same 1.5-point spread costs 0.3R
on every trade.

## 4. Results (discovery: NAS100 + SPX500, Dec 2018 to Dec 2026)

| | Trades/yr | Avg R at mid | Avg R after costs | Sharpe |
|---|---|---|---|---|
| Last walk-forward pick: swing stop, trail, premium on | 136 | +0.091 | +0.027 | 0.19 |
| No London bias (any CISD either way) | 482 | +0.076 | +0.000 | 0.00 |
| Against the London bias | 158 | +0.022 | −0.051 | −0.36 |
| Bias direction at a random NY bar (30 seeds) | | +0.043 | −0.034 | −0.24 |
| Random direction, same entries (30 seeds) | | +0.060 | −0.010 | −0.08 |
| Longs only, same entries | 136 | +0.064 | −0.009 | −0.07 |
| With the SMT filter added | 52 | −0.101 | −0.161 | −0.86 |
| Dow (untouched), same setting | 73 | −0.023 | −0.054 | −0.30 |
| DAX (untouched), same setting | 48 | +0.048 | −0.026 | −0.14 |
| Gold (untouched), same setting | 66 | −0.009 | −0.143 | −1.12 |

* Walk-forward Sharpe −1.07, DSR 0.00, PBO 0.01, median setting −0.92.
* By year (R): 2018 −2.6, 2019 −1.8, 2020 +13.3, 2021 +5.6, 2022 +15.6,
  2023 −31.6, 2024 +21.0, 2025 +9.0, 2026 +0.6. Max drawdown 21%.
* Positive after costs: 5/24 settings, all with the swing stop. The 0.03%
  ("5 point") stop is positive at mid in 3 settings, but loses 0.33 to 0.55R
  a trade after costs.
* Holdouts: 1/24 settings positive on the Dow, 5/24 on the DAX, 0/24 on gold.
* Random-walk check: the lab graded a pure random walk "Promising" from
  walk-forward alone (0.50), with DSR 0.00, so DSR is the number to trust
  here.

## 5. Why it's not an edge

The London bias does a little: the picked setting beat random entry times in
93% of seeds and random directions in 87%, and trading against the bias is
worse. But the gap is about 0.03 to 0.06R a trade, which is roughly the
spread, and the best setting is still at t = 0.6. That's what picking the
best of 24 on noise gives, and walk-forward confirms it by losing.

The two parts the slides lean on hardest hurt. SMT cut the trades by 60% and
made the rest lose (−0.16R). The tight 5 to 10 point stops turn a tiny
pre-cost effect into a large loss, because the spread is a fixed cost and a
tighter stop makes it a bigger share of each R.

## 6. Self-check questions

1. Why compare with "the bias direction at a random New York bar"? (It keeps
   the London bias and the exits but drops the CISD trigger, so it measures
   what the trigger adds. Here it adds about 0.05R before costs.)
2. A 1.5-point spread and a 5-point stop: how much R does every trade lose
   to costs? (1.5 / 5 = 0.3R, more than the best setting's whole edge.)
3. Why can a lab grade a random walk "Promising"? (Walk-forward on a few
   hundred noisy trades a year swings a lot; the deflated Sharpe corrects
   for the 24 tries and says 0.00.)

## How to review this PR

1. `src/quant_lab/forex/powell.py`: `clock` (18:00 New York day, minutes),
   `setups` (London bias from PDH/PDL/Asia sweeps; `_cisd_short` finds the NY
   sweep and the close back through the run's open, with longs on negated
   prices; premium and SMT filters; DOL; the baselines `none`, `fade` and
   `random_time`) and `simulate`/`_path` (bid/ask fills, gaps, stop before
   target, trailing stop that only tightens and uses confirmed swings).
2. `tests/forex/test_powell.py`: the clock, a built day where London sweeps
   the PDH and New York gives a CISD short with a DOL target, no bias without
   the sweep, the premium filter and fixed stops, the trailing stop, costs and
   bad arguments.
3. `powell_lab.py`: the grid, baselines, SMT add-on and holdouts.
4. Run it: `python -m pytest -q tests/forex/test_powell.py`, then
   `python powell_lab.py`, and compare with the table above.
