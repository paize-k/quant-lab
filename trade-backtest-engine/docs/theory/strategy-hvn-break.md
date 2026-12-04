# Strategy test: HVN failed break on index CFDs

**Verdict: no edge.** All 24 settings lost money after costs on Nasdaq and
S&P, and none was positive on the Dow or DAX, which it never saw. The
rejection-candle rule did no better at high-volume nodes than at **random
prices**. That is the key result: on candle data, the volume profile level
adds nothing.

Code: `src/quant_lab/forex/strategies/hvn_break.py` (rules), `hvn_lab.py`
(the test), `tests/forex/test_hvn_break.py`. Report: `reports/hvn_break.html`
(run `python hvn_lab.py` with the M5 files for SPX500_USD, NAS100_USD,
US30_USD and DE30_EUR in `data/oanda`).

---

## 1. The idea in plain words

Praise's "Orderflow Sniper" TikTok (3 Dec) trades reversals at a **high
volume node (HVN)**, a price where a lot of business was done. The story is
that big players defend those prices. Price pokes through, a large aggressive
order gets absorbed by a resting limit wall, and price snaps back.

The full version needs tick-by-tick trades and the order book (paid data).
This test covers the part a candle chart can see: **price pokes through an
HVN and the 5-minute bar closes back with a long wick.** If that already
works, the order-flow layer is a refinement. If it doesn't, the order-flow
layer would have to carry all of the edge by itself.

## 2. The maths: building a volume profile from candles

A volume profile counts volume by price instead of by time. With only
candles we don't know where inside a bar the volume traded, so each bar's
volume `v` is spread evenly over the price bins its range touched:

```
bins touched  = floor(low / b) ... floor(high / b)
volume per bin = v / (number of bins touched)
```

The bin size is `b = daily ATR / 50`, so the profile scales with
volatility. OANDA's volume is a **tick count** (how many times the price
changed), the usual stand-in for real volume on a CFD.

Then the profile is smoothed with a Gaussian (σ = 1.5 bins) and every local
maximum is a candidate HVN. Keep the biggest `top_k` (3 or 6), at least 5
bins apart.

**Worked example.** NAS100 at 20,000 with a daily ATR of 300 gives
`b = 6` points. A 5-minute bar from 19,994 to 20,010 with 600 ticks touches
bins 3332 to 3335 (four bins), so each gets 150 ticks.

## 3. The rules

* **Profile:** the previous cash session (fixed for the day), or today's
  developing session (rebuilt only from bars that have already closed, after
  the first hour).
* **Short (failed break up):** the previous bar closed below the HVN, this
  bar's high went above it, the bar closed back below, and the upper wick is
  at least 40% or 60% of the bar's range. Longs are the mirror image.
* **Entry:** market at the next bar's open. **Stop:** beyond the wick plus
  2% of ATR. **Target:** 1.5, 2 or 3R. At most 2 trades a day per index,
  flat by the cash close, and each level is traded once a day.

Grid: profile (2) × target (3) × wick (2) × top_k (2) = 24 settings.

## 4. Results

**Discovery (Nasdaq 100 + S&P 500 CFDs, 5-minute, 8 years, 24 settings):**

| | |
|---|---|
| Walk-forward Sharpe (unseen years) | −0.71 |
| Naive best / median setting / all-settings blend | −0.68 / −1.20 / −2.20 |
| Deflated Sharpe | 0.00 |
| PBO | 0.19 |
| Settings profitable after costs | 0 of 24 |
| Settings profitable at mid (before costs) | 0 of 24 |

PBO is low only because every setting is about equally bad. There's nothing
to overfit.

**Baselines** for the setting walk-forward picked last
(`profile=prev, rr=3, wick 60%, top 3`):

| Version | Avg R at mid | Avg R after costs | Sharpe |
|---|---|---|---|
| HVN failed break | −0.011 | −0.069 | −0.67 |
| Same rules at random prices (30 seeds, mean) | −0.005 | −0.067 | −0.70 |
| Coin-flip direction (30 seeds, mean) | | | −1.00 |
| Every trade reversed | | | −1.08 |

At mid, the HVN version is no better than random levels (−0.011R vs
−0.005R). Both are about zero before costs. Spreads then cost about 0.06R a
trade, because the stop just beyond a 5-minute wick is small.

**Untouched data:**

| Data | Frozen setting Sharpe | Avg R at mid | Settings positive |
|---|---|---|---|
| Dow 30 | −0.21 | +0.018 | 0 of 24 |
| DAX (Frankfurt session) | −1.32 | −0.060 | 0 of 24 |

The developing profile was worse than the previous-day profile in 11 of the
12 matched pairs. It trades more often (about 600-900 times a year across the two
indices) with the same near-zero edge, so it pays more spread.

## 5. Reading this honestly

* **Clear result:** a rejection wick at an HVN carries no information beyond a
  rejection wick at any price. The "level" part of the idea isn't visible in
  8 years of candles on four indices.
* **What this doesn't rule out:** the full Orderflow Sniper setup, where
  absorption and a resting limit wall are the trigger. That would need
  Databento trades and order-book data. Given this result, the order flow
  would have to be the whole edge, and that's a lot to pay for on a hunch.
* **Limits of the test:** tick volume isn't exchange volume, and a profile
  built from 5-minute candles is blurrier than one built from ticks. But the
  ledge test (PR #22) used real 1-minute futures volume (3 months of ES/NQ) and also found
  nothing beyond random levels.

## 6. Pitfalls this test avoids

* **Look-ahead in the profile:** the developing profile is rebuilt before the
  current bar's volume is added. The previous-day profile is frozen at the
  session roll.
* **Random-level baseline:** the same entry, stop, target and filters at
  random prices. Without it, any reversal strategy can look like it "respects
  levels", because price reverses somewhere every day.
* **Costs:** fills on the real bid/ask of each candle. Small stops make the
  spread a large share of R.

## 7. Self-check questions

1. Why is "beats random price levels" a better test of a level-based idea
   than "beats coin-flip direction"?
2. The frozen setting averages −0.011R at mid and −0.069R after costs. Its
   stop sits just beyond a 5-minute wick. Why does a tighter stop make the cost per
   trade in R bigger?
3. PBO is 0.19 here, lower than ORB's 0.45, yet ORB graded better. Why
   doesn't a low PBO make a strategy good?

---

## How to review this PR

1. **Rules** (`hvn_break.py`): follow `on_bar` through one session. Check
   that the developing profile's levels are computed **before** the current
   bar's volume is added, and that `_roll_day` builds the previous-day
   profile with the bin size from the ATR known at that point.
2. **`hvn_levels`:** the unit test has a toy profile with peaks at bins 2,
   7 and 20. Work out by hand why `top_k=2` returns 2.5 and 20.5 (bin
   centres) and drops 7.5.
3. **Tests** (`tests/forex/test_hvn_break.py`): two quiet sessions at 20,000
   build the HVN; on day 3 a bar spikes to 20,005 and closes at 19,992.
   Check the stop (20,005 + 2% of ATR) and the 2R target by hand.
4. **Lab** (`hvn_lab.py`): it reuses `Universe`, `run_universe` and
   `as_family` from `ifvg_lab.py`. The new baseline is
   `profile="random"` with 30 seeds.
5. **Run it** (about 40 minutes on all cores): numbers should match section 4.
