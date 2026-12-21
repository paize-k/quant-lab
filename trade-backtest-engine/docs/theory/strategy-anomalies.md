# Strategy test: research-shortlist anomalies (round 2)

**Verdict.**

- **IBS mean reversion on US indices** is the first idea in this lab with a
  real case. I'd **paper trade it next**, but it is not proven.
- **Turn of the month, vol-managed, carry and the combinations** are weak.
  They don't beat simply holding the market once costs are in.
- **Pre-FOMC drift** is suggestive but has too few events.

All of these use the same cost model:

- the bid/ask spread on every change
- OANDA's published financing: the reference rate plus a 2.5% admin fee on
  index CFDs, less dividends, and tom-next plus 1% on FX and gold
- walk-forward testing, deflated Sharpe, PBO and random baselines

| Idea | WF Sharpe | DSR | PBO | Grade | Key baseline |
|---|---|---|---|---|---|
| IBS / RSI(2), decided at 15:55 (NAS100+SPX500) | **1.47** | 0.96 | 0.52 | Weak (PBO just over 0.5) | always long 0.64; random dates 0.29; all 16 settings > 0 |
| IBS / RSI(2), decided at the close | 1.47 | 0.99 | 0.33 | Promising | same |
| Turn of the month (10 indices, 20 yrs) | 0.35 | 0.53 | 0.48 | Promising* | always long 0.31 over 20 yrs |
| Vol-managed index + gold (20 yrs) | 0.65 | 0.98 | 0.78 | Weak | buy-and-hold at the same exposure 0.50 vs 0.51 |
| FX carry, G8 (20 yrs) | 0.22 | 0.62 | 0.63 | Weak | beats 30/30 random rankings |
| Pre-FOMC drift (2018-26) | — | — | — | not graded | NAS100 +32 bps/event (t 2.5), SPX500 +19 (t 2.2), 2022-heavy |
| Combinations (15 mixes) | 0.08 | 0.63 | 0.01 | Weak | vol-managed alone is best |
| Multi-asset trend (fixed funding) | −0.16 | 0.03 | 0.23 | No edge | +0.37 with no markup |

\*Turn of the month passes the lab's thresholds, but it barely beats always
long over 20 years.

Code: `src/quant_lab/forex/anomalies.py`, `anomaly_lab.py`,
`tests/forex/test_anomalies.py` (6 tests). The lab ran on Praise's PC in
about 2 minutes, and its output is `reports/anomalies.txt`.

---

## 1. IBS mean reversion

**The rule.** The internal bar strength (IBS) is where today's close sits
inside today's range:

```
IBS = (close − low) / (high − low)        0 = closed at the low, 1 = at the high
```

- **Buy** at the cash close (16:00 New York) when IBS < 0.1 or 0.2.
- **Sell** at the first close where IBS > 0.7, or after 3 or 10 days.
- **Optional filter:** only buy when the index is above its 200-day average.
- **RSI(2) version:** buy when the 2-day RSI is below 5 or 10, and sell when
  it rises above 70.

**The intuition.** A close at the very bottom of the day's range often comes
from forced or impatient selling. Index futures and ETFs tend to bounce the
next day. Practitioners (Connors & Alvarez 2009) and several studies of US
index ETFs report this. It is a liquidity premium: you are paid for buying
when others must sell.

**Worked example.** SPX trades between 5,000 and 5,050 and closes at 5,004.

- IBS = 4 / 50 = 0.08, which is below 0.1, so buy at the 16:00 ask.
- The next day it closes at 5,040 in a 5,010-5,045 range.
- IBS = 30 / 35 = 0.86, which is above 0.7, so sell at the bid.
- Gain: +0.72% minus a spread of about 0.01% and one night's financing
  (about 7.5% a year / 365 = 0.02%).

**Making it tradeable.** You can't know the exact close before you trade at
it. So version 2b measures IBS on the bar as it stood at 15:55 and fills at
the 16:00 close (a market-on-close style order). The result barely changed:

- walk-forward Sharpe 1.47
- last pick 1.31
- 1.29 with double the spread

**Checks that pass:**

- All 16 settings are profitable, from 0.49 to 1.24.
- The rule beat all 30 runs where the same positions were moved to random
  dates. It is in the market only 12% of the time, yet it out-earns always
  long per unit of risk (1.24-1.41 vs 0.64).
- NAS100 and SPX500 are similar on their own (1.25 and 1.23, about 115
  trades each).
- The US30 holdout earns 0.80 (t 2.1).

**Checks that don't:**

- The **DAX holdout is flat** (0.00). The effect may be specific to US
  indices, where US-specific closing flows (ETF creations, MOC imbalances)
  are the suspected cause.
- **PBO is 0.52.** That says which setting is best is a coin flip. It does
  not say the effect is noise.
- **Only 7 years** (Dec 2018 to Dec 2026) and about 115 trades per index.
  US30, NAS100 and SPX500 move together, so they are not three independent
  confirmations.
- 2022 lost money (−4%). Mean reversion struggles in steady bear markets.

**Combining it didn't help.** IBS alone scored 1.24. Adding carry, turn of
the month or vol-managed brought it down to 0.82-1.04, because those pieces
are much weaker.

**Before real money:**

1. Paper trade it on OANDA. The entry is one order near 16:00 New York, so
   it can also be copied by hand.
2. Test on longer history (OANDA M5 or M15 back to 2010, if it can be
   fetched) to see whether 2010-2018 agrees.
3. **Alpha Direct:** Alpha forbids weekend holds, so any position open on
   Friday would have to close at Friday's close. That needs its own check.

## 2. Turn of the month

**The rule.** Hold the indices from the close 1-2 trading days before month
end to the close 2-4 days into the next month. Optionally only do so when
the index is above its 200-day average.

**The research.** Ariel (1987), Lakonishok & Smidt (1988) and McConnell &
Xu (2008) found most of the US equity premium was earned in these days.
Pension and salary inflows are the usual explanation.

**What we found:**

- The walk-forward Sharpe is 0.35. It beats 87% of random 4-day windows
  taken from mid-month.
- Always long over the same 20 years scores 0.31 while paying financing
  every night. So timing the month adds little over simply holding.
- HK33 (0.45), UK100 and NAS100 did best. JP225 lost money.

**Verdict:** a weak timing effect, not worth a separate bot.

## 3. Volatility-managed exposure

**The rule.** Weight = (15% / last month's or last 3 months' realised
volatility), or the same ratio squared (the variance version), capped at 1x
or 2x. The weight is reset monthly.

**The research.** Moreira & Muir (2017) found that cutting exposure after
volatile months raised Sharpe ratios. Cederburg et al. (2020) found this
mostly fails out of sample once you compare at equal leverage.

**What we found.** On SPX500, NAS100, US30, DE30 and XAU, managed Sharpe
was 0.51 vs 0.50 for buy-and-hold at the same average exposure. That
matches Cederburg et al.: no better Sharpe. The one gain is a smaller drawdown
at equal risk (23% vs 30%).

## 4. FX carry

**The rule.** Go long the 1-3 highest-rate G8 currencies and short the 1-3
lowest, rebalanced weekly or monthly. Rates are BIS policy rates lagged a
month. Positions earn or pay the rate difference, minus OANDA's 1% fee.

**What we found:**

- The walk-forward Sharpe is 0.22.
- It beat every random ranking, so the premium exists.
- It is small after fees and crashes in risk-off years (2008: −17%).
- The 3-month momentum filter helped early in the sample and not later.

## 5. Pre-FOMC drift

**The rule.** Buy at 14:00 New York the day before an FOMC statement and
sell at 13:50 on the day, before Alpha's 5-minute news window.

**What we found.** 62-63 events from 2018 to 2026:

| Index | bps per event, after costs | t | win rate |
|---|---|---|---|
| NAS100 | +32 | 2.5 | 61% |
| SPX500 | +19 | 2.2 | 62% |
| US30 | +11 | 1.5 | 67% |

- 2022 contributed about half of the total.
- Against 30 draws of random non-FOMC days, NAS100 sat at the edge of the
  random range. The test needs many more draws to settle.
- Lucca & Moench (2015) found the drift; Kurov et al. (2021) report it
  faded after 2015. Our result says it is alive but noisy.
- At 8 events a year, this is a small add-on, not a strategy.

## 6. Combinations

**The setup.** Each mix uses fixed textbook settings, not the grid winners,
to avoid choosing with hindsight. Weights are inverse volatility from the
trailing year.

**What we found:**

- Over 20 years, no mix beat vol-managed alone (0.51).
- Trend dragged every mix down because of CFD financing.
- Over 2019-2026, IBS alone (1.24) beat every mix that included it.

Diversification only helps when each piece earns its keep. Here only IBS
does.

## How to review this PR

1. `src/quant_lab/forex/anomalies.py`:
   - `session_bars`: cash-session bars, with `d_*` columns holding the bar as
     it stood at 15:55.
   - `hold_returns`: a weight set at close t earns day t+1. It pays half the
     spread on every change and financing per night, with weekends counted
     as 3 nights.
   - `mean_reversion_weight`: check that the entry, the exit and the
     `early` option use nothing after 15:55.
   - `fx_carry_weights` and `fx_book`: the carry sign conventions.
2. `tests/forex/test_anomalies.py`:
   - turn-of-month days
   - costs and financing on one trade
   - the IBS entry and exit sequence
   - vol scaling
   - carry ranking
   - the 15:55 vs close difference
3. `anomaly_lab.py`, families 1-6. Run `python anomaly_lab.py` after
   fetching daily (`D`) candles.
4. A random-walk check graded IBS at the close "Weak" on 2 years of noise,
   which is why version 2b, the holdouts and random dates matter more than
   the grade.
