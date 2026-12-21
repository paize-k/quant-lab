# Strategy test: multi-asset trend following on CFDs

**Verdict: no edge after OANDA's financing.** I tested 55 OANDA CFDs over
20 years of daily data (Dec 2006 to Dec 2026): 10 indices, 11 commodities,
6 bonds and 28 FX pairs. The method is time-series momentum (Moskowitz, Ooi
& Pedersen 2012; Hurst, Ooi & Pedersen 2017).

- **The grid lost money.** Of 20 versions, none made money (numbers below are the rerun with OANDA's published financing: 2.5% admin fee on index, commodity and bond CFDs, 1% on FX; futures-based CFDs are priced off the future, so no separate rate charge). The walk-forward
  Sharpe was −0.16, the deflated Sharpe 0.03 and PBO 0.23.
- **The signal itself works.** The walk-forward pick (12-month look-back,
  weekly, no FX) beat every one of 30 random-sign runs and the reversed rule
  (Sharpe −0.98).
- **Financing is what kills it.** Each version pays the instrument's interest
  rate on longs plus a broker markup. With no markup it earns Sharpe +0.39
  (t = 1.7). That is about what the literature reports for trend since 2009,
  and lower than before. With a 1% markup it falls to +0.16. With our default
  (2.5% on index, commodity and bond CFDs, 1% on FX, which OANDA confirms) it is −0.14.
- **Costs are large.** At 10% volatility, costs ran about 5.5% a year. Most of
  that is financing on the large notional needed to bring calm markets like
  bonds up to the same risk.

Code:

- `src/quant_lab/forex/multi_trend.py`
- `multi_trend_lab.py`
- `tests/forex/test_multi_trend.py` (3 tests)
- BIS policy rates from 2004 in `src/quant_lab/forex/data/policy_rates_bis_2004.csv`

The lab ran on Praise's PC in 8 seconds. Output: `reports/multi_asset_trend.txt`.

---

## 1. The idea and the evidence

Trend following is the best-documented strategy in the shortlist.

- Hurst, Ooi & Pedersen (2017) found it was profitable in every decade from
  1880 to 2016, across about 67 futures markets, with a Sharpe near 1 before
  fees.
- Moskowitz, Ooi & Pedersen (2012) found that a market's own 12-month return
  predicts its next month in 58 futures markets.

The weak points:

- After 2009, trend funds earned Sharpe ratios nearer 0.3-0.5.
- Huang, Li, Wang & Zhou (2020) argue that the single-market evidence is weak
  once you account for how noisy the estimates are.
- Every paper uses **futures**. A future has its financing cost built into
  its price, and trading one costs a fraction of a tick.

## 2. The rules as equations

```
signal_i  = sign(P_i(t) / P_i(t − L) − 1)                  L = 21, 63, 126, 252 days, or
          = mean of the 21/63/252-day signs                 ("blend")
vol_i     = std of daily returns over 60 days × √260
weight_i  = signal_i × 0.40 / vol_i / N,   clipped to ±10/N   N = markets with data
```

Weights change only every 5 trading days (weekly) or every 21 (monthly).

Daily return of a position with weight w and calendar days d:

```
index, commodity, bond CFD:  w × (price return − rate_ccy × d/365 + dividend × d/365) − |w| × markup × d/365
FX:                          w × (price return + (rate_base − rate_quote) × d/365) − |w| × markup × d/365
every rebalance:             − |Δw| × half spread
```

How the inputs are set:

- **Rates.** BIS policy rates, lagged one month.
- **Dividends.** Long-run averages for each index, an approximation. The DAX
  is a total-return index, so it gets 0.
- **Markups.** These are assumptions. OANDA's real markups vary by instrument
  and over time, so the report shows 0% and 1% too.

## 3. Worked example

Take the US 10-year bond CFD.

- Its daily volatility is about 0.4%, or 6.5% a year.
- With 27 non-FX markets, its weight is 0.40 / 0.065 / 27 = 0.23 of equity.
  An index with 18% volatility gets 0.08.
- Holding the bond long for a year at a 5% US rate plus a 2.5% markup costs
  0.23 × 7.5% = **1.7% of equity**.
- Its trend profit has to beat that. In 2007-2020, falling yields mostly did.
  In 2022 the short side was paid the rate instead.

## 4. Results

| | Sharpe | % / yr at 10% vol | max DD |
|---|---|---|---|
| Walk-forward (2016-2026, out of sample) | −0.14 | −1.4 | 26% |
| Last pick (12-month, weekly, no FX), full period | −0.14 | −1.4 | 39% |
| Same, markup 0% | **+0.37** | +3.7 | 19% |
| Same, markup 1% | +0.16 | +1.6 | 24% |
| Always long, same sizing | +0.05 | +0.5 | 28% |
| Reversed rule | −0.98 | −9.8 | 87% |
| Random signs (30 seeds), mean | −1.44 | | |

By asset class (last pick, default costs):

| Asset class | Sharpe |
|---|---|
| Indices | 0.00 |
| Commodities | +0.07 |
| Bonds | −0.42 |

The best years were 2008 (+8%), 2013 (+22%) and 2021-22. The worst were
2009, 2011 and 2016.

## 5. What this means

1. **The signal is real.** It beats every random-sign run, and reversing it is
   a disaster. That matches 100 years of evidence.
2. **CFDs are the wrong wrapper.** Trend needs a large gross notional to reach
   a given risk. OANDA charges a markup on every unit of notional, every day.
   With futures, or a broker charging under about 0.5%, the same rules would
   earn roughly Sharpe 0.3-0.4. That is modest but positive, and it diversifies
   away from stock risk.
3. **Not for Alpha Direct.** Alpha bans weekend holds, and trend holds for weeks.

**Recommendation:** don't run trend on OANDA CFDs. If Praise opens a futures
account (IBKR micro futures), this is the first strategy to rerun there, with
the same code and futures prices. Before that, check OANDA's actual
financing markup per instrument. If it is under 1%, the 1% line above (+0.16)
is the better guide, and still too thin to trade.

## How to review this PR

1. `src/quant_lab/forex/multi_trend.py`, three functions to check:
   - `panel`: daily closes, folding OANDA's Sunday stub into Monday.
   - `carry_and_funding`: the sign conventions. A long pays the rate. A long
     FX position earns base minus quote.
   - `book`: weights are set at the close, held from the next day, and changed
     only on rebalance days.
2. `tests/forex/test_multi_trend.py`:
   - Trend direction and the reversed rule.
   - Weights move only on rebalance days.
   - A calmer market gets more notional.
   - Funding, dividend and carry signs, checked by hand.
3. `multi_trend_lab.py`: the grid, walk-forward, and the baselines. Run
   `python multi_trend_lab.py` after fetching `--granularity D --days 7300`.
4. Random-walk check: on three 20-year random-walk sets, the lab graded
   "No edge" every time.
