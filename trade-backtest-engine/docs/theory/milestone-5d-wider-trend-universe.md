# Milestone 5d: can the trend bot trade 10-15 times a week?

The Donchian paper bot (Milestone 5b) trades 7 majors on 4-hour bars with all
four macro filters, and makes about **1 trade a week**. The question was how to
get to **10-15 a week**, and the cleanest idea was to run the same rules on
more instruments: the other G10 crosses, gold and four index CFDs, 28 in all.

**Short answer:** more instruments do give more trades, but not 10-15 with the
live bot's filters and currency cap (about **5 a week** on all 28), and the
extra instruments **lose money**. With the live settings and filters, the 7
majors made Sharpe 0.33 over 10 years; all 28 together made Sharpe -0.52, and
every wider universe failed every overfitting check. The only versions that
reach 10+ trades a week drop the filters or shorten the channel, and those
lose the most (Sharpe about -1). A prop account at 0.5% risk on the wide
universe would have broken its 5% trailing limit within a year 89% of the
time. Section 7 has the numbers; section 8 says what this means.

The wider universe is also the best **out-of-sample test** the 7-major result
has had: same rules, 21 instruments it was never tuned on. They failed, which
says the majors' small positive number is more likely luck than edge.

---

## 1. What was built

```powershell
cd trade-backtest-engine
# once: the extra candles (read-only, uses .env like the bot)
python fetch_forex_history.py --pairs NZD_USD,GBP_JPY,AUD_JPY,CAD_JPY,CHF_JPY,NZD_JPY,GBP_CHF,EUR_AUD,GBP_AUD,EUR_CAD,GBP_CAD,EUR_NZD,SPX500_USD,NAS100_USD,US30_USD,DE30_EUR --granularity H4 --days 3650
python fetch_macro_data.py     # calendar, COT and rates (now with NZD)
python universe_lab.py         # about 1-2 minutes, writes reports/universe_trend.html
```

| File | What changed |
|---|---|
| `universe_lab.py` | New. Runs the universes, the currency-cap replay, financing, overfitting checks, correlation, the prop check and the "past winners" test, and writes the report. |
| `src/quant_lab/forex/config/pairs.py` | Specs for 12 more FX crosses and 5 index CFDs (`INDICES`, `is_index`). |
| `src/quant_lab/forex/config/costs.py` | Cost entries for them, flagged `verified=False` (estimates; backtests use recorded spreads and modelled financing). |
| `src/quant_lab/forex/macro/filters.py` | The dollar-index filter ignores index CFDs (an S&P 500 CFD priced in dollars is not a dollar bet). |
| `src/quant_lab/forex/macro/sources.py`, `momentum.py`, `forex/data/policy_rates_bis.csv` | New Zealand policy rate (RBNZ via BIS) and the NZD COT contract, so NZD pairs get the carry and COT filters too. |
| `tests/forex/test_universe_lab.py` | 14 tests: specs, financing, the cap replay, trade attribution, the prop rules. |

**The running bot is unchanged.** Its pair list already comes from
`--pairs` on the command line, so adding instruments needs no code; but this
result says don't.

---

## 2. Where trades per week come from

A trend breakout fires when price closes beyond the last *N* bars' high or
low. On one instrument with the live settings that happens about **10 times a
year** after the filters (per-instrument table in the report). So the
arithmetic is simple:

$$\text{trades per week} \approx \frac{\text{instruments} \times \text{trades per instrument per year}}{52}$$

7 majors × 10 ÷ 52 ≈ 1.4 a week before the cap, which is what the bot does.
To reach 12 a week at 10 per instrument you need about 60 instruments, or
signals that fire more often on each one. The levers:

| Lever | Effect on trade count | What it costs |
|---|---|---|
| More instruments | Linear in the count | Only helps if the new ones have an edge too, and crosses overlap with majors (section 4) |
| Shorter channel (20 instead of 55) | About 1.4× | More false breakouts: each trade is worse |
| 4H signals instead of daily | About 5-6× | Spread is a bigger share of a smaller move |
| Fewer filters | All four filters remove 78-88% of signals | The filters were the only thing keeping the majors positive |
| No currency cap | About 2× on 28 instruments | Several trades become one big bet on one currency |

---

## 3. The currency cap, replayed

The live bot will not let any currency's **net risk** exceed 1% of equity
(`ForexRiskLimits.max_currency_exposure`). Each trade risks 0.5%, so that is
at most two same-way bets per currency. For trade *k* on pair BASE/QUOTE with
side $s$ (+1 long, -1 short) and risk $r$:

$$E_{\text{BASE}} \mathrel{+}= s\,r, \qquad E_{\text{QUOTE}} \mathrel{-}= s\,r$$

A new trade is refused if it would push any $|E_c|$ above the cap **and** make
it bigger (trades that reduce exposure always pass).

**Worked example.** Long EUR/USD (USD: -0.5%), long GBP/USD (USD: -1.0%), then
long AUD/USD would make USD -1.5%: refused. A long USD/JPY now (USD back to
-0.5%) is allowed. That's exactly `test_cap_allows_two_same_way_bets_on_a_currency_then_blocks`.

With 28 instruments the cap bites hard: before it, all 28 with no filter
signal **17.4** trades a week; after it, **9.1**. Trend signals cluster: when
the dollar trends, every USD pair breaks out the same week, and the cap lets
two through. The backtest replays this by running each instrument alone, then
merging all trades in time order through the same rule (`through_cap`). A
refused trade is dropped; the real bot would stay flat and might enter later,
so the capped count slightly understates.

---

## 4. Are crosses extra bets? Correlation and the effective number of bets

GBP/JPY ≈ GBP/USD × USD/JPY, so a GBP/JPY trend is often a GBP/USD trend plus
a USD/JPY trend you may already hold. How much independent information does
a universe hold? If *N* strategies each have volatility σ and average pairwise
correlation ρ̄, the portfolio's variance is

$$\sigma_p^2 = \frac{\sigma^2}{N}\,\bigl(1 + (N-1)\bar\rho\bigr)$$

which is what *N_eff* uncorrelated strategies would give, with

$$N_{\text{eff}} = \frac{N}{1 + (N-1)\bar\rho}$$

If every strategy has the same Sharpe *S*, the portfolio's Sharpe is about
$S\sqrt{N_{\text{eff}}}$. That's the "fundamental law" intuition: breadth
multiplies skill, but only skill > 0.

**Worked example.** N = 28, ρ̄ = 0.06: N_eff = 28 / (1 + 27 × 0.06) = 10.7.
So 28 instruments are worth about 11 independent ones (the report gets 10.8).
The daily *strategy returns* are less correlated than the prices, because
each instrument is only in a trade part of the time.

So diversification was there. The problem is the other factor: on most of the
new instruments *S* was negative, and $\sqrt{N_{\text{eff}}}$ times a negative
number is a *more* negative number.

---

## 5. Financing, from history instead of a 2026 table

Earlier labs booked swaps from one fixed table of 2026 broker rates for all
ten years. That overstates costs in the 2016-2021 near-zero-rate years and
doesn't exist at all for the new crosses. Here the table is switched off and
each night held is charged as OANDA describes it:

$$\text{financing per night} = \text{notional (USD)} \times \frac{\text{rate}}{100 \times 365} \times \text{nights}$$

| Instrument | Yearly rate (%, + = credit) |
|---|---|
| FX pair, long | $r_{\text{base}} - r_{\text{quote}} - 1.0$ |
| FX pair, short | $r_{\text{quote}} - r_{\text{base}} - 1.0$ |
| Gold | as FX with $r_{\text{XAU}} = 0$ |
| Index CFD, long | $-(r_{\text{ref}} + 2.5)$ |
| Index CFD, short | $r_{\text{ref}} - 2.5$ |

$r$ are central-bank policy rates, point in time (BIS monthly, usable from
the next month); $r_{\text{ref}}$ is the index's quote currency rate (USD for
the US indices, EUR for the DAX). 1.0% and 2.5% are OANDA's published admin
fees. Wednesday's rollover books 3 nights for FX and gold (T+2 settlement);
Friday's does for indices.

**Worked example.** Long AUD/JPY, 50,000 units ≈ $33,000 notional, held 5
nights including a Wednesday (7 nights booked), with AUD at 4.35% and JPY at
0.10%: rate = 4.35 - 0.10 - 1.0 = 3.25%, so 33,000 × 3.25 / 36,500 × 7 ≈
**+$20.6**, about +0.04R on a $500 risk. Financing turned out to be small
(-0.03 to +0.03R a trade): trend trades last about three days, too short for
carry to matter much.

---

## 6. The prop-account check

Two rules, checked on equity marked to market every 4 hours:

* **Trailing max loss 5%:** equity may not fall more than 5% of the starting
  balance below its highest point so far.
* **Daily loss 3%:** equity may not fall more than 3% below the balance at the
  start of the trading day (17:00 New York).

Every trade is sized at exactly 0.25% or 0.5% of the *starting* balance (no
compounding: how most people size a prop account). A fresh account is started
every week of the 10-year history and followed for a year; we count how many
break a rule, and how many reach **+8%** (a typical challenge target) first.

**Worked example.** At 0.5% risk a 5% trailing limit is **10 losing trades
in a row** (5% ÷ 0.5%), or fewer if several open trades lose together. A trend
system wins about 35-40% of trades, so a run of 10 losses happens; the chance
of 10 straight losses at a 38% win rate is 0.62¹⁰ ≈ 0.8% per sequence, and a
system making 280 trades a year has many sequences.

Caveat: prop firms check equity tick by tick, so intraday dips are deeper
than 4-hour closes show. Treat breach rates here as a floor.

---

## 7. Results (H4, Dec 2016 to Dec 2026)

Live settings (entry 55, 3 ATR stop, 4H signals), all four filters, currency
cap on, 0.5% risk per trade:

| Universe | Instruments | Trades / week | Sharpe | Return / yr | Max drawdown | Walk-forward Sharpe | Deflated Sharpe | PBO |
|---|---|---|---|---|---|---|---|---|
| 7 majors (live) | 7 | 1.0 | 0.33 | +1.4% | 13% | 0.40 | 0.49 | 0.47 |
| All FX | 23 | 3.6 | -0.62 | -5.0% | 57% | -0.17 | 0.07 | 0.05 |
| All FX + gold + indices | 28 | 5.4 | -0.52 | -5.5% | 59% | -0.69 | 0.09 | 0.45 |

Getting to 10+ a week on all 28 instruments (still after the cap):

| Version | Trades / week | Sharpe |
|---|---|---|
| Live settings, no filters | 9.1 | -0.92 |
| Entry 20, 2 ATR, no filters | 13.5 | -1.10 |
| Entry 20, 2 ATR, all four filters | 8.0 | -0.62 |

Per instrument (live settings, filters, alone): gold (Sharpe 0.61), EUR/USD,
AUD/JPY, USD/JPY, GBP/JPY and AUD/USD (0.25-0.29) were positive; the euro and
sterling crosses, AUD/NZD, AUD/CAD, the S&P 500 and DAX were the worst
(-0.4 to -0.8). Neighbouring-economy crosses (EUR/GBP, AUD/NZD, EUR/CHF)
range more than they trend, which is why the earlier mean-reversion research
used them.

**"Just keep the winners."** Picking, at the start of each year, only the
instruments with a positive Sharpe so far (11 of 28 on average) gave Sharpe
**0.01** over 2018-2026, 3.3 trades a week. Past winners did not keep winning,
so the per-instrument table is not a shopping list.

**Prop check (live settings, filters):**

| Universe | Risk | Return / yr | Breach within a year | +8% first |
|---|---|---|---|---|
| 7 majors | 0.25% | +0.7% | 0% | 0% |
| 7 majors | 0.50% | +1.4% | 20% | 15% |
| 28 instruments | 0.25% | -2.8% | 73% | 5% |
| 28 instruments | 0.50% | -5.5% | 89% | 11% |

Even the 7 majors barely move a prop account: +0.7% a year at 0.25% risk
never reaches an 8% target within a year.

**Pooled overfitting check.** Letting walk-forward choose universe, filter
and setting together (72 combinations) gives Sharpe 0.30 but a deflated Sharpe
of **0.02**: once you count how much was tried, nothing here is distinguishable
from luck.

---

## 8. What this means

1. **Don't widen the live bot.** More instruments would roughly triple the
   trade count and turn a slightly positive backtest into a clearly negative
   one.
2. **10-15 trades a week is not a free choice for a slow trend system.** Trade
   count follows from the signal. Forcing it up (shorter channels, no filters)
   is exactly what made every version worse here, just as the 15-minute hybrid
   showed costs dominating at higher frequency.
3. **Treat the 7-major result with more suspicion now.** Its walk-forward
   Sharpe of 0.40 and deflated Sharpe of 0.49 already fell short of "credible";
   21 fresh instruments under the same rules lost. The paper bot is worth
   running as a live check, at small size.
4. **If trade count matters for a prop account,** the honest route is a
   *different* strategy with its own edge, tested the same way, not a
   stretched version of this one.

---

## 9. Pitfalls this code avoids (look for them in review)

* **Hindsight universes.** The three universes are fixed in `UNIVERSES` and
  were chosen before the run. Picking the instruments that did well after
  seeing the table is selection bias; section 7's "past winners" test shows
  what that is worth honestly.
* **Summing independent accounts.** Earlier labs added up one 100k account per
  pair. That ignores the cap and lets 28 trades be open on one currency. Here
  trades go through `through_cap`.
* **Trade attribution.** Each 4-hour equity change is credited to the trade
  that was open (the last one entered at or before it). The test checks each
  trade's slices add back to the engine's own net P&L to the cent.
* **Mixed risk sizes.** Each trade is rescaled to exactly the chosen risk, so
  0.25% vs 0.5% is a clean comparison and drawdowns are in % of the starting
  balance.
* **Indices in FX filters.** A long S&P 500 CFD looks "short USD" to the
  exposure maths. The dollar-index filter now skips indices; the currency cap
  still counts the USD leg, as the live bot would.
* **Timestamps.** Pandas 3 stores times in microseconds, not nanoseconds, so
  raw integer timestamps can't be passed back through `pd.to_datetime`; the
  code keeps `datetime64` arrays (this was a real bug in the first run).

---

## 10. How to review this PR

Use the four passes from [chapter 0](00-how-to-review-a-pr.md).

**Pass 1, the story (5 minutes).** Read section 7 and open
`reports/universe_trend.html` (run `python universe_lab.py`). Does the
headline follow from the tables? Check that the "Trades / week" column for 7
majors (1.0) matches what your paper bot actually does.

**Pass 2, the plumbing (15 minutes).** In `universe_lab.py`:

* `run_instrument`: the swap table is zeroed (`dataclasses.replace(...)`) so
  financing isn't counted twice.
* `trade_records`: the `owner` lookup and `t_idx <= t.exit_ts`. Ask: could an
  equity change be credited to the wrong trade?
* `financing_rate` and `nights`: compare with section 5's table.
* `through_cap`: compare with `forex/execution/exposure.py`'s
  `CurrencyExposureGuard`. Same rule?
* `prop_check`: the day boundary is 17:00 New York
  (`tz_convert("America/New_York") + 7 hours`). Is that right for your prop
  firm?

**Pass 3, the small library changes (5 minutes).** `pairs.py` (index pip is 1
point, precision 1), `costs.py` (all new entries `verified=False`),
`filters.py` (one line: skip indices in the DXY filter), the NZD additions.
Confirm the running bot's 7 pairs are untouched: `git diff` shows no change
to `run_forex_bot.py`, and their cost entries are unchanged.

**Pass 4, try to break it (10 minutes).**

```powershell
python -m pytest tests/forex/test_universe_lab.py -q
python -m pytest -q        # whole suite, should stay green
```

Then change `CURRENCY_CAP` to `None` in `build` (or pass `cap=None`) and rerun:
do trade counts roughly double, as section 3 says? Change `FX_ADMIN` to 0: how
much does the result move? (Very little: financing is small.)

---

## Self-check questions

1. The 7 majors make about 10 trades per instrument per year. How many
   instruments would you need for 12 trades a week, before the currency cap?
2. Two trades are open: long EUR/USD and short USD/CHF, 0.5% risk each. What
   is the USD net risk? Under a 1% cap, would a long AUD/USD be allowed? A
   short GBP/USD?
3. 20 strategies with average correlation 0.25: what is N_eff? If each has
   Sharpe 0.2, roughly what is the portfolio Sharpe?
4. Why does adding instruments with Sharpe -0.3 make a portfolio *worse* even
   though diversification lowers its volatility?
5. A long US30 CFD worth $40,000 is held over a Friday with SOFR at 4.3%. What
   financing is booked that night?
6. Why is "keep the instruments with a positive Sharpe so far" an honest test,
   while "keep the instruments with a positive Sharpe in the table" is not?
7. At 0.5% risk, how many full losers in a row break a 5% trailing limit?
   Why can it happen with fewer?

<details><summary>Answers</summary>

1. 12 × 52 ÷ 10 ≈ 62 instruments.
2. Both are short USD, so USD is -1.0%. A long AUD/USD would make it -1.5%:
   refused. A short GBP/USD is long USD, taking it back to -0.5%: allowed.
3. N_eff = 20 / (1 + 19 × 0.25) = 3.5. Portfolio Sharpe ≈ 0.2 × √3.5 ≈ 0.37.
4. Diversification shrinks volatility but adds the losers' negative mean
   return. Sharpe is mean over volatility; once the mean is negative, more
   breadth makes it more reliably negative.
5. Rate = -(4.3 + 2.5) = -6.8%. Friday books 3 nights: 40,000 × 6.8 / 36,500 ×
   3 ≈ -$22.4.
6. The first uses only information available at the start of each year. The
   second uses the whole 10 years, including the years it's then "tested" on.
7. 10. Several open trades can lose together, gaps can fill stops worse than
   planned, and open trades that were in profit can give it back before the
   trailing stop catches up.

</details>
