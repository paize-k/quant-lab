# Strategy test: opening range breakout (ORB) on index CFDs

**Verdict: weak. It looks promising on Nasdaq and S&P, but it fails on the Dow
and the DAX, which it never saw.** It is the first idea in this project to
pass the walk-forward bar on its own discovery data, and the first whose
direction clearly beats both coin flips and "always long". It is not yet
evidence of an edge you could trade.

Code: `src/quant_lab/forex/strategies/orb.py` (rules), `orb_lab.py` (the
test), `tests/forex/test_orb.py`. Report: `reports/orb.html` (run
`python orb_lab.py` after downloading M5 candles for SPX500_USD, NAS100_USD,
US30_USD and DE30_EUR).

---

## 1. The idea in plain words

The first minutes after the New York cash open (09:30) are the busiest of
the day: overnight news, index rebalancing and large orders all hit the
market at once. The claim, tested by Zarattini & Aziz (2023, *Can Day
Trading Really Be Profitable?*, an SSRN working paper on QQQ), is that the
direction of that first burst tends to carry on for the rest of the day,
because the big orders behind it take hours to finish.

Two versions are tested:

* **Candle** (the paper's rule): if the first N minutes closed up, buy; if
  down, sell. Enter at the next bar's open.
* **Breakout** (the classic rule): wait for a 5-minute bar to *close* outside
  the range of the first N minutes, then trade in that direction (no new
  entries after 12:00).

Stop: the other side of the opening range, or 10% of the daily ATR (the
paper's later variant). Target: 2R, or 10R, which almost never fills, so the
trade is in effect held to the 16:00 close. Always flat by the close, so no
overnight financing. One trade per index per day.

## 2. The maths: why a 10R target with a tight stop can work

With a stop of 10% of the daily range, most days lose 1R quickly. A trend
day, where the index runs all session in the opening direction, can make
5-10R by the close. Expectancy:

```
E[R] = p_win × avg_win − (1 − p_win) × 1
```

If only 20% of days are winners but they average 6R:

```
E[R] = 0.2 × 6 − 0.8 × 1 = +0.4R
```

In the backtest the best version (`or5 candle atr rr10`) averaged +0.17R at
mid and +0.12R after spreads on Nasdaq and S&P. That's thin: costs took about
0.05R a trade (22% of equity a year in spreads at 0.5% risk a trade), and the
equity curve depends on a small number of big trend days. Strategies with
this shape have long losing streaks and deep drawdowns.

## 3. Baselines: is it the opening range, or just the market?

US indices drift up, so a strategy that is long more often than short can
look clever by accident. For the setting walk-forward picked last
(`or15 breakout range rr2`), on Nasdaq + S&P:

| Version | Avg R at mid | Avg R after costs | Sharpe |
|---|---|---|---|
| ORB | +0.06 | +0.04 | 0.59 |
| Always long, same stop and exit | 0.00 | −0.08 | −1.07 |
| Coin-flip direction (30 seeds, mean) | −0.10 | −0.24 | −3.63 |
| Every trade reversed | −0.24 | −0.50 | −6.19 |

So the direction of the opening range carries real information: it beat all
30 coin flips by a wide margin, and simply buying the open every day lost.
That's the strongest baseline result in this project so far.

## 4. Results

**Discovery (Nasdaq 100 + S&P 500 CFDs, 5-minute, Dec 2018 to Dec 2026, 24
settings):**

| | |
|---|---|
| Walk-forward Sharpe (unseen years) | 0.83 |
| Naive best Sharpe | 0.70 |
| Median setting / all-settings blend | 0.28 / 0.50 |
| Deflated Sharpe | 0.52 |
| PBO | 0.45 |
| Settings profitable after costs | 17 of 24 |

By year (frozen setting): 2021 to 2025 were all clearly positive (+16% to
+30%), while 2020 was −18% and 2026 so far −6%.

**Untouched data (all 24 settings):**

| Data | Best full-period Sharpe | Settings with Sharpe > 0 | Since Dec 2022 |
|---|---|---|---|
| Dow 30 | 0.06 | 2 of 24 | 1 of 24 positive |
| DAX (09:00-17:30 Frankfurt) | 0.39 | 13 of 24 | 1 of 24 positive |

The Dow trades almost the same stocks and hours as the S&P, so failing there
is a warning sign. The DAX shows a pre-cost signal on the trend-to-close
versions (+0.10 to +0.17R at mid), but costs and the last three years erase
it.

## 5. Reading this honestly

* **For:** a published mechanism and paper; beats coin flips and always-long
  by a wide margin; most settings are profitable on the discovery set; the
  walk-forward score is the best we have seen.
* **Against:** the deflated Sharpe is only 0.52 (about what you'd expect from
  picking the best of 24 with some luck); PBO is 0.45, close to a coin flip;
  and the effect doesn't carry over to the Dow or the DAX. The likeliest story
  is that it's specific to the tech-heavy Nasdaq in 2021-2025, which had
  unusually strong intraday trends.
* **What would change my mind:** a forward test on paper, run on one frozen
  setting chosen *now*, that keeps a positive R after costs for 6+ months
  (about 120 trades per index).

## 6. Pitfalls this test avoids

* **Look-ahead:** the opening range is only known when its last bar closes;
  entries fill at the next bar's open. The daily ATR uses finished sessions.
* **Daylight saving:** session times use the exchange time zone
  (America/New_York, Europe/Berlin), so 09:30 is always the real open.
* **Costs at the open:** spreads are widest right at 09:30. The engine fills
  on the actual bid/ask of each candle, so this is included.
* **Intrabar ambiguity:** if a bar touches both stop and target, the stop is
  assumed first.

## 7. Self-check questions

1. Why does "always long with the same stop" matter more for indices than
   for FX?
2. The walk-forward line made +56% a year with a 64% drawdown, while the
   frozen setting made +11% with a 33% drawdown. Why can those differ so much?
3. A setting has +0.12R expectancy and 511 trades a year at 0.5% risk. What
   is its expected return a year, before compounding? *(≈ 0.12 × 511 × 0.5% ≈ 31%)*
4. Why is failing on the Dow more worrying than failing on the DAX?

---

## How to review this PR

1. **Rules** (`orb.py`): follow `on_bar` for one day. Check that the opening
   range ends on the bar that *closes* at open + N minutes, and that nothing
   uses that bar's data before it has closed.
2. **Tests** (`tests/forex/test_orb.py`): the synthetic day has a 10-point
   first candle. Work out the stop and target for the short case by hand.
3. **Lab** (`orb_lab.py`): it reuses `Universe`, `run_universe` and
   `as_family` from `ifvg_lab.py` (which now takes a strategy class and
   per-instrument settings such as the DAX session).
4. **Run it** with the M5 files in `data/oanda`; numbers should match
   section 4. The Dow/DAX grid in section 4 came from the same
   `run_universe` call on `US30_USD` and `DE30_EUR`.
5. **Question to ask:** do you want a paper forward test of one frozen
   Nasdaq setting? That's the only way to learn more without overfitting
   further.
