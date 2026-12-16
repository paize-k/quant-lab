# Strategy test: the adaptive candle pattern (EUR/USD "buy, close 1 hour later" TikTok)

**Verdict: no edge.** The rule: on EUR/USD 1-hour bars, buy after a green
candle with a big body, a long upper wick and almost no lower wick (each
ranked against the last 5 days), and sell one hour later. Over 10 years of
OANDA data it made +1.03 basis points (bps) a trade before costs. The spread
cost 1.33 bps, so after costs it lost 0.30 bps a trade (497 trades, t −0.5).
It was positive in only 3 of 11 years. All 27 versions lost after costs, and
the video's rule also lost on GBP/USD, USD/JPY, AUD/USD, USD/CHF and
USD/CAD. There is a faint real signal before costs: it beat random entries
at the same hours in all 30 runs. But it's smaller than any retail spread.

Code: `src/quant_lab/forex/candle_pattern.py`, `candle_lab.py`,
`tests/forex/test_candle_pattern.py` (5 tests). Ran on Praise's PC in 15
seconds. Output: `reports/candle.txt`.

---

## 1. The idea

The tradebydata TikTok (Dec 2026) cites Orquín-Serrano, "Predictive power of
adaptive candlestick patterns in forex market. EURUSD case" (*Mathematics*,
2020). The paper tested 54 patterns on 2003 to 2011 data. The video picks
one pattern and gives its rules:

1. EUR/USD, 1-hour chart. Find a green candle with a big body, a long upper
   wick and almost no lower wick, "compared with the candles of the last five
   days".
2. Buy when it closes. 3. Close one hour later, with no stop and no target.
4. Don't hold trades from 17:00 to 19:00 New York time.

It claims 900 trades from 2015 to November 2026, "more than $2,800" on one
lot after spread and commission, profitable in 6 of 12 years, and 2026 the
best year (+$2,200).

## 2. The rules as equations

For each hourly bar `t`:

```
body_t  = |close − open|
upper_t = high − max(open, close)
lower_t = min(open, close) − low
rank(x_t) = share of the previous 120 bars (5 days) with x < x_t
signal_t = close_t > open_t  and  rank(body_t) ≥ q_hi
           and rank(upper_t) ≥ q_hi  and  rank(lower_t) ≤ q_lo
```

Buy at bar `t+1`'s open (ask). Sell at bar `t+hold`'s close (bid). The bars
must be consecutive hours, and no held bar may open from 17:00 to 19:00 New
York.

```
return (bps) = (bid exit − ask entry) / entry × 10,000
```

Grid: `q_hi` = top third, fifth or tenth; `q_lo` = bottom third, fifth or
tenth; `hold` = 1, 2 or 4 hours. That makes 27 settings, and the video's rule
is taken as top fifth / bottom fifth / 1 hour.

## 3. Worked example

Over the last 5 days, EUR/USD's hourly bodies ranged up to 25 pips, and a body
of 14 pips is in the top fifth. At 09:00 London an hour opens at 1.1000, runs
to 1.1030 and closes at 1.1018. It never dips below 1.0999. So the body is 18
pips (top fifth), the upper wick 12 pips (top fifth) and the lower wick 1 pip
(bottom fifth): a signal. Buy at 10:00 at the ask, 1.10187. At 11:00 the bid
is 1.10200, a gain of 1.3 pips = 1.2 bps. That's less than the 1.4 pips the
trade would have made at mid, because the spread cost about 1.5 pips.

The average signal makes only about 1 bp at mid, which is about 1.1 pips. With
an OANDA spread of about 1.4 pips, the average trade is a loss.

## 4. Results (EUR/USD H1, Dec 2016 to Dec 2026)

| | Trades/yr | bps at mid | bps after costs | Sharpe |
|---|---|---|---|---|
| Video's rule (top/bottom fifth, 1 hour) | 50 | +1.03 | −0.30 | −0.19 |
| Same candles, sold instead | 50 | −1.03 | −2.36 | −1.17 |
| Green big body, no wick tests | 624 | −0.04 | −1.37 | −2.94 |
| Random bars, same NY hours (30 seeds) | | −0.10 | −1.42 | −0.88 |
| Walk-forward pick (top/bottom tenth, 4 hours) | 10 | +0.72 | −0.61 | −0.09 |

* Walk-forward Sharpe −0.77, DSR 0.01, PBO 0.89. Settings positive after
  costs: 0 of 27 (24 of 27 before costs).
* Video's rule by year (bps, net): 2017 −13, 2018 −121, 2019 −54, 2020 −80,
  2021 −4, 2022 −2, 2023 +57, 2024 −106, 2025 −43, 2026 +145. 2026 is
  indeed its best year, as the video says.
* Other pairs, video's rule (bps net): GBP/USD −1.84, USD/JPY −0.78,
  AUD/USD −1.36, USD/CHF −1.78, USD/CAD −1.38. NZD/USD has no hourly data on
  the PC.

## 5. Why it's not an edge

The video's own numbers agree with ours. $2,800 over 900 trades on one lot
is about $3 a trade, or 0.3 pips. That only works with a raw spread plus
commission well under a pip, and even then it's a few dollars a trade with a
6-in-12-years record. Our 10 years give the same picture: about 1 pip before
costs, positive in 3 of 11 years after OANDA's spread.

The pattern itself isn't pure noise. It beat random bars at the same hours
in every run, the reverse trade loses, and green big-body candles without
the wick tests make nothing. So the wick shape carries a little
information. It's just too small for any retail spread, and it doesn't carry
over to other pairs.

A note on testing: on 2 years of synthetic random-walk data, this lab once
graded the grid "Credible" (DSR 0.99) from about 60 trades. Twelve fresh
random walks showed that was luck (t from −2.5 to +2.2). With few trades, a
lucky stretch can fool every statistic, so the 10 years, the other pairs
and the random-hour baseline are what decide here.

## 6. Self-check questions

1. Why rank each candle against the last 5 days instead of using fixed pip
   sizes? (Volatility changes over the years, so a "big body" in 2020 is
   different from one in 2017. Ranking adapts.)
2. The pattern makes 1 bp before costs, and the spread is 1.3 bps. What spread
   would it need to break even? (Under 1 bp, about 1.1 pips round trip,
   commission included.)
3. Why test random bars at the same New York hours? (Patterns cluster at
   certain hours, like the London open. This baseline keeps the hour mix and
   removes the candle shape.)

## How to review this PR

1. `src/quant_lab/forex/candle_pattern.py`: `ranks` (strictly previous
   bars), `features`, `signals`, `trades` (next-open ask entry, bid exit,
   consecutive-hour and 17:00 to 19:00 New York checks) and
   `same_hour_random`.
2. `tests/forex/test_candle_pattern.py`: ranking without look-ahead, the
   signal shape, fills and costs, gaps and the rollover window, and the
   same-hour baseline.
3. `candle_lab.py`: the grid, baselines and other pairs.
4. Run it: `python -m pytest -q tests/forex/test_candle_pattern.py`, then
   `python candle_lab.py`, and compare with the table above.
