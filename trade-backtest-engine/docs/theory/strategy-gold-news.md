# Strategy test: trading gold around US news (CPI, jobs, PCE, FOMC)

**Verdict: no edge.** I tested 355 releases from Dec 2018 to Dec 2026 on
XAU/USD 1-minute bid/ask data. Each version measures gold's first move after
the release, then follows it or fades it. Entries are 5 or 15 minutes after
the release, as Alpha Capital requires, with holds of 15 minutes to 4 hours.
Of 72 versions, 11 made money after costs. Choosing a version year by year
(walk-forward) lost money (Sharpe −0.57), the deflated Sharpe is 0.06 and
PBO is 0.68. The last pick (fade FOMC, hold 60 minutes) made +3.8 bps a trade
on 8 trades a year (t = 0.5), and almost all of that came from 2022.

Before costs there are two faint patterns: gold partly reverses the first
move after 08:30 releases, and it continues it after FOMC. Both are smaller
than the spread, which is wider right after a release.

Code: `src/quant_lab/forex/news_gold.py`, `news_lab.py`,
`tests/forex/test_news_gold.py` (3 tests), release times in
`src/quant_lab/forex/data/us_news_events.csv`. Ran on Praise's PC in 8
seconds. Output: `reports/gold_news.txt`.

---

## 1. The idea

Praise asked: "what about trading gold off of news?" US data releases move
gold, because it trades against the dollar and real yields. The question is
whether the first move after a release predicts the next minutes or hours.
It might continue (traders keep reacting) or reverse (the first spike
overshoots). Alpha Capital bans opening or closing a trade from 5 minutes
before to 5 minutes after high-impact news. So the main test only enters 5 or
more minutes after the release, and a separate reference shows what entering
after 1 minute would have done.

## 2. The rules as equations

Release minute `T`: 08:30 New York for CPI, jobs (NFP) and PCE; 14:00 for the
FOMC statement. On close-labelled 1-minute bars:

```
pre     = mid close of the minute before T
move_w  = (mid close at T + w − pre) / pre        w = 1 or 5 minutes
side    = sign(move_w)  (follow)   or  −sign(move_w)  (fade)
entry   = open of the minute starting T + e,  e = 5 or 15  (ask to buy, bid to sell)
exit    = close of the minute ending T + e + h,  h = 15, 60 or 240
bps     = (exit − entry) / entry × 10,000 × side
```

The grid has 3 event sets (all, 08:30 only, FOMC only) × 2 × 2 × 2 × 3 = 72
settings. Costs are the actual quoted bid and ask at the entry and exit
minutes, so a wider spread after a release is included automatically.

Baseline: the same rules at the same New York clock time on a random weekday
within ±30 days that has no release. There, the "first move" is ordinary
noise.

## 3. Worked example

CPI comes out at 08:30 New York. Gold is at 2,650.00 at 08:29, and 2,656.60 at
08:31 (+25 bps). Fading the move means selling at 08:35 at the bid, 2,655.10,
when the spread is about 0.50. At 09:35 the ask is 2,652.40, a profit of 2.70 =
+10 bps. That's the kind of partial give-back the "08:30 fade" versions catch.
On average, though, it's only +1.4 bps before costs. A round-trip spread of
about 2 bps at 08:35 turns that into −0.85 bps.

## 4. Results (XAU/USD M1, Dec 2018 to Dec 2026)

Releases: CPI 101, NFP 96, PCE 95, FOMC 63.

| | Trades/yr | bps at mid | bps after costs | Sharpe |
|---|---|---|---|---|
| Last walk-forward pick: FOMC, 1m move, enter +15m, fade, hold 60m | 8 | +6.32 | +3.84 | 0.19 |
| Same rules, random no-news days (30 seeds) | | +0.10 | −1.88 | −0.27 |
| Always long, same moments | 8 | +1.86 | −0.62 | −0.03 |
| 08:30 releases, fade (mean of 12 versions) | 36 | +1.43 | −0.85 | |
| 08:30 releases, follow (mean of 12 versions) | 36 | −1.43 | −3.70 | |
| FOMC, follow (mean of 12 versions) | 8 | +1.99 | −0.77 | |
| Not allowed on Alpha: 08:30, enter +1m, fade, hold 60m | 36 | +3.44 | +0.65 | 0.09 |

* Walk-forward Sharpe −0.57, DSR 0.06, PBO 0.68; 11/72 versions positive
  after costs (36/72 before).
* The pick by year (bps): 2019 −185, 2020 +97, 2021 +131, 2022 +482,
  2023 −46, 2024 −82, 2025 −7, 2026 −136. The pick also kept changing:
  08:30 fade, then FOMC fade, FOMC follow and FOMC fade again.
* Median spread at entry, news vs normal days: +1 min 2.47 vs 1.76 bps,
  +5 min 1.93 vs 1.68, +15 min 1.82 vs 1.67.

## 5. Why it's not an edge

The best results come from FOMC, which has only 8 releases a year. A single
year (2022, the rate-hike year) supplies all the profit, and the direction
that works flips between versions: following FOMC for 15 minutes is
positive, but fading it for 15 minutes is the worst version. That pattern is
what noise looks like with 63 data points.

The 08:30 pattern is steadier: on average gold gives back part of its first
move over the next hour. But that's worth 1 to 3 bps, and a round-trip spread
costs about 2 bps even 5 minutes after the release. Waiting 5 minutes (Alpha's
rule) also removes much of the reversal. For gold at $2,650, 1 bp is about
$0.27 an ounce, so on Praise's 0.03-lot size (3 oz) the whole pre-cost edge
is under $1 a trade.

## 6. Self-check questions

1. Why use the same clock time on days without news as the baseline? (It
   keeps the time-of-day effects, like the New York open, and removes only
   the news.)
2. Why are fade and follow exact mirrors at mid but not after costs? (Both
   pay the spread, so their net results are each the mid result minus about
   2 bps.)
3. Why does the walk-forward pick keep switching between event sets and
   directions? (No setting is consistently best, so each year's "best" is
   mostly the luckiest one, which is what a PBO of 0.68 means.)

## How to review this PR

1. `src/quant_lab/forex/data/us_news_events.csv`: CPI, NFP and FOMC times
   from the project's macro calendar (ALFRED vintages and the Fed's FOMC
   pages), plus PCE dates from ALFRED (PCEPI vintages), at 08:30 New York.
2. `src/quant_lab/forex/news_gold.py`: `Quotes` (bar lookups with a
   2-minute tolerance), `trades` (first move, side, entry and exit on real
   quotes) and `random_times` (same New York time, no-news weekdays).
3. `tests/forex/test_news_gold.py`: a built CPI minute path checked by hand,
   argument checks, the events file and the random-day baseline.
4. `news_lab.py`: the grid, baselines, the Alpha-forbidden reference and the
   spread table. Run `python news_lab.py` and compare with the table above.
