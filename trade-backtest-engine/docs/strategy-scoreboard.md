# Strategy scoreboard

> Statuses and numbers for every idea also live in `strategy_search.json`, which the
> dashboard's **Strategy search** tab draws. Record changes there with
> `python log_strategy.py` (see `docs/theory/strategy-search-tab.md`); this page keeps
> the method, lessons and reasoning.

Every strategy idea we test goes here, with the same bar for all of them:
real OANDA bid/ask spreads and swaps (or exchange fees for futures),
walk-forward scoring on unseen years, deflated Sharpe for the number of
settings tried, PBO, a random baseline, and a check on instruments or
timeframes the settings never saw.

**Grades** (from `strategy_lab.grade`): **Credible** = walk-forward Sharpe
> 0.5, deflated Sharpe > 0.9 and PBO < 0.3. **Promising** = walk-forward
Sharpe > 0.3 and PBO < 0.5. **Weak** = walk-forward Sharpe > 0. **No edge**
otherwise. Nothing goes to a paper bot without Praise's OK, and only
Credible ideas are candidates.

## Tested

| Date | Strategy | Source | Data | WF Sharpe | Grade | Note | PR / report |
|---|---|---|---|---|---|---|---|
| 2026-12-04 | Opening range breakout (ORB), 24 settings | Zarattini & Aziz 2023 | NAS100 + SPX500 CFD M5 8y; holdout Dow, DAX | 0.83 | Weak | Promising on discovery (DSR 0.52, PBO 0.45; beats coin flips and always-long), but flat on the Dow and DAX it never saw. Candidate for a paper forward test only. **Paper bot running since 4 Dec 2026** (frozen `or15 breakout range rr2`, NAS100 + SPX500, OANDA practice; PR #29, `docs/theory/orb-paper-bot.md`). | this PR, `reports/orb.html`, `docs/theory/strategy-orb.md` |
| 2026-12-03 | Inverse fair value gap (IFVG), 48 settings | TikTok / ICT | 7 majors H1 10y; holdout crosses+gold H1, majors H4, index CFDs H4, EUR/USD M15/M5 | −1.05 | No edge | Beats coin-flip direction (+0.03R at mid) but spread costs 0.1-0.3R a trade. Majors H4 ≈ break-even. | `reports/ifvg.html`, `docs/theory/strategy-ifvg.md` |
| 2026-12-03 | Donchian trend on 28 instruments | Classic trend following | 28 FX/gold/index H4 | — | No edge | Adding pairs lost money; the 7-major result is likely luck. | PR #25 |
| 2026-12-03 | Volume-profile ledges (LVN, TPO, SMT) | TikTok | ES/NQ 1-min, 3 months | — | No edge | No better than random levels or random direction. | PR #22 |
| 2026-12-02 | Macro/event filters on Donchian | Own idea | 7 majors H4 + macro data | — | Weak | Only the carry filter helped consistently; nothing credible. | PR #18 |
| 2026-12-02 | Donchian trend, 7 majors | Classic trend following | 7 majors H4 10y | 0.19 | Weak | DSR 0.03, PBO 0.80. Running on paper. | PR #12, #16 |
| 2026-12-02 | Gold trend filter vs vol-targeted hold | Own idea | XAU H4 10y | 0.29 | Weak | Vol-targeted buy & hold (0.51) beat the trend filter. | PR #16 |
| 2026-12-02 | Carry (rate differential) | Academic | 7 majors daily | −0.27 | No edge | Works as a filter, not alone. | PR #16 |
| 2026-12-02 | Time-series momentum (FX) | Academic | 7 majors daily | −0.41 | No edge | | PR #16 |
| 2026-12-02 | Cross-sectional momentum (FX) | Academic | 7 majors daily | −0.47 | No edge | | PR #16 |
| 2026-12-02 | Hourly range reversion | Own idea | majors, crosses, gold H1 | −0.73 to −2.20 | No edge | Spread eats small wins. | PR #16 |
| 2026-12-02 | EUR/USD 15m regime hybrid (live bot) | Own build | EUR/USD M15/M5 2y | −3.39 | No edge | | PR #12, #16 |

## Lessons so far

1. **Costs decide intraday FX.** Every hourly or faster FX idea had a
   mid-price edge smaller than the spread. Cost per trade in R is
   `spread / stop`, so fast patterns with tight stops need a huge edge.
2. **Wide stops and few trades survive costs best** (Donchian H4, IFVG H4),
   but then 10 years is only a few hundred trades, so luck can't be ruled out.
3. **Selection is the weak point.** Picking the best of many settings or
   instruments keeps failing out of sample (PBO 0.8 for Donchian, PR #25).
4. **Session timing helps** (London/New York mornings), across IFVG settings.
5. **The US open carries information** (ORB): the direction of the first
   5-30 minutes beat coin flips and always-long on Nasdaq/S&P, but it didn't
   transfer to the Dow or DAX. Index intraday ideas need a second index as a
   holdout before they're believed.

## Backlog, ranked

Ranked by how much published evidence there is, whether we can get the data
free, and how cheap trading it would be.

| # | Idea | Why it's here | Data | Status |
|---|---|---|---|---|
| 1 | ~~Opening range breakout on NQ/ES~~ | Tested 4 Dec: weak (see above) | OANDA index CFD M5 | Done |
| 2 | **HVN + failed break (Orderflow Sniper, free part)**: short/long when price rejects a high-volume node with a rejection candle | Praise's TikTok (3 Dec); tests whether the level matters before paying for order flow | Free 1-min ES/NQ | Next |
| 3 | **HVN + absorption + resting limit wall** (full version of #2) | Same video; only worth it if #2 shows something | Paid Databento trades (aggressor side) + MBP-10 order book | Blocked on #2 |
| 4 | **Equity index short-term mean reversion** (IBS / RSI(2) on daily, buy weak closes above the 200-day) | Long record on US indices (Connors; Pagonidis 2014 on IBS) | OANDA index CFD daily (download D) | Queued |
| 5 | **Turn-of-month and overnight drift in indices** | Documented seasonal effects (Lakonishok & Smidt 1988; McConnell & Xu 2008) | OANDA index CFD H1/D | Queued |
| 6 | **Volatility-managed index exposure** (size by inverse recent variance) | Moreira & Muir (2017); our gold result points the same way | OANDA index CFD + gold daily | Queued |
| 7 | **Multi-asset trend** (indices, gold, silver, oil, bond CFDs together) | Trend works better across asset classes than inside FX (Hurst, Ooi & Pedersen) | OANDA CFDs daily (download) | Queued |
| 3b | **OTE pullback** (62-79% Fibonacci retracement after a swing; the free half of "OTEX") | Praise's TikTok (4 Dec) | OANDA candles (free) | Queued |
| 9 | **OTE + GEX call/put walls** ("OTEX" in full) | Same video; only if OTE alone shows something | Paid historical SPX/QQQ options open interest | Blocked on 3b |
| 8 | Absorption / exhaustion on ES/NQ footprint | Praise's earlier order-flow question | Paid Databento trades | Only if #1-3 point to futures intraday |
