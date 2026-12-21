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
| 2026-12-13 | Copy Congress members' disclosed stock trades (buy the day after filing, hold 5/21/63 days, vs SPY), 24 settings | Praise's TikTok (Alex Carter, "Claude becomes an AI trader") | capitolstockwatch.com 2026 filings (97 members, 3,482 copies) + Yahoo daily prices | 0.38 | Weak (no edge for a copier; 1 year only) | Video's version (every purchase, 21 days): −0.10% vs SPY a copy, 47% beat SPY, no better than random stocks on the same dates. DSR 0.45, PBO 0.85; 7/24 settings positive. Members' own timing also lost (−0.51%). Only hint: fast filers (≤14 days), +0.1-0.6% a copy, t < 1. Not tradeable on Alpha (no single stocks). | PR #43, `docs/theory/strategy-congress-copy.md` |
| 2026-12-13 | Three beginner SMC setups (liquidity sweep reversal, supply/demand zone + confirmation candle, break and retest; 2R/3R), 22 settings | Praise's TikTok (experttradingschool, transcribed) | NAS100 + SPX500 CFD M5 8y; holdout Dow, DAX, gold M5 | −0.69 | No edge | DSR 0.00, PBO 0.22. 0/22 settings positive after costs; best (retest of a triple top, 3R) +0.07R at mid, −0.04R net, beat 80% of coin flips at the same moments. 1/66 holdout runs positive. Spread is 5-15% of the tight 5-min stops. | PR #43, `reports/smc.html`, `docs/theory/strategy-smc-three.md` |
| 2026-12-13 | ORB: first 5-min candle vs 12 EMA, enter at its close, trailing stop or EMA exit (quantlabs "982%", as spoken), 24 settings | Praise's TikTok (transcribed) | NAS100 + SPX500 CFD M5 8y; holdout Dow, DAX | 1.00 | Weak | Promising on the numbers (DSR 0.82, PBO 0.23), but always-long with the same exit made +0.122R vs +0.128R a trade, and a fixed 10R target beat the trails. Dow −0.03, DAX −0.30 Sharpe; 73% drawdown. Same story as PR #34. | PR #43, `reports/orb_ema12_trail.html`, `docs/theory/strategy-orb-ema-trail.md` |
| 2026-12-13 | EMA9 crosses session VWAP (OHLC4): long above, short below, out on a break of EMA9, 16 settings | Praise's Instagram reel (algo.jan automating austin.daytrades; claimed MES 3m 2025-26 +200%, PF 2.17) | NAS100 + SPX500 CFD M5 8y; holdout Dow, DAX | −0.40 | No edge | DSR 0.00, PBO 0.02. 0/16 positive after costs; best +0.077R at mid, 0.000R net, DD 46%. Coin flip at the same crosses +0.060R at mid, so direction adds little. 2025 −4.2%, 2026 −0.1%. Dow/DAX Sharpe −1.07/−1.16. | PR #43, `reports/vwap_ema.html`, `docs/theory/strategy-vwap-ema9.md` |
| 2026-12-14 | Quarterly theory / quarter sequence (Q2 sweeps one side of Q1, trade the Q3 reversal; day and 90-min session cycles; "Q3 + Q3" alignment), 24 settings | Praise's TikTok (chronoscrt; video has no rules, so Daye's standard rules) | NAS100 + SPX500 CFD M5 8y; holdout Dow, DAX, gold | −0.23 | No edge | DSR 0.01, PBO 0.45. 15/24 settings positive after costs, but walk-forward lost. Best (day cycle, Wednesdays, exit 12:00) +0.27R, t 1.9: chance level for 24 tries; a 30-min shifted clock did better; Dow +0.01R, DAX −0.03R, gold +0.06R. Faint US-morning reversal of the overnight sweep, too small to trade. | PR #43, `reports/quarters.txt`, `docs/theory/strategy-quarter-sequence.md` |
| 2026-12-16 | Powell model ("leaked Powell notes": London sweeps and rejects PDH/PDL/Asia → NY bias the other way; NY sweep + CISD entry; swing or 5-10 pt stop; trailing stop, DOL target or 2R; premium/discount, SMT), 24 settings | Praise's TikTok (ronin_ce photo post, ICT-style course slides) | NAS100 + SPX500 CFD M5 8y; holdout Dow, DAX, gold | −1.07 | No edge | DSR 0.00, PBO 0.01. 5/24 positive after costs (swing stops only). Last pick (swing stop, trail, premium) +0.027R, t 0.6, 2023 −31.6R. London bias adds ~0.03-0.06R over random times/directions, about the spread. SMT made it worse (−0.16R); 5-pt stops lose 0.3-0.5R to the spread. Dow −0.05R, DAX −0.03R, gold −0.14R. | PR #43, `reports/powell.txt`, `docs/theory/strategy-powell-model.md` |
| 2026-12-16 | Adaptive candle pattern (EUR/USD H1: green candle, big body, long upper wick, no lower wick vs last 5 days → buy at close, exit 1h; no trades 17-19 NY), 27 settings | Praise's TikTok (tradebydata, citing Orquín-Serrano 2020, *Mathematics*) | OANDA EUR/USD H1 10y; holdout 5 majors | −0.77 | No edge | DSR 0.01, PBO 0.89. 0/27 positive after costs (24/27 before). Video's rule +1.03 bps mid, −0.30 net (spread 1.33 bps), 3/11 years positive. Beats random same-hour bars in 30/30 seeds, so a faint pre-cost signal, but smaller than the spread; video's own claim is ~0.3 pip/trade. Lost on GBP, JPY, AUD, CHF, CAD. | PR #43, `reports/candle.txt`, `docs/theory/strategy-adaptive-candle.md` |
| 2026-12-21 | Gold around US news (CPI, NFP, PCE, FOMC): follow or fade the first 1/5-min move, enter 5 or 15 min after (Alpha's news rule), hold 15m-4h, 72 settings | Praise's idea | OANDA XAU/USD M1 Dec 2018-Dec 2026, 355 releases; baseline same clock time on no-news days | −0.57 | No edge | DSR 0.06, PBO 0.68. 11/72 positive after costs (36/72 before). Last pick (fade FOMC, hold 60m) +3.8 bps, t 0.5, 8/yr, 2022 is all the profit. 08:30 releases partly reverse (+1.4 bps mid) but spread ~2 bps; spread right after news 2.5 vs 1.8 bps. Entering +1m (not allowed on Alpha) no better. | PR #45, `reports/gold_news.txt`, `docs/theory/strategy-gold-news.md` |
| 2026-12-21 | Intraday index momentum (Gao et al. 2018: last 30 min follows the morning) + overnight gap fade (Lou-Polk-Skouras 2019), 16 + 12 settings | Research shortlist (peer-reviewed) | OANDA M5 NAS100+SPX500 Dec 2018-Dec 2026; holdouts US30, DAX; baselines random direction, always long, reversed | −0.66 / −0.28 | No edge | Momentum DSR 0.24, PBO 0.60; the paper's first-30-min rule loses even at mid (−0.32 bps). Best signal (prior half hour) +0.8 bps mid, +0.1 net, profitable 2020-22 only, DAX holdout loses. Gap fade DSR 0.07, below always long. Edge ~1 bp vs 0.5-1 bp CFD cost: futures only. | PR #45, `reports/intraday_momentum.txt`, `docs/theory/strategy-intraday-momentum.md` |
| 2026-12-21 | Multi-asset trend (Moskowitz-Ooi-Pedersen 2012, Hurst-Ooi-Pedersen 2017): sign of 1/3/6/12-month return or blend, vol-sized, weekly/monthly, all 55 CFDs or no FX, 20 settings | Research shortlist (peer-reviewed) | OANDA daily Dec 2006-Dec 2026: 10 indices, 11 commodities, 6 bonds, 28 FX; funding at policy rates + markup; baselines random signs, always long, reversed | −0.14 | No edge | DSR 0.03, PBO 0.22, 0/20 positive. Signal is real (beats 30/30 random-sign runs; reversed −0.98) but OANDA financing kills it: Sharpe +0.37 at 0% markup, +0.16 at 1%, −0.14 at OANDA's 2.5%. Costs ~5.5%/yr at 10% vol. Futures only; not Alpha (weekend holds). | PR #45, `reports/multi_asset_trend.txt`, `docs/theory/strategy-multi-asset-trend.md` |
| 2026-12-21 | IBS / RSI(2) mean reversion on US index cash sessions (buy IBS<0.1-0.2 at the close, out IBS>0.7 or 3-10 days), 16 settings; decided at 15:55, filled at 16:00 | Research shortlist (Connors & Alvarez; index ETF studies) | OANDA M5 NAS100+SPX500 Dec 2018-Dec 2026; holdouts US30, DAX; random-date and always-long baselines | **1.47** | Weak (PBO 0.52; 0.33 if decided at the close = Promising) | DSR 0.96, all 16 settings positive (0.49-1.24), beats 30/30 random-date runs, 12% time in market vs always long 0.64; spread x2 1.29; US30 0.80 (t 2.1) but DAX 0.00; only 7 yrs, ~115 trades/index. Best candidate so far: paper trade next. | PR #45, `reports/anomalies.txt`, `docs/theory/strategy-anomalies.md` |
| 2026-12-21 | Turn of the month on 10 index CFDs (last 1-2 to first 2-4 days, optional 200d filter), 12 settings | Ariel 1987; Lakonishok-Smidt 1988; McConnell-Xu 2008 | OANDA daily 2006-2026; random mid-month windows, always long | 0.35 | Promising (thin) | DSR 0.53, PBO 0.48; beats 87% of random windows but always long 0.31 over 20 yrs; JP225 loses. Not worth a bot. | PR #45, same |
| 2026-12-21 | Dollar around the FX fixes (Krohn-Mueller-Whelan 2024): long USD 06-08:00 to 13-14:00 London (ECB fix), short USD 16-17:00 to 21-22:00 (after the 4pm fix), morning/evening/both, 34 settings | kovaalpha TikTok "Day 17" (peer-reviewed paper) | OANDA H1 bid/ask Dec 2016-Dec 2026, 6 USD majors; holdouts 3 crosses, EUR/USD M15 exact 13:15, pre/post 2022; random direction and random clock baselines | −0.53 | No edge | DSR 0.00, 0/34 net positive (30/34 at mid). Morning dollar drift is real: +1.3 bps mid, positive every year 2016-25, beats 30/30 random-direction and 93% random-clock runs, crosses show nothing. But OANDA spread ~1.5 bps eats it (−0.22 net). Evening leg gone at mid. Futures/ECN only. | `reports/fx_fix_flow.txt`, `docs/theory/strategy-fx-fix-flow.md` |
| 2026-12-21 | Vol-managed long SPX/NAS/US30/DAX/gold (target/vol or /variance, 1-3m, cap 1-2x), 8 settings | Moreira-Muir 2017; Cederburg et al. 2020 | OANDA daily 2006-2026; buy-and-hold at equal exposure | 0.65 | Weak | DSR 0.98 but PBO 0.78; Sharpe 0.51 vs buy-and-hold 0.50 at equal exposure, only drawdown smaller (23% vs 30%). | PR #45, same |
| 2026-12-21 | FX carry G8 (top/bottom 1-3, weekly/monthly, optional momentum filter), 12 settings, 20 yrs | Lustig-Roussanov-Verdelhan 2011 | OANDA daily 2006-2026, BIS rates from 2004, 1% fee; random rankings, reversed | 0.22 | Weak | DSR 0.62, PBO 0.63; beats 30/30 random rankings, reversed -0.49; 2008 -17%. | PR #45, same |
| 2026-12-21 | Pre-FOMC drift (long 14:00 NY day before to 13:50 on the day) | Lucca-Moench 2015; Kurov et al. 2021 | OANDA M5 2018-2026, 62-63 events; random non-FOMC days | — | Not graded (suggestive) | NAS100 +32 bps/event t 2.5, SPX500 +19 t 2.2, US30 +11 t 1.5; ~half from 2022; needs more random draws. 8/yr: an add-on at most. | PR #45, same |
| 2026-12-21 | Combinations of trend, carry, turn of month, vol-managed (15 inverse-vol mixes) + IBS mixes | Praise: try combos | OANDA daily 2006-2026; IBS mixes 2019-2026 | 0.08 | Weak | No mix beats vol-managed alone (0.51); IBS alone 1.24 beats every IBS mix (0.82-1.04). | PR #45, same |
| 2026-12-13 | Gold overnight-range breakout ("12 exact rules": 00:00-05:55 UTC range, 06:00 candle with 61-day trend, stop order at the edge, 0.75x range stop, 3R, lock +2R), 243 settings | Praise's TikTok (quantlabs, a viewer's gold strategy) | OANDA XAU_USD M5 bid/ask Dec 2018-Dec 2026; holdout NAS100, SPX500 M5 | 0.15 | Weak (not tradeable) | DSR 0.35, PBO 0.42. Exact rules +0.03R/trade (118 trades, t 0.24): −10.9R in 2019-2023, +14.5R in 2024-2026 (the years the viewer showed). Beat 67% of 1,000 random traders and lost to random direction on the same days. Lost on Nasdaq and S&P. Best grid cells (t ≈ 2) are within what random walks give. | PR #43, `docs/theory/strategy-gold-overnight-breakout.md` |
| 2026-12-13 | Trade memory (kNN: take a trade only if the most similar past trades made money), 12 settings | Praise's TikTok (Jesse Rutkowski, AI trader with vector memory) | Filter on ORB (NAS100 + SPX500 M5) and gold RSI + STD (XAU M15), OANDA bid/ask, Dec 2018-Dec 2026 | ORB 0.10, gold −0.71 | No edge | Out of sample, memory took away from ORB (WF Sharpe 0.10 vs 0.65 taking every trade); hindsight best setting +0.073R vs +0.043R. Gold: memory only cut losses (−0.073R, 8% of trades). Taken-vs-skipped gaps (+0.02R median) are below the +0.05R a pure random walk gives. A first "Promising" gold result was a look-ahead bug (trades stopped on their entry bar were in their own memory), now fixed and tested. | PR #43, `docs/theory/strategy-trade-memory.md` |
| 2026-12-06 | Gold session breakout (hourly, flat by 16:00 NY), 16 settings | Own idea, for the Alpha Direct copy alerts | XAU_USD H1 10y; holdout 7 majors H1 | −0.17 | No edge | DSR 0.01, PBO 0.18. Frozen setting ≈ break-even after costs (−0.002R); beats 87% of coin flips but always-long on the same breakouts lost (Sharpe −0.88). 0/16 settings positive on the majors. Only ~20% of last year's signals fit 0.01 lot under $25. **Paper bot added** for copy alerts (`run_forex_bot.py --strategy gold`). | PR #41, `reports/gold_session.html`, `docs/theory/gold-paper-bot.md` |
| 2026-12-07 | Gold RSI + rising STD momentum (1/5/15 min) | Praise's own hand-traded setup | OANDA XAU_USD M1/M5/M15 bid/ask, Dec 2018-Dec 2026, 18 settings | −3.84 | No edge | 0/18 profitable after the spread, best +0.007R before it. No better than random bars; RSI alone did the same as RSI + STD. Spread is 0.17-0.65R a trade with 1-ATR stops on 15-1 min. At 0.03 lots: −$59 to −$75 a month. | this PR, `docs/theory/strategy-gold-rsi-std.md` |
| 2026-12-05 | Sequential SMT (ES vs NQ divergence across consecutive quarters; before-the-news sub-test) | Praise's TikToks (@apollommxm) | ES + NQ 1-min futures 2016-2026, 48 settings; holdout YM vs ES | −1.02 | No edge | 0/48 profitable after costs, 12/48 before (90-min only, ~+0.01R, same as on a random walk). Frozen setting no better than random minutes or sweeps without SMT; Q3→Q4 not strongest; YM vs ES 0/48. Before CPI/jobs: signal on 87% of news days vs 83% of others, direction hit 48%. | this PR, `docs/theory/strategy-ssmt.md` |
| 2026-12-05 | **Rerun on 10 years of ES/NQ futures** (ORB, ORB + EMA, HVN, OTE, ledges) | London Strategic Edge 1-min futures | ES + NQ 1-min/M5 2016-2026, futures costs; holdout YM, DAX CFD | ORB 0.63 | No grade changes | ORB picked the paper bot's setting again with the same edge (+0.04R/trade after costs) but DSR fell to 0.12; Dow 0.15, DAX −0.10. ORB + EMA still no better than always-long. HVN, OTE no edge. Ledges over 2,488 sessions: LVNs bounce ~3 points more than random in the first hour (real but tiny), model loses after costs. | this PR, PR #38, `docs/theory/rerun-lse-futures.md` |
| 2026-12-04 | OTE pullback (62-79% fib, the free half of OTEX), 24 settings | Praise's TikTok / ICT | NAS100 + SPX500 CFD M5 8y; holdout Dow, DAX | −0.39 | No edge | 0/24 settings profitable, even before costs (best −0.002R at mid). No better than the same setups at a random 30-90% depth. 0/24 positive on the Dow and DAX. OTE + GEX now blocked. | PR #36, PR #35 (code), `reports/ote.html`, `docs/theory/strategy-ote.md` |
| 2026-12-04 | ORB + 12 EMA filter (quantlabs), 16 settings | Praise's TikTok | NAS100 + SPX500 CFD M5 8y; holdout Dow, DAX | 1.05 | Weak | Promising on the numbers (DSR 0.71, PBO 0.08), but always-long with the same stop and 10R exit did better (Sharpe 1.00 vs 0.94). The EMA mostly adds long bias. Lost after costs on the Dow and DAX; 83% drawdown. | PR #34, `reports/orb_ema12.html`, `docs/theory/strategy-orb-ema.md` |
| 2026-12-04 | HVN failed break (Orderflow Sniper, free part), 24 settings | Praise's TikTok | NAS100 + SPX500 CFD M5 8y; holdout Dow, DAX | −0.71 | No edge | 0/24 settings profitable, even before costs; no better than the same rejection-candle rule at random price levels. 0/24 positive on the Dow and DAX. | PR #30, `reports/hvn_break.html`, `docs/theory/strategy-hvn-break.md` |
| 2026-12-04 | Opening range breakout (ORB), 24 settings | Zarattini & Aziz 2023 | NAS100 + SPX500 CFD M5 8y; holdout Dow, DAX | 0.83 | Weak | Promising on discovery (DSR 0.52, PBO 0.45; beats coin flips and always-long), but flat on the Dow and DAX it never saw. Candidate for a paper forward test only. **Paper bot running since 4 Dec 2026** (frozen `or15 breakout range rr2`, NAS100 + SPX500, OANDA practice; PR #29, `docs/theory/orb-paper-bot.md`). | PR #28, `reports/orb.html`, `docs/theory/strategy-orb.md` |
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
6. **Volume-profile and Fibonacci levels haven't mattered** (ledges PR #22,
   HVN break, OTE): three times now, trading reactions at the "special" price
   did no better than the same rules at a random price. Level-based ideas
   need a random-level baseline.
7. **Always-long is the baseline that bites on indices.** Adding a trend
   filter to ORB raised its Sharpe, but buying the open every day with the same
   stop and exit did just as well. Any index idea that is long more often than
   short has to beat that, not just coin flips.
8. **More data mostly confirmed, rarely rescued.** Ten years of futures with
   real volume and lower costs gave the same grades as the CFD tests. The one
   new fact: in the first hour, LVNs bounce slightly more often than random
   levels (ledges, 2,488 sessions). It's a real effect, but smaller than the
   cost of a trade.
9. **A pattern that shows up every day can't carry much information.** Two
   correlated indices almost never break a level on the same minute, so SMT
   divergence appears in most quarters (about 7,000 times a year on 90-minute
   cycles). Its trades did no better than random minutes. Baselines that pick
   "random" times must not peek at the path that made the signal.

## Backlog, ranked

Ranked by how much published evidence there is, whether we can get the data
free, and how cheap trading it would be.

| # | Idea | Why it's here | Data | Status |
|---|---|---|---|---|
| 1 | ~~Opening range breakout on NQ/ES~~ | Tested 4 Dec: weak (see above) | OANDA index CFD M5 | Done |
| 2 | ~~HVN + failed break (Orderflow Sniper, free part)~~ | Tested 4 Dec: no edge, no better than random levels | OANDA index CFD M5 | Done |
| 3 | **HVN + absorption + resting limit wall** (full version of #2) | Same video; #2 showed nothing, so the order flow would have to be the whole edge | Paid Databento trades (aggressor side) + MBP-10 order book | Parked |
| 4 | **Equity index short-term mean reversion** (IBS / RSI(2) on daily, buy weak closes above the 200-day) | Long record on US indices (Connors; Pagonidis 2014 on IBS) | OANDA index CFD daily (download D) | Queued |
| 5 | **Turn-of-month and overnight drift in indices** | Documented seasonal effects (Lakonishok & Smidt 1988; McConnell & Xu 2008) | OANDA index CFD H1/D | Queued |
| 6 | **Volatility-managed index exposure** (size by inverse recent variance) | Moreira & Muir (2017); our gold result points the same way | OANDA index CFD + gold daily | Queued |
| 7 | **Multi-asset trend** (indices, gold, silver, oil, bond CFDs together) | Trend works better across asset classes than inside FX (Hurst, Ooi & Pedersen) | OANDA CFDs daily (download) | Queued |
| 3b | ~~OTE pullback (62-79% Fibonacci retracement after a swing; the free half of "OTEX")~~ | Tested 4 Dec: no edge, no better than random depths | OANDA index CFD M5 | Done |
| 9 | **OTE + GEX call/put walls** ("OTEX" in full) | Same video; OTE alone showed nothing | Paid historical SPX/QQQ options open interest | Blocked |
| 10 | ~~ORB first candle + 12 EMA filter (quantlabs)~~ | Tested 4 Dec: weak, no better than always-long | OANDA index CFD M5 | Done |
| 11 | **IV expected-move bands** ("IV walls", ATrain Trades) | Praise's TikTok (4 Dec); price ± price × IV × √T as reversal zones | OANDA M5 + free daily VXN/VIX | Queued |
| 12 | **Volatility-band HOD/LOD fade** (stakeof "91% win rate") | Praise's TikTok (4 Dec); GARCH/ATR bands from the open, optional Hurst < 0.5 filter; shares a lab with #11 | OANDA index CFD M5 | Queued |
| 8 | Absorption / exhaustion on ES/NQ footprint | Praise's earlier order-flow question | Paid Databento trades | Only if #1-3 point to futures intraday |
