# The dollar around the FX fixes

*Test of 21 Dec 2026. Source: Krohn, Mueller & Whelan, "Foreign Exchange Fixings and Returns Around the Clock", Journal of Finance (2024); sent as a kovaalpha TikTok photo post ("Day 17").*

## Intuition

Twice a day the market sets an official exchange rate that funds, index providers and companies use for their trades:

- the **ECB reference rate** at 14:15 Frankfurt, which is 13:15 London;
- the **WM/Refinitiv 4pm fix** in London, the big one.

Many of those clients are net buyers of dollars at the fix. The paper's story is that dealers know the orders are coming. They buy dollars in the hours before the fix and sell them back afterwards. So on an average day, the dollar rises from the London morning to the fix and falls back in the evening.

The TikTok's rule on EUR/USD (London time):

- sell at 07:00 and buy back at 13:15 (long the dollar into the ECB fix);
- buy at 16:00 and sell at 22:00 (short the dollar after the London fix).

The post quotes 15.6% a year from 1999 to 2019, before costs.

## Equations

For a pair $P$ and a window from local time $s$ to $e$ on day $d$, let $m_{d,s}$ be the mid price at the close of the bar ending at $s$. The dollar sign of the pair is

$$u(P) = \begin{cases} +1 & P = \text{USD/xxx (e.g. USD/JPY)} \\ -1 & P = \text{xxx/USD (e.g. EUR/USD)} \end{cases}$$

A leg that is long the dollar ($\delta = +1$, morning) or short it ($\delta = -1$, evening) takes side $q = \delta\,u(P)$ in the pair. Its returns, in basis points, are

$$r^{\text{mid}}_d = 10^4\,q\left(\frac{m_{d,e}}{m_{d,s}} - 1\right), \qquad r^{\text{net}}_d = 10^4\,q\left(\frac{x_{d,e}}{x_{d,s}} - 1\right),$$

where the entry price $x_{d,s}$ is the ask if $q = +1$ and the bid if $q = -1$, and the exit price $x_{d,e}$ is the opposite quote. So $r^{\text{mid}} - r^{\text{net}}$ is the round-trip spread, about $\text{spread}/\text{price}$.

The portfolio return on day $d$ is the equal-weight mean of the six USD majors' $r^{\text{net}}_d$. Walk-forward, deflated Sharpe and PBO are computed on that daily series, as for every other test.

## Worked example

EUR/USD on one day: 07:00 London mid 1.10000, ask 1.10007, bid 1.09993 (spread 1.3 bps). At 13:00 London the mid is 1.09980, ask 1.09987, bid 1.09973.

- The morning leg is long the dollar, so it is short EUR/USD: sell at the bid of 1.09993 and buy back at the ask of 1.09987.
- At mid: $-(1.09980/1.10000 - 1) \times 10^4 = +1.82$ bps.
- Net: $-(1.09987/1.09993 - 1) \times 10^4 = +0.55$ bps.

The 1.3 bp spread took over two-thirds of a better-than-average day. The lab's average day earns **+1.3 bps at mid**, which is just under the spread.

## What we tested

- **Grid:** 34 settings on 10 years of OANDA H1 bid/ask (Dec 2016 to Dec 2026), on EUR, GBP, AUD, CAD, CHF and JPY against the dollar.
  - Morning start 06, 07 or 08:00 London, end 13 or 14:00.
  - Evening start 16 or 17:00, end 21 or 22:00.
  - Morning only, evening only, or both.
- **Baselines:** the reversed rule; random direction on the same hours (30 seeds); random clock times with the same window lengths (30).
- **Holdouts:** before and after 2022 (when the paper went public); three crosses with no dollar leg; EUR/USD on M15 with the exact 13:15 ECB time.

## Result: No edge after costs (the effect itself is real)

| | Value |
|---|---|
| Walk-forward Sharpe | −0.53 |
| DSR / PBO | 0.00 / 0.00 |
| Settings profitable after spread | 0 of 34 |
| Settings profitable at mid | 30 of 34 |
| Frozen pick | morning 07-13: +1.30 bps mid, −0.22 net per trade |

- **The morning dollar drift is there.**
  - It is positive at mid in every year from 2016 to 2025.
  - It beats 30 of 30 random-direction runs and 93% of random clock times.
  - The reversed rule loses 2.8 bps a trade.
  - The crosses with no dollar leg show nothing, as the paper's story predicts.
- **It is smaller than the spread.**
  - It earns about 1.3 bps a day against about 1.5 bps of round-trip OANDA spread.
  - EUR/USD alone nets +0.58 bps (t 1.15), but the other five lose.
  - With the exact 13:15 ECB time on M15 (2 years), EUR/USD makes +0.17 mid and −1.26 net.
- **The evening leg is gone in this decade.**
  - It makes −0.05 to −0.23 bps at mid, before costs.
  - It loses more near 22:00 London, because spreads widen into the 17:00 New York rollover.
- **After publication** (2022 onwards), the morning leg makes +1.18 bps mid, almost unchanged, but it is still below cost.

**Verdict:** this is a real academic effect, but it is a futures or ECN-scale edge, roughly 1 bp a day. On OANDA CFDs it loses, and Alpha's spreads are wider still. Don't trade it on CFDs. It might be worth re-testing on 6E futures, where the cost is about 0.3 bps.

## How to review this PR

1. **Read the rules** in `src/quant_lab/forex/fix_flow.py`:
   - `marks` picks the bar ending at a London clock time, so the window stays in London time across daylight saving.
   - `window_trades` pays the ask to buy and the bid to sell.
2. **Run the tests:** `python -m pytest tests/forex/test_fix_flow.py`. They check:
   - winter and summer days both resolve to London 07:00 and 13:00;
   - the dollar sign for EUR/USD vs USD/JPY;
   - the spread cost.
3. **Rerun the lab:** `python fix_lab.py` (about 15 s; needs the H1 files in `data/oanda`) and compare with `reports/fx_fix_flow.txt`.
4. **Check the random walk:** `python fix_lab.py --synthetic-days 2600 --out <tmp>`. It must grade No edge, with all settings below zero after the spread.
