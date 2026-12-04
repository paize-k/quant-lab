# Strategy test: opening range breakout + 12 EMA filter

**Verdict: weak. The EMA filter makes the ORB look better, but it doesn't beat
just buying the open every day with the same stop and exit.** On Nasdaq and
S&P the best setting had a walk-forward Sharpe of 1.05, but "always long"
scored 1.00 on the same setting. On the Dow and DAX, which it never saw, the
frozen setting lost money after costs. The drawdown was 83%.

Code: `src/quant_lab/forex/strategies/orb.py` (the `ema` parameter and mode
`"ema"`), `orb_lab.py --ema 12`, `tests/forex/test_orb.py`. Report:
`reports/orb_ema12.html` (run `python orb_lab.py --ema 12 --idea orb-ema-filter`
with the M5 files for SPX500_USD, NAS100_USD, US30_USD and DE30_EUR in
`data/oanda`).

---

## 1. The idea in plain words

The quantlabs TikTok Praise sent on 4 Dec takes the opening range breakout
from [strategy-orb.md](strategy-orb.md) and adds one rule: **only trade in
the direction of the 12-period EMA.** If the first candle closes up but price
is below the 12 EMA, skip the day. The video claims a profit factor of 1.29
over 1,448 trades.

The intuition is reasonable. An opening move against the short-term trend is
more likely to be noise, so filtering it out should drop losing days.

## 2. The maths

The EMA of 5-minute closes with period `n`:

```
α = 2 / (n + 1)          (n = 12  →  α ≈ 0.154)
EMA_t = α × close_t + (1 − α) × EMA_{t−1}
```

A 12-bar EMA on 5-minute bars weights roughly the last hour. At 09:35 that
hour is mostly the pre-market, so "close above the EMA" mostly asks: **has
the open moved above where the futures traded before the bell?**

Two ways to use it were tested:

* **Filter (mode `candle`, `ema=12`):** take the first candle's direction, but
  skip a long if `close ≤ EMA` and skip a short if `close ≥ EMA`.
* **Direction (mode `ema`):** ignore the candle; go long if `close > EMA`,
  short if `close < EMA`. This trades every day.

**Worked example.** NAS100 pre-market EMA at 20,000. The first 5-minute
candle opens at 20,010 and closes at 20,030 (up). The close is above the EMA,
so the filter allows the long. If that candle had instead closed at 19,995,
still up from a 19,990 open, the close is below the EMA and the day is
skipped.

## 3. Grid and baselines

Grid: opening range (5 or 15 minutes) × mode (candle+filter, ema) × stop
(other side of the range, or 10% of daily ATR) × target (2R or 10R) = 16
settings. Everything else is the same as the ORB test: bid/ask fills, entry at
the next bar's open, one trade per index per day, flat by the close.

Baselines for the frozen setting:

* the same setting **without the EMA** (`ema=0`, candle direction)
* **always long**, same stop and exit
* **coin-flip direction** (30 seeds) and **every trade reversed**

## 4. Results

**Discovery (Nasdaq 100 + S&P 500 CFDs, 5-minute, 8 years, 16 settings):**

| | |
|---|---|
| Walk-forward Sharpe (unseen years) | 1.05 |
| Naive best / median / all-settings blend | 0.94 / 0.39 / 0.74 |
| Deflated Sharpe | 0.71 |
| PBO | 0.08 |
| Grade from the numbers alone | Promising |

**Frozen setting** `or5, mode ema, stop atr, rr 10`: Sharpe 0.94, +0.221R at
mid, +0.166R after costs, 512 trades a year (about 10 a week across the two
indices), +125% a year at 0.5% risk, **83% drawdown**.

**Baselines, same stop and exit:**

| Version | Avg R at mid | Avg R after costs | Sharpe |
|---|---|---|---|
| ORB + EMA direction (frozen) | +0.221 | +0.166 | 0.94 |
| Same setting, no EMA (candle direction) | +0.171 | +0.117 | 0.69 |
| **Always long** | | **+0.237** | **1.00** |
| Coin-flip direction (30 seeds, mean) | | | 0.11 |
| Every trade reversed | | | −0.76 |

The EMA does improve on the plain candle (0.94 vs 0.69), and it beat all 30
coin flips. But **always long beats both.** With a 10R target on a tight
stop, this setting is mostly "hold the index from 09:35 to 16:00". US
indices went up a lot over 2018-2026, so whatever is long most often wins. The
EMA helps because it is long more often than the candle in an uptrend, not
because it predicts the day.

The 10R rows beat the 2R rows in every pair (all 8 of the 10R settings were
profitable, against 5 of 8 at 2R). That points the same way: the money comes
from holding trend days, and in this sample trend days were mostly up days.

**Untouched data (Dow 30 and DAX, never used to pick anything):**

| Data | Frozen setting Sharpe | Avg R at mid | Avg R after costs | Settings positive |
|---|---|---|---|---|
| Dow 30 | −0.22 | +0.037 | −0.015 | 0 of 16 |
| DAX (Frankfurt open) | −0.22 | +0.059 | −0.018 | 3 of 16 |

## 5. Reading this honestly

* **Why weak, not Promising:** the grade rule only looks at walk-forward
  Sharpe and PBO. It can't see that a dumber rule (always long) did better,
  or that the holdouts failed. Both of those matter more here.
* **The claimed PF 1.29** is believable on a US index over a bull market.
  What the video doesn't show is that buying the open every day, with the
  same stop and exit, does at least as well.
* **What would change the verdict:** a period where indices fell for months
  (2022 was one, and it's inside our 8 years) and the EMA version held up
  while always-long didn't. This run didn't split results by year, so that
  check is still open.
* **Compared with plain ORB (PR #28):** that test's frozen setting
  (`or15 breakout range rr2`) clearly beat always-long. This one doesn't.
  So the EMA filter moved the best settings toward long-bias, not toward a
  better signal.

## 6. Pitfalls this test avoids

* **Long bias:** the always-long baseline with the same stop and exit. It's
  the single most important check for any intraday index strategy.
* **Look-ahead in the EMA:** the EMA is updated with each bar's close before
  that bar's signal, and the entry fills at the next bar's open.
* **Selection:** 16 settings, scored walk-forward, with the deflated Sharpe
  for 16 tries.

## 7. Self-check questions

1. A 12-bar EMA on 5-minute bars at 09:35 New York: which prices is it mostly
   made of, and why does that matter?
2. Why does a 10R target with a stop of 10% of ATR behave almost like
   "hold until the close"?
3. The EMA version had PBO 0.08 and walk-forward Sharpe 1.05. Why isn't that
   enough to call it Credible here?

---

## How to review this PR

This PR is docs and the strategy log only. The code (the `ema` parameter,
mode `"ema"`, the lab's `--ema` flag and the no-filter baseline) merged in
PR #32.

1. **Numbers:** compare section 4 with the console output in the PR
   description. They should match line for line.
2. **Strategy log:** `python log_strategy.py list` should show
   `orb-ema-filter` as Weak with WF +1.05. `python log_strategy.py check`
   should pass.
3. **Scoreboard:** one new row, lesson 7 added, backlog row 10 marked done.
4. **Optional rerun** (uses all cores):
   `python orb_lab.py --ema 12 --idea orb-ema-filter`. The dashboard's
   Strategy search tab shows the progress bar while it runs.
