# Strategy test: three beginner "smart money" setups

**Verdict: no edge.** I tested the liquidity sweep reversal, supply and demand
zones with a confirmation candle, and break and retest, all with 2R or 3R
targets. None of the 22 settings made money after costs on 8 years of Nasdaq
and S&P 5-minute candles. The best one made +0.07R a trade before costs and
lost 0.04R after them. Walk-forward Sharpe was −0.69 and deflated Sharpe 0.00.
On the untouched Dow, DAX and gold data, 1 of 66 setting runs was barely
positive. Before costs, almost every setting is within ±0.05R of zero, which
is what a coin flip gives.

Code: `src/quant_lab/forex/strategies/smc.py` (the three setups),
`smc_lab.py` (the test), `tests/forex/test_smc.py` (8 tests). Runtime on
Praise's PC: about 40 minutes. Output: `reports/smc.html`.

---

## 1. The idea

An experttradingschool TikTok (watched with `watch_video.py`, Dec 2026) gives
beginners three "smart money concepts" setups, each aiming for at least 2R:

1. **Liquidity sweep.** Stops cluster under obvious lows and above obvious
   highs. Big players push price through them to fill their orders, then
   price snaps back. Trade the snap back.
2. **Supply and demand.** A strong move that breaks structure starts from a
   small "base" where big orders sat. When price returns to that base, the
   leftover orders push it away again. Wait for a confirmation candle there.
3. **Break and retest.** A level touched several times breaks. Old resistance
   becomes support, so buy the first pullback that holds it.

## 2. The rules as equations

Bars are 5-minute candles. ATR is a 14-bar Wilder average of the bar's true
range. A swing high is a bar whose high is the highest of the `k` bars either
side; it's only known `k` bars later. Longs are shown, shorts mirror them.
Every entry is at the next bar's open after the signal bar closes. Stop and
target are measured from the signal bar's close `C`:

```
risk R = C − stop          target = C + rr × R          rr ∈ {2, 3}
```

**Sweep.** Level `L` is the previous session's low, or the last confirmed swing
low (`k` = 3 or 12):

```
signal:  low < L < close            (traded through it, closed back above)
stop  =  low − 0.1 × ATR            each level only once
```

**Zone.** An impulse bar breaks the last swing high `H`:

```
high − low ≥ m × ATR  (m ∈ {1.5, 2.5}),  close > open,  prev close ≤ H < close
zone = [min low, max high] of the b bars before it  (b ∈ {1, 3})
```

Within 36 bars, the first bar that dips into the zone (`low ≤ zone high`) and
is a bullish engulfing, or a hammer (lower wick ≥ 2 × body, close in the top
third), is the entry. Stop = zone low − 0.1 × ATR. A close below the zone kills
it.

**Retest.** A level is a swing high with at least `n` swing highs (`n` ∈ {2, 3})
within 0.25 × ATR of it in the last `w` bars (`w` ∈ {48, 144}). Break: the
previous close is at or below it and this close is above. Within 36 bars, a bar
with `low ≤ level + 0.25 ATR` and `close > level` is the entry. Stop = that
bar's low − 0.1 × ATR.

Trades only in the cash session (NY 09:30–15:00 for entries, flat by 16:00;
DAX 09:00–16:30/17:30; gold 08:00–15:00/16:00 NY), at most 3 a day, one at a
time.

## 3. Worked example

S&P at 5,000. The previous session's low was 4,990. At 10:15 a bar trades to
4,986, then closes at 4,993: a sweep. ATR is 4 points.

```
stop   = 4,986 − 0.1 × 4 = 4,985.6
R      = 4,993 − 4,985.6 = 7.4 points
target = 4,993 + 2 × 7.4 = 5,007.8
```

The spread is about 0.5 points, so a round trip costs about 0.07R before the
trade has done anything. With a 2R target and no edge, you win about a third
of the time: (1/3 × 2) − (2/3 × 1) = 0 before costs, −0.07R after.

## 4. Results

| | Avg R at mid | Avg R after costs | Sharpe |
|---|---|---|---|
| Best setting (retest, 3 touches, 48 bars, 3R) | +0.066 | −0.044 | −0.26 |
| Same moments, random direction (30 seeds) | +0.028 | −0.089 | −0.58 |
| Long setups only | | −0.097 | −0.46 |
| Every trade reversed | | | −0.95 |
| Dow (untouched) | +0.026 | −0.098 | −0.58 |
| DAX (untouched) | +0.086 | −0.095 | −0.50 |
| Gold (untouched) | +0.012 | −0.337 | −2.31 |

* Walk-forward Sharpe −0.69, deflated Sharpe 0.00, PBO 0.22. The all-settings
  blend Sharpe was −3.21.
* Sweeps of the last swing: 700–1,300 trades a year, about 0.00R at mid.
  Sweeps of yesterday's high/low: −0.01 to −0.02R at mid.
* Zones: −0.01 to −0.04R at mid in every version.
* Retests: from −0.10 to +0.07R at mid. The best one is the one walk-forward
  picked last, and it beat only 80% of coin flips at the same moments.
* Untouched data: 1 of 22 settings positive on the Dow (Sharpe 0.01), 0 of 22
  on the DAX and gold. Average R at mid across settings was −0.003, −0.001
  and +0.005.

## 5. Why it fails

The setups find real things: sweeps, bases and retests all happen. But price
after them is close to a coin flip. A 2R or 3R target with a tight stop then
wins about 1 in 3 or 1 in 4, which nets out near zero. The tight stops are
the problem for costs. A stop 0.1 ATR beyond a 5-minute wick is a few points,
so the spread is 5–15% of the risk on every trade. The setup would need to be
right far more often than chance just to pay that.

On a pure random walk, the same lab also graded "No edge" (−1.41 WF Sharpe), so
the test isn't biased against the idea.

## 6. Self-check questions

1. A setup wins 35% of the time at 2R. What's the edge before costs? (0.35 ×
   2 − 0.65 = +0.05R.) And after a 0.1R round-trip cost? (−0.05R.)
2. Why is "the same moments, random direction" the right baseline here? (It
   keeps the timing and stop geometry and only removes the setup's direction
   call, so it tests exactly the claim.)
3. Why do tighter stops make costs worse, not better? (The spread is fixed in
   points, so a smaller R makes it a bigger share of each trade.)

## How to review this PR

1. `src/quant_lab/forex/strategies/smc.py`: check `_confirm_swings` (a swing
   is only added `pivot` bars after it), and that each setup is evaluated
   *before* the current bar can become a swing. Check `_sweep` (close back
   inside, each level once), `_zone` (impulse breaks the last swing, the zone
   is the bars before it, confirmation inside) and `_retest` (multi-touch
   level, close above, then a dip that holds).
2. `tests/forex/test_smc.py`: confirmation candles, a sweep and a non-sweep, a
   zone entry on a hammer, a double-top retest, the flip and long-only
   baselines, and flat by the close.
3. `smc_lab.py`: the 22 settings, baselines and the Dow/DAX/gold holdouts.
4. Run it: `python -m pytest -q tests/forex/test_smc.py`, then
   `python smc_lab.py` (about 40 minutes), and compare with the table above.
