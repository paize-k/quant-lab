# Strategy test: OTE pullback (62-79% Fibonacci) on index CFDs

**Verdict: no edge.** All 24 settings lost money after costs on Nasdaq and
S&P. Before costs the best of them was about break-even. None was positive on
the Dow or DAX. A limit order in the 62-79% "optimal trade entry" zone did
about as badly as the same order at a **random depth** of the move. So the
Fibonacci numbers add nothing that 8 years of 5-minute candles can see.

Code: `src/quant_lab/forex/strategies/ote.py` (rules), `ote_lab.py` (the
test), `tests/forex/test_ote.py` (all merged in PR #35). Report:
`reports/ote.html` (run `python ote_lab.py --idea ote-pullback` with the M5
files for SPX500_USD, NAS100_USD, US30_USD and DE30_EUR in `data/oanda`).

---

## 1. The idea in plain words

Praise's "OTEX" TikTok (4 Dec) combines two ICT ideas. The first is the
**optimal trade entry (OTE)**. After a strong move that breaks structure,
for example a new high above the last swing high, wait for price to pull
back 62-79% of that move, then buy. The second adds options "call/put walls"
(GEX) to pick which pullbacks to take. That part needs paid options data.

This test covers the first part. If the OTE zone itself showed an edge,
the options layer could be worth paying for. It doesn't, so it isn't.

## 2. The maths

**Swings.** Bar `i` is a swing high if its high is the highest of the
`k` bars on each side (a "fractal"). You only know that `k` bars later, so
the swing is confirmed at bar `i + k`. Using it any earlier would peek into
the future.

**The setup (bullish).** A new swing high `H` is confirmed, it's above the
previous swing high (structure broken), and the move from the last swing low
`L` is big enough: `H − L ≥ m × daily ATR`, with m = 0.25 or 0.5.

```
leg    = H − L
entry  = H − fib × leg          (fib = 0.62, 0.705 or 0.79)
stop   = L − 0.02 × ATR
target = H                      ("swing")   or   H + 0.27 × leg   ("ext")
```

**Worked example.** NAS100: L = 19,989, H = 20,031, so leg = 42.
With fib = 0.705, entry = 20,031 − 0.705 × 42 = 20,001.4. The stop is just
below 19,989, so risk ≈ 12.4 points. The target is 20,031, so reward ≈ 29.6
points, about 2.4R.

That reward-to-risk is the attraction. Deeper entries risk less and aim for
more:

```
reward / risk ≈ fib / (1 − fib)      0.62 → 1.6R    0.705 → 2.4R    0.79 → 3.8R
```

The catch is that the deeper the pullback, the more often it's the start of
a reversal rather than a pause, and the stop is hit. The win rate falls as
the reward rises. The edge comes down to whether the zone shifts that
balance.

## 3. Rules

Cash session only (09:30-16:00 New York; DAX 09:00-17:30 Frankfurt). Swings
reset each day. A buy limit is re-sent each bar for up to 24 bars (2 hours),
and cancelled if a bar closes below the stop or a newer setup replaces it.
At most 2 trades a day, no entries after 15:00, flat by the close. Bearish
setups are the mirror image.

Grid: pivot k (3, 6) × fib (0.62, 0.705, 0.79) × minimum leg (0.25, 0.5 ATR)
× target (swing, ext) = 24 settings.

## 4. Results

**Discovery (Nasdaq 100 + S&P 500 CFDs, 5-minute, 8 years, 24 settings):**

| | |
|---|---|
| Walk-forward Sharpe (unseen years) | −0.39 |
| Naive best / median / all-settings blend | −0.20 / −0.58 / −1.16 |
| Deflated Sharpe | 0.00 |
| PBO | 0.27 |
| Settings profitable after costs | 0 of 24 |
| Settings profitable at mid (before costs) | 0 of 24 (best −0.002R) |

Bigger legs (0.5 ATR) did better than small ones in all 12 pairs. The
small-leg settings traded 120-350 times a year and lost the most. The small
moves are mostly noise.

**Baselines** for the setting walk-forward picked last
(`pivot 3, fib 0.705, leg 0.5 ATR, target swing`, 73 trades a year):

| Version | Avg R at mid | Avg R after costs | Sharpe |
|---|---|---|---|
| OTE pullback (frozen) | −0.002 | −0.031 | −0.20 |
| **Same setups, random depth 30-90% (30 seeds, mean)** | −0.026 | −0.048 | −0.39 |
| Coin-flip direction (30 seeds, mean) | | | −0.28 |
| Every trade reversed | | | −0.48 |
| Long setups only | | −0.098 | −0.35 |

The frozen setting beat 80% of the random-depth versions, but both are about
zero before costs (−0.002R vs −0.026R). The difference is small compared with
the noise, and one setting was picked from 24. The coin-flip and reversed
rows enter with stop orders, and the engine's cautious same-bar rule hurts
those (see section 6), so random depth is the fair comparison.

**Untouched data (never used to pick anything):**

| Data | Frozen setting Sharpe | Avg R at mid | Avg R after costs | Settings positive |
|---|---|---|---|---|
| Dow 30 | −0.25 | −0.024 | −0.052 | 0 of 24 |
| DAX (Frankfurt) | −0.64 | −0.088 | −0.130 | 0 of 24 |

## 5. Reading this honestly

* **Clear result:** buying a 62-79% pullback after a structure break isn't
  better than buying a random-depth pullback of the same move, and neither
  makes money before costs on four indices over 8 years.
* **What this doesn't rule out:** the OTEX version that only takes pullbacks
  into an options wall. Given that the base pattern is flat, the options
  layer would have to carry the whole edge. That's the same situation as the
  HVN test, and not worth paying for the data on a hunch. `otex-gex` is now
  blocked.
* **Limits of the test:** swings are mechanical fractals, while a discretionary
  trader picks "obvious" swings by eye. The two can differ. But any rule that
  can't be written down can't be tested or automated either.

## 6. Pitfalls this test avoids

* **Look-ahead in swings:** a fractal pivot is only used after its `k`
  confirming bars have closed.
* **Fills that can't happen:** if price is already in the zone when the
  swing is confirmed, there's no trade (the limit would fill like a market
  order at a worse price). Limit fills need the ask (for buys) or bid (for
  sells) to actually trade through the entry.
* **Same-bar ambiguity:** on the bar a limit fills, the stop is checked first
  and the target isn't checked at all. That's pessimistic but fair for limits,
  because the stop is further along the same move. It is harsher on the
  reversed baseline's stop-order entries. On a synthetic random walk, the
  reversed version lost about 0.26R a trade at mid while the real one was
  near zero, which is why random depth is the main baseline here.

## 7. Self-check questions

1. Why is a fractal swing high only known `k` bars after it happens, and what
   goes wrong in a backtest that uses it earlier?
2. With fib = 0.79 the reward is about 3.8R. What win rate does that need to
   break even before costs?
3. Why is "random depth of the same move" a better test of the Fibonacci
   zone than "coin-flip direction"?

---

## How to review this PR

This PR is docs and the strategy log only. The code merged in PR #35.

1. **Numbers:** compare section 4 with the console output in the PR
   description.
2. **Strategy log:** `python log_strategy.py list` shows `ote-pullback` as No
   edge and `otex-gex` as Blocked. `python log_strategy.py check` passes.
3. **Scoreboard:** one new row, lesson 6 widened to Fibonacci levels, backlog
   rows 3b and 9 updated.
4. **Optional rerun** (about 20 minutes on 12 cores):
   `python ote_lab.py --idea ote-pullback`.
