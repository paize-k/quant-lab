# Strategy test: first 5-minute candle vs the 12 EMA, with a trailing stop

**Verdict: weak, the same as the fixed-target version.** On 8 years of Nasdaq
and S&P 5-minute candles the numbers look "Promising": walk-forward Sharpe
1.00, deflated Sharpe 0.82, PBO 0.23. But three checks take that away:

1. **Always long does about as well.** Buying every open with the same stop
   and exit made +0.122R a trade after costs. The setting walk-forward picked
   made +0.128R. The EMA's direction call adds about 0.006R a trade.
2. **The trailing stop adds nothing.** A plain 10R target with the same entry
   and stop made +0.180R a trade, more than the picked trailing/EMA exit
   (+0.128R). The trails and fixed 10R all land at Sharpe 0.93 to 1.00.
3. **It doesn't carry over.** On the untouched Dow and DAX the picked setting
   had Sharpe −0.03 and −0.30. Only 5 of 24 and 4 of 24 settings were positive.

Its drawdown was 73% at 0.5% risk per trade per index. What the backtest
mostly measures is the US tech rally of 2019 to 2026, taken long most mornings.

Code: `src/quant_lab/forex/strategies/orb.py` (new `exit` = `fixed`, `trail`,
`ema`; `trail_atr`; `ema_filter`), `orb_lab.py --trail` (the test),
`tests/forex/test_orb.py` (12 tests). Runtime on Praise's PC: about 45
minutes. Output: `reports/orb_ema12_trail.html`.

---

## 1. The idea

The quantlabs "982%" TikTok, transcribed with `watch_video.py`, says the
algorithm watches the first 5-minute candle after the New York open. If it
closes above the 12 EMA it goes long, below it goes short. Then it trails the
stop as momentum develops and stays in the move. The claim was NASDAQ 5m,
2019–2026, 1,448 trades, 57% winners, profit factor 1.29, max drawdown just
under 20%.

The earlier test (PR #34, `strategy-orb-ema.md`) used a fixed 2R or 10R
target. This one tests the exits the video actually describes.

## 2. The rules as equations

At 09:35 New York, the first 5-minute candle has closed at `C`. EMA₁₂ is the
12-period EMA of 5-minute closes. Long side shown; shorts mirror it.

```
side   = +1 if C > EMA₁₂, −1 if C < EMA₁₂          (mode = "ema")
side   = sign(C − open), only if it agrees with EMA₁₂ (mode = "candle")
entry  = next bar's open ≈ C
stop₀  = C − d,  d = range low distance (stop = "range") or 0.1 × daily ATR ("atr")
```

Exits (all still flat by the 16:00 close):

```
fixed2 / fixed10:  target C + 2d or C + 10d
trail k:           best = highest close since entry
                   stop_t = max(stop_{t−1}, best − k × daily ATR),  k ∈ {0.1, 0.25, 0.5}
emaexit:           exit at the next open once a bar closes below EMA₁₂
```

The trail only ever tightens, and it moves on closed bars, so it never peeks.

## 3. Worked example

Nasdaq daily ATR is 300 points. The first candle closes at 20,000, above the
EMA at 19,980, so it's a long. With `stop = atr`, d = 0.1 × 300 = 30, so the
stop is at 19,970.

With `trail 0.25`, the trail distance is 75 points. Price closes at 20,060 by
10:30, so the stop moves to 20,060 − 75 = 19,985. The best close reaches
20,150 at noon, so the stop is at 20,075. A drop then hits it: exit at about
20,075, +75 points = +2.5R. A fixed 10R target would have needed 20,300, so
that trade would have run to the 16:00 close instead.

## 4. Results

| Version (discovery: NAS100 + SPX500, 8y) | Avg R at mid | Avg R after costs | Sharpe |
|---|---|---|---|
| Picked: candle side, ATR stop, EMA exit | +0.179 | +0.128 | 0.96 |
| Same, without the EMA filter | +0.148 | +0.097 | 0.84 |
| Always long, same stop and exit | | +0.122 | 0.68 |
| Random direction (30 seeds) | | | 0.18 mean |
| Every trade reversed | | | −1.51 |
| Candle side, ATR stop, fixed 10R | +0.234 | +0.180 | 0.93 |
| Candle side, ATR stop, trail 0.5 | +0.241 | +0.187 | 0.95 |
| Dow (untouched), picked setting | +0.054 | +0.003 | −0.03 |
| DAX (untouched), picked setting | +0.047 | −0.029 | −0.30 |

* Walk-forward Sharpe 1.00, DSR 0.82, PBO 0.23, blend 0.91, median 0.67.
* 437 trades a year across the two indices, return +60%/yr at 0.5% risk per
  trade each, with a 73% drawdown.
* ATR stops beat range stops in every exit. Fixed 2R was the worst exit
  (Sharpe −0.41 to 0.29): the move needs room.

## 5. Why it's still weak

The setting beats random direction (100% of coin flips) because US indices
went up for most of these 8 years. Any rule that is long more often than
short, with a wide target, wins. Always-long with the same stop and exit
captures almost all of it. The direction signal itself is worth about
0.006R a trade, and 0.03R vs no filter, both well inside the noise.

The trailing stop doesn't help either. A tight trail (0.1 ATR) cuts winners
short. Looser trails converge to the fixed 10R exit, because neither is hit
much before the close. The video's "stay in the move" is really "hold long
until the close on up days".

On the Dow and DAX, where the rally was smaller, the edge disappears. The
video's 20% drawdown doesn't match our 73% at 0.5% risk per trade either. It
would need much smaller risk or a different sizing rule.

## 6. Self-check questions

1. Why does "beats 100% of coin flips" not prove the EMA works here? (Coin
   flips are short half the time in a market that went up; always-long is the
   fair baseline.)
2. Why do a wide trail and a fixed 10R target give the same result? (Neither
   is reached on most days, so both trades exit at the 16:00 close.)
3. If the Dow and DAX had also been positive, what would you still check?
   (Whether always-long matched it there too, and how it did in down years.)

## How to review this PR

1. `src/quant_lab/forex/strategies/orb.py`: `_manage` (trail only tightens,
   uses closed bars; EMA exit on a close across), `_enter` (sets `best` and
   `cur_stop`), the `ema_filter` switch, and `validate_params`.
2. The core engine applies `SignalAction.MODIFY` to the open position's stop
   (`src/quant_lab/core/engine.py`, around line 302).
3. `tests/forex/test_orb.py`: the trail only tightens and sits below price;
   trail and EMA exits bank a morning run that a fixed exit gives back; EMA
   exit without the filter.
4. `orb_lab.py`: `EXITS`, `settings(ema, trail)`, and the no-filter baseline.
5. Run it: `python -m pytest -q tests/forex/test_orb.py`, then
   `python orb_lab.py --trail` (about 45 minutes), and compare with the table.
