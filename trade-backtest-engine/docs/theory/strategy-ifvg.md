# Strategy test: inverse fair value gap (IFVG)

**Verdict: no edge after costs.** The pattern carries a sliver of information
(it beats coin-flip direction), but the spread is several times bigger than
that sliver on every timeframe where it trades often.

Code: `src/quant_lab/forex/strategies/ifvg.py` (rules),
`ifvg_lab.py` (the test), `tests/forex/test_ifvg.py`.
Report: `reports/ifvg.html` (run `python ifvg_lab.py`).

---

## 1. The idea in plain words

A **fair value gap** (FVG) is a three-candle pattern where price moved so fast
that candle 1 and candle 3 don't overlap. ICT teaching says the gap is
"inefficient" and price will come back to it.

An **inverse** FVG is what happens when price does come back and *closes
straight through* the gap instead of bouncing. The claim is that the gap now
flips role: old resistance becomes support (or the reverse), so you trade in
the direction of the break.

```
 bearish FVG                      inversion (long)
 c1 ┃                               ┃
    ┃ ← c1 low  ─────────  gap top  ┃█  ← candle closes ABOVE the gap top
      ░░░░ gap ░░░░                 ░█░  go long, stop under the gap bottom,
    ┃ ← c3 high ─────────  gap bot  ┃█  target = 2R or 3R
 c3 ┃
```

## 2. The rules, exactly as coded

For a bar `t` (all on closed bars, nothing from the future):

* Bullish FVG: `low[t] > high[t-2]`, zone `[high[t-2], low[t]]`.
  Bearish FVG: `high[t] < low[t-2]`, zone `[high[t], low[t-2]]`.
* Keep a gap only if its height ≥ `min_gap_atr × ATR(14)` and it is younger
  than `max_age` (30) bars. Each gap is used once.
* **Inversion**: a close above a bearish gap's top → long; a close below a
  bullish gap's bottom → short.
* Entry: `close` = market at the next bar's open; `retest` = a limit order at
  the gap's near edge, re-placed for up to 6 bars.
* Stop: beyond the far edge of the gap (+0.1 ATR), never closer than 0.5 ATR.
* Target: `rr × stop distance`. Time exit after 48 bars.
* Options tested: `killzones` (only signals from candles closing 07-10 or
  12-15 UTC, the London and New York mornings) and `bias_ema=200` (longs only
  above the 200-bar EMA, shorts only below).

48 settings in total: gap size {0.1, 0.3} ATR × R:R {1, 2, 3} × entry
{close, retest} × killzones {off, on} × bias {off, EMA 200}.

## 3. The maths that decides it: costs in R

Every trade risks a fixed amount, "1R" (here 0.5% of the account). The spread
is paid once per round trip, so its cost **in R** is

```
cost_R ≈ spread / stop_distance
```

Worked example, EUR/USD on H1: the median spread in the OANDA candles is
about 1.5 pips and an hourly range is about 13 pips. A stop just beyond the
gap is around 0.7 of that ≈ 9 pips, so

```
cost_R ≈ 1.5 / 9 ≈ 0.17R per trade
```

**Expectancy** (average R per trade) is what's left after that:

```
E[R]_net = E[R]_mid − cost_R
```

The best setting earned **+0.03R per trade at mid price** (before any spread)
on 10 years of the 7 majors. After costs that became **−0.08R**. The
pattern's whole edge pays for about a quarter of the spread.

Lower timeframes make it worse, because ATR shrinks while the spread doesn't:
on EUR/USD M5 the mid-price edge was +0.03R and costs took it to −0.30R.

## 4. Why a coin-flip baseline matters

A backtest can look "less bad" or "good" just because of its stop and target
shape (for example, a 3R target wins less often but earns more when it wins).
To check whether the **direction** of the IFVG signal means anything, the lab
re-runs the chosen setting 30 times with the same entry moments and the same
stop and target distances, but a random direction (`flip=0.5`), and once with
every trade reversed (`flip=1`).

* If IFVG direction were noise, its Sharpe would sit in the middle of the
  coin-flip Sharpes (around the 50th percentile).
* Here it beat **all 30** coin flips (Sharpe −0.95 vs a coin-flip average of
  about −1.5), and reversing every trade was worse (−1.84).

So there *is* a little information in the direction. It is just far too small
to pay the spread. That's an important distinction: "no signal" and "signal
smaller than costs" both lose money, but only the second one could become
tradeable with cheaper execution (for example, futures with tighter spreads,
or higher timeframes where costs are a smaller share of each trade).

## 5. Results

Discovery set (7 majors, H1, 2016-2026, 48 settings):

| | |
|---|---|
| Walk-forward Sharpe (unseen years) | −1.05 |
| Naive best Sharpe (hindsight) | −0.95 |
| Median setting Sharpe | −3.7 |
| Settings profitable at mid / after costs | 15% / 0% |
| Deflated Sharpe | 0.00 |
| PBO | 0.00 (the ranking is stable, but every setting loses) |

The frozen setting walk-forward would trade today
(`min_gap_atr=0.3, rr=3, entry=close, killzones=True, bias_ema=200`) on data
it never saw:

| Data | Trades/yr | Avg R at mid | Avg R after costs | Sharpe |
|---|---|---|---|---|
| Crosses + gold, H1 | 252 | −0.03 | −0.20 | −1.86 |
| 7 majors, H4 | 49 | +0.09 | +0.02 | 0.06 |
| Index CFDs, H4 | 20 | −0.04 | −0.08 | −0.19 |
| EUR/USD, M15 (2 yrs) | 206 | +0.10 | −0.13 | −1.29 |
| EUR/USD, M5 (2 yrs) | 591 | +0.03 | −0.30 | −4.09 |

The only non-negative row is the majors on H4 (+0.02R, Sharpe 0.06), where
stops are wide enough that spreads matter less. That is roughly break-even
and well inside what luck produces with 49 trades a year.

**What helped:** the top five settings all use the killzone filter, and three
of them the trend bias. Entering at the close beat
waiting for a retest. Those are useful hints for other intraday ideas, not a
reason to trade this one.

## 6. Pitfalls this test avoids

* **Look-ahead**: a gap is only recorded once candle 3 has closed, and it
  can't invert on the same bar it forms.
* **Cherry-picked charts**: social media shows the inversions that worked.
  Every inversion in 10 years is counted here.
* **Intrabar order**: when a bar touches both the stop and the target, the
  engine assumes the stop came first (pessimistic). On the bar a retest limit
  fills, only the stop is checked. This slightly penalises `retest` and
  low-R:R settings; it can't turn the result positive.
* **Index financing**: OANDA charges about the interest rate ± 2.5% a year on
  index CFDs. The lab charges the 2.5% markup on both sides for each night
  held.

## 7. Self-check questions

1. A setting earns +0.05R at mid with a 6-pip average stop on a pair with a
   1.5-pip spread. Roughly what does it earn after costs? *(≈ 0.05 − 0.25 = −0.20R)*
2. Why does moving from H1 to M5 usually hurt a pattern with a fixed spread?
3. The strategy beats 100% of coin flips but loses money. What does that tell
   you, and what would you change first?
4. Why is PBO 0.00 here not good news?

---

## How to review this PR

1. **Rules** (`ifvg.py`): check `_new_gap` against the FVG definition above,
   and `_inversions` for the direction of each flip. Confirm the gap is
   stored *after* the inversion check, so a gap can't invert on its own bar.
2. **Tests** (`tests/forex/test_ifvg.py`): the hand-built candles show a
   bearish gap at 1.0960-1.0990 and a close at 1.1005. Work out the stop and
   target yourself and compare with the asserts.
3. **Lab** (`ifvg_lab.py`): `run_one` computes R at mid as
   `(gross_pnl + slippage) / initial_risk`. `slippage` holds the spread paid
   on both sides, so adding it back gives the mid-price result.
4. **Run it**: `python ifvg_lab.py` (about 5 minutes on 4 cores). The numbers
   should match section 5.
5. **Question to ask**: is there a version of the IFVG that people trade
   which these 48 settings don't cover? If so, describe it and it can be added
   as one more setting (and the deflated Sharpe will account for it).
