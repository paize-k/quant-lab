# Rerun: the index strategies on 10 years of ES/NQ futures

**Verdict: nothing changes grade.** Running the five index ideas on 10
years of real CME futures (Dec 2016 to Dec 2026, 1-minute bars with exchange
volume, futures costs) gave the same answers as the 8 years of OANDA CFD
candles. ORB is still the only idea with a stable edge in its own data, and it
still barely transfers to the Dow and DAX.

| Idea | Before (OANDA CFD, 8y) | Now (futures, 10y) | Grade |
|---|---|---|---|
| ORB | WF 0.83, DSR 0.52, PBO 0.45 | WF 0.63, DSR 0.12, PBO 0.35 | Weak (unchanged) |
| ORB + 12 EMA | WF 1.05, but always-long 1.00 | WF 0.89, but always-long 0.79 vs 0.82 | Weak (unchanged) |
| HVN failed break | WF −0.71, 0/24 profitable | WF −0.37, 0/24 profitable | No edge |
| OTE pullback | WF −0.39, 0/24 profitable | WF −0.75, 5/24 barely profitable, holdouts negative | No edge |
| Volume-profile ledges | 57 sessions, no edge | 2,488 sessions, −510R loose, −3R by the book | No edge |

Code: `lse_convert.py` and `ledge_lab.py --source lse` (PR #38). The labs
themselves are unchanged. Reports were written on Praise's PC under
`%TEMP%\ql-lse\` (`orb_lse.html`, `orb_ema_lse.html`, `hvn_lse.html`,
`ote_lse.html`, `ledge_lse.html`).

---

## 1. What changed in the data, and why it matters

* **Real futures prices and volume.** London Strategic Edge continuous
  front-month ES, NQ and YM. Volume is exchange volume, not OANDA's tick
  count, which matters most for the volume-profile ideas (HVN, ledges).
* **Futures costs.** Each bar gets a bid/ask wide enough to charge one tick
  plus $4.50 round-trip commission on a full-size contract: 0.34 points on
  ES, 0.475 on NQ and 1.9 on YM. The CFD spreads were about 0.5, 1.5 and 3. The
  ledge lab keeps its own micro-contract costs (MES/MNQ, $1.90 + 1 tick
  slippage).
* **Length.** 10 years instead of 8 for the M5 labs, and **2,488 sessions
  instead of 57** for the ledge model, which is the biggest change.
* **Holdouts.** The Dow is now YM futures. There's no DAX future in this
  data, so the DAX holdout is still the OANDA CFD.
* **Not back-adjusted.** Each quarterly roll is a price step (19-40 steps
  over 1% in 10 years per market). The labs are intraday and flat by the
  close, so only the day of the roll is affected (its daily range, and the
  previous-day volume profile).

**Why more data helps.** The standard error of a Sharpe ratio estimate is
roughly `1 / √years`. Going from 8 to 10 years shrinks it by about 10%,
which is not much. Going from 57 sessions (0.23 years) to 2,488 (about 10
years) shrinks it by about `√(10 / 0.23) ≈ 6.6×`. That's why the ledge result
is the one that actually changed what we know.

## 2. ORB

Discovery (ES + NQ, 24 settings): WF Sharpe 0.63, DSR 0.12, PBO 0.35,
Promising on the numbers alone.

Walk-forward's last pick was `or15 breakout range rr2`. That's **the same
setting the paper bot has been trading since 4 Dec**. On futures it made
+0.060R a trade at mid and +0.039R after costs (Sharpe 0.58, 502 trades a
year). On CFDs it was +0.06R and +0.04R. The edge per trade is about the
same in both datasets, which is the most reassuring thing in this rerun.

| Baseline (same setting) | Sharpe |
|---|---|
| ORB | 0.58 |
| Always long, same stop and exit | −1.25 |
| Coin-flip direction (30 seeds, mean) | −4.08 |
| Every trade reversed | −6.78 |

**Holdouts:** Dow futures Sharpe 0.15 (+0.018R after costs, 4 of 24
settings positive), DAX CFD −0.10 (13 of 24 positive). That's slightly
better than before (the Dow was flat), but still not a transfer you'd bet on.

**Why still weak:** DSR fell from 0.52 to 0.12. With two more years and
cheaper costs, the best-of-24 setting is less impressive once the number of
tries is charged. The edge is real enough to beat every baseline, but too
small to clear the deflated-Sharpe bar.

## 3. ORB + 12 EMA

WF Sharpe 0.89, DSR 0.58, PBO 0.10. The frozen setting (`or5 candle atr
rr10` with the EMA filter) had Sharpe 0.82 and +0.139R after costs. Without
the filter it was 0.62. **Always long with the same stop and exit had 0.79
and +0.160R after costs.** So on futures, as on CFDs, the filter mostly
adds long bias in a rising market. Holdouts: Dow −0.21 (1 of 16 positive),
DAX −0.03. Drawdown 93%.

## 4. HVN failed break (now with real volume)

WF Sharpe −0.37, DSR 0.00. **0 of 24 settings were profitable after costs**,
and only 2 were above zero at mid (+0.011R and +0.005R). The frozen setting
beat 93% of the random-level runs (+0.011R vs −0.036R at mid), so real
volume moved HVNs a little ahead of random prices. But the whole effect is
smaller than the cost of one trade. Dow and DAX: 0 of 24 positive.

## 5. OTE pullback

WF Sharpe −0.75, DSR 0.01. The naive best setting (`pivot 6, fib 0.62, leg
0.5 ATR`) made +0.032R after costs on only 43 trades a year, against +0.017R
for the same setups at random depths (it beat 70% of them). Holdouts
negative (Dow 1 of 24, DAX 0 of 24). Same verdict: the Fibonacci zone isn't
special.

## 6. Volume-profile ledges (the biggest change in data)

Run with `--quick` (48 settings per market instead of 768, 20 random draws
instead of 300), because the full run died when the PC went to sleep. The
grid results are the same in either mode: nothing survives.

**Do LVNs get respected at all?** A "bounce" is a 6 bp move away from the
level before a 6 bp move through it, within 60 minutes.

| Market, window | LVN bounce rate | Random levels | p |
|---|---|---|---|
| ES 09:30-10:30 | 48% (2,867 touches) | 45% | 0.00 |
| ES all day | 49% | 46% | 0.00 |
| NQ 09:30-10:30 | 40% (3,686 touches) | 37% | 0.00 |
| NQ all day | 41% | 39% | 0.00 |
| ES / NQ 10:30-16:00 | 50% / 43% | 49% / 46% | 0.30 / 1.00 |

This is the **first time a volume level has beaten random levels** in this
project. In the first hour, LVNs bounce about 3 percentage points more often.
With thousands of touches, that's not luck. But it's far too small to trade:

| Model, after MES/MNQ costs | Trades | Mean R | Total R |
|---|---|---|---|
| ES by the book | 31 | +0.20 [−0.30, +0.77] | +6.2 |
| NQ by the book | 33 | −0.28 [−0.74, +0.19] | −9.4 |
| ES loose | 1,036 | −0.23 | −239 |
| NQ loose | 1,541 | −0.18 | −271 |

Tuning: best deflated Sharpe 0.00, walk-forward totals ES −34R and NQ −55R
over about 2,400 days each. The "by the book" model trades about 3 times a
year per market, so even 10 years can't judge it.

**Why a real effect can still lose money.** Compared with random levels, a bounce rate of
48% vs 45% on a symmetric ±6 bp test is worth about `0.03 × 2 × 6 = 0.36` bp
extra a touch before costs. On ES at 5,000 that's 0.18 points, about half of the 0.34 points the
round trip costs. Even a real edge has to be bigger than the costs.

## 7. What this means for the paper bot

The ORB paper bot trades `or15 breakout range rr2` on the NAS100/SPX500
CFDs. The futures rerun picked the same setting with the same edge per
trade, which supports keeping the forward test running as planned. It
doesn't promote ORB. DSR 0.12 is far from 0.9, and the edge is about
0.04R a trade, so 3 months of paper trades can only catch something
broken.

## 8. Self-check questions

1. Why does going from 57 to 2,488 sessions shrink the error bars so much
   more than going from 8 to 10 years?
2. LVNs bounce 3 points more often than random levels in the first hour, with
   p ≈ 0. Why can the strategy built on them still lose 500R?
3. ORB's DSR fell from 0.52 to 0.12 while its frozen setting's edge per trade
   stayed at about +0.04R. What does the deflated Sharpe charge for that the
   per-trade edge doesn't show?

---

## How to review this PR

This PR is docs only (the theory note, the scoreboard and the README index).
The converter and the `--source lse` option merged in PR #38. The strategy
log keeps each idea's original CFD metrics. The grades didn't change, so
`strategy_search.json` isn't touched.

1. Check the numbers in sections 2-6 against the console output in the PR
   description.
2. Optional rerun on the PC: put the six raw LSE files in `data/lse/raw/`,
   run `python lse_convert.py`, then each lab with `--data-dir data/lse`
   (and `ledge_lab.py --source lse --quick`).
