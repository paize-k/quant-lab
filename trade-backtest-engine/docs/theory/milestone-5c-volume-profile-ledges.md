# Milestone 5c: volume profile "ledges" on ES and NQ

A TikTok trading model ("wicked's trading model") claims that **low volume
nodes (LVNs, "ledges") on a session volume profile are levels the market
respects**, especially right after the 09:30 New York open, and that a bias
from the 30-minute TPO profile plus overnight single prints tells you which
way to trade them. This chapter explains every idea in that model, shows how
each discretionary step was turned into a rule a computer can test, and
reports what happened on three months of real ES and NQ futures data.

**Short answer:** on this data, LVNs were **not respected more often than
random prices at the same distance**, the full "3-step" setup almost never
lined up (0 trades in 57 sessions with the rules below), the looser version
lost money after costs, and the best of 768 tuned settings did not survive
deflated Sharpe or walk-forward. Three months is short, so this rejects a
big, reliable edge, not every possible small one. Section 9 has the numbers.

---

## 1. What was built

```powershell
cd trade-backtest-engine
python fetch_cme_1m.py        # free ES/NQ/MES/MNQ 1-minute bars (+ an ES 1-second sample) into data/
python ledge_lab.py           # everything below, writes reports/ledge_model.html (about 2-3 minutes)
python ledge_lab.py --quick   # smaller grid, fewer random repeats (10 seconds)
```

| File | Role |
|---|---|
| `src/quant_lab/futures/volume_profile/profile.py` | Session dates (18:00 to 17:00 NY), volume profile from 1-minute bars, POC, value area, LVN finder |
| `src/quant_lab/futures/volume_profile/tpo.py` | 30-minute TPO profile, upper-half acceptance share, single print zones |
| `src/quant_lab/futures/volume_profile/smt.py` | SMT and ISMT divergence between two markets |
| `src/quant_lab/futures/volume_profile/ledge.py` | `prepare_days` (freezes levels/bias at 09:30), `LedgeParams` (every number), `run_ledge` (the trade simulator) |
| `ledge_lab.py` | The four experiments and the HTML report |
| `fetch_cme_1m.py` | Data download, and where to get more |
| `tests/futures/test_volume_profile.py` | 16 tests, including a no-look-ahead test |

### The data

The free source is a public GitHub dataset (`axb0306/cme-futures-ohlc`) of
CME bars pulled from the TopstepX API: **ES, NQ, MES, MNQ 1-minute bars with
real exchange volume, 2026-01-20 to 2026-04-15** (June 2026 contract only),
plus ES 1-second bars for parts of 27 days. After warm-up that is **57
sessions**. No licence is stated, so it is for personal research only and is
not committed to the repo.

Why not forex? Forex is decentralised: OANDA's "volume" is the number of
price changes (tick volume), not contracts traded. A volume profile is about
*where business was done*, so real exchange volume matters. If you want a
longer (proxy) test, `ledge_lab.py --source oanda` runs on OANDA
`SPX500_USD` / `NAS100_USD` M1 candles after
`python fetch_forex_history.py --pairs SPX500_USD,NAS100_USD --granularity M1 --days 730`.
The proper fix is paid data: Databento's CME `ohlcv-1m` for `ES.c.0` and
`NQ.c.0` covers years for a small fee.

One wrinkle: the dataset only has the June contract, which was the *back*
month until the mid-March roll. Back-month volume is thinner, so January to
mid-March profiles are built from less volume than the front month had. The
shape still comes from real trades, and it avoids a roll splice.

---

## 2. The volume profile

### Intuition

A normal chart shows **time** on the x-axis. A volume profile turns the chart
on its side: for every price, how many contracts traded there? Where a lot
traded, buyers and sellers agreed the price was fair (a high volume node,
HVN). Where very little traded, price moved through quickly because one side
was in control (a low volume node, LVN). The model's claim is that when price
comes back to an LVN, it tends to react, because the imbalance that created
it is still there.

### From 1-minute bars to a profile

We only know each minute's open, high, low, close and volume, not where
inside the minute each contract traded. So each bar's volume is spread
**evenly over the price bins between its low and high**. With bin size `b`:

```
first bin  = floor(low  / b)
last bin   = floor(high / b)        (at least the first bin)
n          = last - first + 1
each bin gets volume / n
```

**Worked example** (b = 1 point). Bar A: low 100, high 103, volume 300. Bar
B: low 100.2, high 100.8, volume 50.

| bin (price) | from A | from B | total |
|---|---|---|---|
| 100-101 | 100 | 50 | **150** |
| 101-102 | 100 | 0 | 100 |
| 102-103 | 100 | 0 | 100 |

Total 350, same as the bars. The **POC** (point of control) is the bin with
the most volume: 100-101.

Is the even split good enough? Section 9.1 compares 1-minute profiles with
profiles from 1-second bars over the same minutes: the shapes correlate at
0.99 and 97% of 1-minute LVNs have a 1-second LVN within 2 points. At this
resolution the approximation is fine.

Bin sizes: ES 1.0 point, NQ 3.75 points (about 1.5 basis points of price
each, so both markets have similar numbers of bins per session).

### Session: 18:00 to 18:00 New York

CME index futures trade from 18:00 to 17:00 New York time with a one-hour
halt. The model sets the profile "6PM to 6PM", so one profile is one CME
trading day, named after the day it ends (Sunday 18:00 belongs to Monday).
That is `session_dates()`.

### Value area

The value area is the band around the POC holding 70% of the volume. Start
at the POC and repeatedly add whichever neighbour bin (above or below) has
more volume until 70% is inside. Its top and bottom are VAH and VAL. The lab
does not trade the value area, but the example chart shades it.

---

## 3. LVNs ("ledges") made objective

A trader eyeballs the thin spots. A computer needs a definition. Ours:

1. **Smooth** the profile with a Gaussian kernel, sigma = 1 bin, so one
   noisy bin is not a valley.
2. A bin `i` is a **local minimum** of the smoothed profile `s`.
3. It must be a **deep** valley: with `left` = highest `s` within 20 bins
   below and `right` = highest within 20 bins above,
   `s[i] <= 0.7 x min(left, right)`. The "shelves" on both sides must be at
   least 1/0.7 = 1.43 times as thick as the ledge.
4. Ignore minima in the outer 3 bins (thin tails at the session extremes are
   not ledges) and keep only the deepest of LVNs closer than 3 bins.

**Worked example.** Smoothed volumes around a valley:
`... 100, 100, 60, 20, 55, 80, 80 ...`. The minimum is 20; the shelf to the
left peaks at 100, to the right at 80, so `min = 80` and `20 <= 0.7 x 80 = 56`:
an LVN. If the dip were only to 70, `70 > 56`: not deep enough.

These three numbers (sigma 1, depth 0.7, window 20) were chosen *before*
any backtest so that a typical ES session shows 3 to 4 ledges, which matches
how many lines traders usually draw. They are not tuned.

### The model's filters, and how each became a rule

| Write-up says | Rule in `ledge.py` | Number |
|---|---|---|
| Check other sessions' profiles | Levels come from the last `lookback_sessions` full sessions and today's overnight profile (18:00 to 09:30) | 2 sessions + ON |
| LVNs should align with other LVNs | `align`: keep a level only if an LVN from a *different* profile is within `align_tol_bins` bins | 4 bins (4 ES pts, 15 NQ pts) |
| Avoid LVNs that push directly into a POC | `avoid_poc`: skip a long if any profile's POC is above the level but closer than `poc_room_r` x risk (short: mirror) | 1R |
| Delete LVNs price consolidated through | `consol_bars`: a level is gone once this many 1-minute bars have traded through it since its profile closed (counted live, bar by bar) | 30 bars |
| "Only keep clean, respected levels" | Covered by the three filters above | |

---

## 4. TPO profiles, acceptance and single prints

### TPO

A TPO ("time price opportunity") profile counts **time** instead of volume.
Split the session into 30-minute periods and give each a letter. For every
price bin, write the letter of every period that traded there. A bin with
letters `ABCDE` was visited in five periods; a bin with only `C` was visited
in one.

```
price   letters     count
110     BCD          3
109     BCD          3
108     BC           2
107     B            1   <- single prints: price went through
106     B            1      once, in period B, and never came back
105     AB           2
104     A            1   <- also one letter, but it is the session low
```

### Acceptance bias ("upper half vs lower half")

The write-up: "if price acceptance is stronger in the upper half, bullish
bias". Rule: take the TPO range, split it at its midpoint, and count letters
above vs below.

```
upper_share = TPOs above mid / (TPOs above mid + TPOs below mid)
bias = +1 if upper_share >= 0.5 + 0.05
       -1 if upper_share <= 0.5 - 0.05
        0 otherwise (no trade)
```

In the table above (range 104 to 111, mid 107.5): above = 3+3+2 = 8, below
= 1+2+1 = 4 (the 107 bin's centre sits exactly on the midpoint, so it counts
for neither side), share = 8/12 = 0.67, **bullish**. Which session's TPO? The
write-up does not say, so both are tested: the previous day's 09:30-16:00
session (default) and the overnight session.

### Single prints

A single print zone is **at least 3 consecutive bins with exactly one
letter, inside the profile**. A one-letter run touching the session high or
low is a "tail", not a single print. In the table, 106-107 is a single print
(with a 1-point bin it is only 2 bins, so with our 3-bin minimum it would
not count); 104 is a tail.

The write-up uses single prints two ways:

* **Bias:** a single print that was *respected overnight* (the overnight
  session did not trade through it) adds confidence. Rule: a respected zone
  below the 09:30 price votes bullish, one above votes bearish. With
  `sp_mode="confirm"` the trade is skipped if the vote points against the
  TPO bias.
* **Target:** the nearest respected zone in the trade's direction, if it is
  at least 1R away; otherwise `target_r` x risk.

---

## 5. SMT and ISMT divergence

ES (S&P 500) and NQ (Nasdaq-100) move together most of the time. "SMT" (an
ICT term) is a moment when they **disagree at a swing**: NQ makes a lower low
but ES does not. Traders read that as the sell-off not being confirmed, so a
bounce is more likely (bullish SMT), and the mirror image at highs.

* `ismt` (two-candle SMT): on the latest candle, exactly one market made a
  lower low than its previous candle (bullish), or exactly one made a
  higher high (bearish).
* `smt`: over the last 3 candles, exactly one market broke the low (high)
  of the 15 candles before them.

**Worked example (ISMT).** ES lows: 6800.00 then 6798.50 (lower low). NQ
lows: 24100 then 24104 (higher low). Exactly one market made a lower low:
bullish ISMT. If both had made lower lows, there is no divergence.

How SMT is used in the "3-step model" (single print + SMT + LVN): when price
touches a level in the bias direction, wait up to 5 bars for an SMT in the
same direction and enter **at that bar's close** with a market order. Skip
the trade if the stop is already hit, or if the entry ended up less than
0.5x or more than 2x the planned stop distance from the stop.

---

## 6. The full model as rules

At **09:30 New York** on day D, `prepare_days` freezes everything:
levels (with how many bars already traded through them), POCs, TPO shares,
respected single prints and the 09:30 price. Nothing after 09:30 can leak in;
`test_levels_and_bias_ignore_the_future` changes every bar after 09:31 and
checks none of that moves.

Then, bar by bar from 09:30 to 10:30 (the "aggressive ledge trade" window):

1. No bias, no trade.
2. **Long** (bias +1): the previous close was above a live level and this
   bar's low reaches it. **Short**: the mirror image.
3. Without SMT: a limit order at the level fills only if price trades
   **1 tick through** it (being touched is not enough to be filled; you are
   in a queue). If the bar opened beyond the level, no fill.
4. With SMT: see section 5.
5. Stop: `stop_bps` (6 bps: about 4 ES points or 15 NQ points) beyond the
   level. Target: single print or 2R. Time stop: 90 minutes or 15:55.
6. If stop and target are inside the same 1-minute bar, we assume the
   **stop** came first. A limit fill and stop in the same bar is a loss.
7. At most 2 trades per day; each level is used once.

**Costs:** one MES (ES) or MNQ (NQ) contract per trade, using the lab's
conservative paper profile: $1.90 round turn and 1 tick of slippage on every
market and stop order. Results are in **R** (profit / initial risk, after
costs) and in dollars per micro contract.

### Settings

* **By the book**: every filter on, ISMT entry. Pre-registered.
* **Book without SMT**: same, but a limit order at the level.
* **Loose**: raw LVNs (no alignment, no single-print check), TPO bias only,
  limit at the level. This is the part of the model that trades often
  enough to measure.

Honest disclosure: the first version used a 2-bin alignment tolerance and a
3-bar SMT wait. The by-the-book model took 0 trades, so both were widened
(4 bins, 5 bars) **before looking at any P&L**, to give it a chance to trade.
That gave 1 trade per market; the 0.5x-to-2x risk check in section 5 (added
because a confirmation entry almost at the stop made R meaningless) removed
both, so it ends at 0.

---

## 7. How to test a level honestly

A level that "gets respected" sounds convincing because we remember the
bounces. But **any** price level gets bounces: markets wiggle. So the
question is always: *more often than a random level would?*

### Random-level control

For every day, replace the real levels with the same number of random
levels at **the same distances from the 09:30 price** (drawn from the pool
of real distances, random sign). Everything else stays the same. Run it 200
to 300 times. If the real model sits inside that cloud, the LVNs add nothing.

### Random-direction control

Keep the levels, but flip a coin for the daily bias. If the TPO + single
print bias is worth something, the real bias should beat this.

### Event study (bounce rate)

Before any trading rules: for every first touch of an LVN after 09:30, did
price go 6 bps **away** (bounce) before going 6 bps **through** (break)?
Same for random levels. This needs no stop/target choices and has many more
samples than the trade simulation.

### Then the usual overfitting tools

The grid (768 settings per market) is scored with the **deflated Sharpe
ratio** (chapter 4 and Milestone 5a: compares the best Sharpe with the best
you would expect from 768 strategies with no edge), **PBO** (how often the
in-sample winner is below median out of sample) and an **anchored
walk-forward** (pick the best setting on days 0 to t, trade it on the next
10 days, repeat).

---

## 8. Pitfalls this code avoids (and you should look for)

* **Drawing levels with hindsight.** On a chart you see the whole day, so it
  is easy to mark the LVN price bounced from. Here levels are frozen at 09:30
  from finished sessions and the overnight session only.
* **Deleting levels with hindsight.** "Delete LVNs price consolidated
  through" must only use bars that already happened. `live` in `run_ledge`
  is updated after each bar closes.
* **Optimistic fills.** A touch is not a fill. Limits need a trade-through;
  stops pay slippage; same-bar stop/target is a loss.
* **Survivorship of examples.** TikTok clips show trades that worked. The
  random controls are the antidote.
* **Too few trades.** 0 to 7 trades proves nothing either way. The report
  prints a 95% bootstrap interval for mean R; when it spans zero by a mile,
  read it as "unknown".
* **Subgroup fishing.** The report has 22 setting rows. One of them (NQ,
  loose, 12:00-15:00) looks good, with a confidence interval above zero. With
  22 rows, one or two "significant" results are expected by luck, and this
  one contradicts the model's own claim that the open is the best time. It is
  a hypothesis for fresh data, not a finding.

---

## 9. Results (ES and NQ, 2026-01-23 to 2026-04-15, 57 sessions)

### 9.1 1-minute vs 1-second profiles (ES, 26 days)

Median correlation of the smoothed profiles **0.99**; **97%** of 1-minute
LVNs have a 1-second LVN within 2 points (73 vs 96 LVNs: the finer data finds
a few extra small ones). Building profiles from 1-minute bars is fine.

### 9.2 Are LVNs respected? (bounce before break, 6 bps each way)

| market | window | LVN bounce rate | touches | random levels | p |
|---|---|---|---|---|---|
| ES | 09:30-10:30 | 50% | 122 | 46% | 0.23 |
| ES | 10:30-16:00 | 48% | 71 | 49% | 0.59 |
| NQ | 09:30-10:30 | 42% | 152 | 39% | 0.23 |
| NQ | 10:30-16:00 | 49% | 59 | 46% | 0.32 |

LVNs bounce a few points more often than random levels near the open, but
p = 0.23 means about a quarter of random level sets do at least as well. The
difference is within luck. Note also that a bounce rate near 50% is what a
random walk gives for a symmetric "+X before -X" test: the levels are not
special.

### 9.3 The trading model (MES/MNQ costs)

| market | setting | trades | win | mean R | 95% CI of mean R | total R |
|---|---|---|---|---|---|---|
| ES | by the book (3-step, ISMT) | 0 | | | | 0 |
| ES | book without SMT | 7 | 43% | +0.16 | -0.72 to +1.47 | +1.1 |
| ES | loose | 45 | 27% | -0.34 | -0.68 to +0.07 | -15.2 |
| NQ | by the book (3-step, ISMT) | 0 | | | | 0 |
| NQ | book without SMT | 6 | 17% | -0.58 | -1.08 to +0.43 | -3.5 |
| NQ | loose | 60 | 30% | -0.18 | -0.48 to +0.18 | -10.5 |

Against the controls (p = share of random runs at least as good):

| market | setting | total R | random levels | p | random direction | p |
|---|---|---|---|---|---|---|
| ES | loose | -15.2 | -15.6 | 0.46 | -10.1 | 0.78 |
| NQ | loose | -10.5 | -13.6 | 0.38 | -19.2 | 0.14 |
| ES | book without SMT | +1.1 | -2.9 | 0.19 | -0.4 | 0.37 |

The loose model loses after costs and is indistinguishable from trading
random levels. The TPO bias is not better than a coin on ES; on NQ it beat
86% of coin flips, which is not enough to call it real.

### 9.4 Tuning

| market | best Sharpe | its trades | deflated Sharpe | PBO | settings with total R > 0 | walk-forward total R |
|---|---|---|---|---|---|---|
| ES | 4.71 | 14 | 0.05 | 0.30 | 41% | -1.9 |
| NQ | 2.35 | 47 | 0.01 | 0.70 | 26% | -2.5 |

The best ES setting has a Sharpe of 4.7, which sounds incredible, but it is
14 trades picked from 768 tries: the deflated Sharpe says there is about a 5%
chance it is more than luck. Walk-forward, which never sees the future,
lost on both markets.

### What this means

* The core claim, "ledges get respected", did not show up: LVN touches
  behaved like touches of random prices.
* The full 3-step setup is so rare under any objective definition that the
  trader is almost certainly applying discretion this code cannot copy.
  That is not a criticism of them, but it means the model as written cannot
  be verified, and you cannot automate it as is.
* With 57 sessions, a small real edge (say +0.1R per trade) would be
  invisible. Getting 2+ years of 1-minute ES/NQ (Databento) and rerunning is
  the next step if you want to keep going; the code runs unchanged on it.

---

## 10. How to review this PR

Use the four-pass method from [chapter 0](00-how-to-review-a-pr.md).

**Pass 1, description (5 min).** Claim: "turns the ledge model into
rules, tests it on 3 months of real ES/NQ data, finds no edge". Check the
"not done" list: no live bot, no paid data, by-the-book model untestable.

**Pass 2, run it (10 min).**

```powershell
git fetch origin
git checkout claude/project-thread-0d4fun
cd trade-backtest-engine
pip install -e ".[dev]"
pytest -q                                   # 242 tests should pass
python fetch_cme_1m.py                      # ~20 MB of CSVs
python ledge_lab.py                         # 2-3 minutes
start reports\ledge_model.html
```

Your numbers should match section 9 exactly (everything is seeded).

**Pass 3, read the logic (30 min), in this order:**

1. `profile.py`: `build_profile` (the even split; check the worked example
   in section 2 against `test_profile_spreads_volume_evenly_and_keeps_the_total`)
   and `find_lvns` (the three numbers).
2. `tpo.py`: `single_print_zones` skips tails; `upper_share`.
3. `ledge.py`, `prepare_days`: confirm that every array used for levels and
   bias is sliced to *before* 09:30. Look at `on` (overnight bars) and
   `after` (bars between a past session and today).
4. `ledge.py`, `run_ledge`: the order inside the loop matters. `active` is
   computed from `live` *before* the current bar is added. Find where a
   same-bar stop is treated as a loss.
5. `ledge_lab.py`, `random_levels_fn` and `controls`: is the control fair
   (same count, same distances, same rules)?

**Pass 4, challenge it.** Questions worth asking:

* Would you mark the same LVNs? Open the example chart in the report. If
  your eye disagrees, change `lvn_depth` / `lvn_window` in `prepare_days`,
  rerun, and see whether the conclusion changes. (If it does, that is
  itself a red flag about the model.)
* Is 6 bps the right stop? It is in the grid (4 and 8 bps); check the grid
  did not hide a good region (look at "settings with total R > 0").
* Does any result depend on the back-month volume before the March roll?
  Try dropping sessions before 2026-03-13 in `ledge_lab.py`.

---

## Self-check questions

1. A 1-minute bar has low 6800, high 6802.75, volume 1,200 and the bin size
   is 1 point. How much volume goes into each bin?
2. Why is a run of single TPOs at the session high not a single print?
3. The best grid setting has a Sharpe of 4.7. Why is that not good news?
4. Why does a symmetric "bounce +X before break -X" test give about 50% on
   random levels?
5. ES makes a higher high and NQ makes a higher high on the same candle.
   Is there an ISMT? Which way?
6. Why must a limit order trade *through* a level to count as filled?

<details><summary>Answers</summary>

1. Bins 6800, 6801, 6802 (high 6802.75 floors to 6802): 3 bins, 400 each.
2. It touches the edge of the range, so it is a tail (a fast rejection),
   not a gap inside the profile that price may come back to fill.
3. It is the best of 768 tries with only 14 trades. Picking the maximum
   of many noisy numbers gives a big number even with no edge; deflated
   Sharpe (0.05) and walk-forward (-1.9R) both say luck.
4. Price is close to a random walk over minutes. From any starting point,
   reaching +X before -X is a coin flip if there is no drift.
5. No: both agree. ISMT needs exactly one market to make the new extreme.
6. Other orders were resting at that price before yours. If price only
   touches it, the queue ahead of you may absorb all the volume and you are
   not filled. A trade-through means the whole queue was cleared.
</details>
