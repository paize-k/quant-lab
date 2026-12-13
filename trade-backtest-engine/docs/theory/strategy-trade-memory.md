# Strategy test: "trade memory" (look up similar past trades before trading)

**Verdict: no edge.** Remembering how similar past trades went did not make
a losing strategy profitable, and it did not reliably improve a slightly
profitable one once the settings were chosen out of sample.

* On gold RSI + rising STD (a strategy with no edge), the memory only cut
  losses, from −0.154R to −0.073R a trade. Walk-forward Sharpe −0.71,
  deflated Sharpe 0.00.
* On the ORB paper-bot setting (S&P + Nasdaq, small edge), the best memory
  setting looked better in hindsight (+0.073R a trade against +0.043R for
  taking every trade). But walk-forward, where each year's setting is picked
  from the years before it, the Sharpe was only 0.10, below the 0.65 from
  simply taking every trade. The winning setting kept changing.
* A first run graded gold "Promising". That result came from a look-ahead bug,
  which is explained in section 4.

Code: `src/quant_lab/research/trade_memory.py` (the memory),
`memory_lab.py` (the test), `tests/core/test_trade_memory.py`. Runtime on
Praise's PC: about 3 minutes. Output: `reports/memory.txt`.

---

## 1. The idea

Jesse Rutkowski's TikTok (Dec 2026) describes an AI trader that, before
buying, pulls up "relevant past trades": each past trade is stored as a
vector (an "embedding") of what the market looked like, and the closest
ones are retrieved to see how they turned out. A vector database is just a
fast way to find nearest neighbours, so the trading rule underneath is:

> Before taking a trade, find the k most similar past trades. If they made
> money on average, take it. Otherwise skip it.

The idea is not a strategy by itself. It is a **filter** on some other
strategy's trades. So it was tested on top of two existing strategies:

| Base strategy | Data | Base result |
|---|---|---|
| ORB 15-min breakout, range stop, 2R (the paper bot's setting) | OANDA NAS100 + SPX500 M5, Dec 2018 - Dec 2026, 4,030 trades | small edge (+0.043R) |
| Gold RSI 70 + rising STD(50), M15 (PR 43) | OANDA XAU_USD M15, Dec 2018 - Dec 2026, 4,178 trades | no edge (−0.154R) |

## 2. The rules as equations

For each trade i, build a feature vector from the last bar **before** entry,
signed by the trade's direction d (+1 long, −1 short) and measured in ATRs:

```
x_i = [ d·(close − close 1 hour ago) / ATR,
        d·(close − close ~6.5 hours ago) / ATR,
        d·(close − SMA20) / ATR,
        d·(position in the 6.5-hour range − 0.5),
        std(returns, 1 hour) / std(returns, 6.5 hours) ]
```

The "+time" variants add sin and cos of the hour of day.

Then:

```
known(i)  = trades j whose exit time is strictly earlier than i's entry
z         = (x − mean) / std, using known(i) only
N_k(i)    = the k trades in known(i) closest to x_i (Euclidean distance on z)
score_i   = mean R of N_k(i)
take i    if score_i > threshold
```

The grid has 12 settings: k ∈ {10, 25, 50}, threshold ∈ {0, 0.1R}, and
features ∈ {market, market + time}. The first 200 trades only fill the memory
and are not scored.

## 3. Worked example

Say k = 3 and a new long ORB trade has x = [+0.8, +1.5, +0.6, +0.3, 1.2]
(price is already up on the hour and on the day, and volatility is rising).
The three closest past trades made +2.0R, −1.0R and −1.0R, so the score is
0.0/3 = 0.0. With threshold 0 the trade is skipped, because "> 0" is required.
If the third neighbour had been a +2.0R winner, the score would be +1.0 and
the trade would be taken.

With k = 3 one lucky neighbour flips the decision, which is why k = 10-50 was
tested. Larger k is steadier but less "specific".

## 4. The bug the random-walk check caught

The first PC run graded gold **Promising** (WF 0.86, DSR 0.74, PBO 0.16), and
all 12 settings had taken trades beating skipped ones by +0.215R. A real edge
on a strategy that loses on every setting was suspicious, so the lab was run on
a **pure random walk**, where nothing can be predicted. It showed the same
pattern. Even "take the trade if the last 10 trades made money" worked, and
that should be impossible on a random walk.

The cause was that bars are close-labelled. A trade stopped out inside its
own entry bar gets `exit == entry`, and the memory used `exit <= entry` to
decide what was "already known". So those trades were in their own memory.
With k = 10, one remembered result of −1R moves the score by 0.1, which is
exactly the threshold. The fix is to remember only trades that closed
**strictly before** entry. There is a regression test for this
(`test_trade_stopped_on_its_entry_bar_does_not_see_itself`).

After the fix the random walk still shows a small gap (+0.055R taken vs
skipped). That is not a leak. On the synthetic data, how a 1-ATR stop
compares with true volatility changes the expected result, and the features
carry a little of that. So **+0.05R is roughly the size of gap you get from
nothing**. Real results need to beat it clearly.

## 5. Results (after the fix)

| | ORB (S&P + Nasdaq) | Gold RSI + STD |
|---|---|---|
| Grid WF Sharpe | 0.10 | −0.71 |
| Deflated Sharpe | 0.94 | 0.00 |
| PBO | 0.42 | 0.49 |
| Grade (lab rule) | Weak | No edge |
| Settings where taken beat skipped | 9 / 12, median +0.024R | 7 / 12, median +0.019R |
| All trades, no memory | +0.043R, Sharpe 0.65 | −0.154R, Sharpe −3.22 |
| Frozen memory setting (k=50, thr 0, +time) | +0.073R, 54% taken, Sharpe 0.87 | −0.073R, 8% taken, Sharpe −0.59 |
| Random skips, same rate | +0.044R (memory beat 93%) | −0.159R (memory beat 97%) |
| Shuffled memory | +0.049R (memory beat 87%) | −0.099R (memory beat 70%) |
| Last k trades only | +0.031R | −0.130R |
| Volatility-only memory | +0.055R | −0.152R |

How to read it:

* **Median gaps of +0.02R are below the +0.05R a random walk gives.** Across
  the grid, memory barely separates winners from losers.
* **The frozen ORB setting looks good, but it is the best of 12 in hindsight.**
  The walk-forward picked a different setting almost every year (k = 25 with
  market features for three windows, then k = 50 with time), and those picks
  earned Sharpe 0.10 out of sample. Taking every ORB trade earned 0.65, so in
  real use the filter would have **hurt**.
* The "+time" settings did best on ORB. With time-of-day features, memory
  mostly learns "breakouts at this time of day did better", which is a plain
  time filter, not pattern memory.
* On gold, memory skips 92% of trades and still loses. A filter cannot turn
  trades with negative expectancy into profit. It can only trade less.

**Grade logged: No edge.** The lab rule gives ORB "Weak" because WF > 0, but
the question was whether memory **adds** to the base strategy, and out of
sample it took away.

## 6. Why this usually fails

* **Too few trades for the number of dimensions.** 4,000 trades in a 5-7
  dimensional space means the "nearest" neighbours are not very near. Most
  of the score is noise, and noise in a mean of k trades of ±1-2R is about
  1.5/√k ≈ 0.2-0.5R, larger than the edges being looked for.
* **Markets change.** The neighbours come from different years. The
  walk-forward picks wandering shows this.
* **Costs are fixed.** Skipping trades doesn't reduce spread per trade.

## 7. Self-check questions

1. Why can't a filter make gold RSI + STD profitable? (Every subset of
   negative-expectancy trades has negative expectancy on average. A filter
   only wins if it knows something.)
2. With k = 10 and trades of −1R or +1.5R, how much does one neighbour move
   the score? (0.1 for a −1R trade and 0.15 for a +1.5R trade, enough to
   cross a 0.1 threshold.)
3. Why is the walk-forward Sharpe lower than the frozen setting's Sharpe?
   (The frozen one was chosen with hindsight from 12. Walk-forward only uses
   past data to choose.)
4. What would you need to believe the ORB improvement is real? (A
   walk-forward Sharpe above "take every trade" and a gap clearly above the
   random-walk +0.05R on data the grid never saw.)

## How to review this PR

1. `src/quant_lab/research/trade_memory.py`. Check `knn_scores`: the
   `searchsorted(..., side="left")` line is what keeps a trade from seeing
   its own or any later result. `_z` uses past trades only.
2. `tests/core/test_trade_memory.py`. There are five tests: neighbours are
   found, open trades are not in memory, shuffled memory breaks the link, the
   last-k filter works, and a trade stopped on its own entry bar doesn't see
   itself.
3. `memory_lab.py`. In `features`, ORB uses the bar **before** the fill bar
   (`searchsorted(..., "left") - 1`) and gold uses the signal bar. `run_base`
   holds the grid and the baselines (random skips, shuffled memory, last k,
   volatility only).
4. Run it: `python -m pytest -q tests/core/test_trade_memory.py`, then
   `python memory_lab.py --orb-dir data/oanda --gold-dir data/oanda --idea
   trade-memory` (about 3 minutes), and compare with the table above.
