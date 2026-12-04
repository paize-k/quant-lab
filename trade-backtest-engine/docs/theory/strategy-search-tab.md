# Strategy search tab: seeing the search as it happens

The standing strategy-search thread tests one idea after another. Until now
the results lived in a markdown table (`docs/strategy-scoreboard.md`), which
is good for reading but hard to draw or count. This change keeps one
**structured log** of the search and adds a **Strategy search** tab to the
bot dashboard that draws it.

![Strategy search tab](img/dashboard/strategy-search-light.png)

---

## 1. What the tab shows

| Part | What it tells you |
|---|---|
| **Credible edges found** (big number) | How many ideas passed the full bar. This is the number the whole search exists to move off zero. |
| **Pipeline** | Queued → Testing → Blocked, then the four verdicts: No edge, Weak, Promising, Credible. |
| **Where each idea landed** | One bar per tested idea: its walk-forward Sharpe after costs, coloured by grade, with dashed lines at 0, 0.3 (promising) and 0.5 (credible). The axis stops at −1.5 so one awful result doesn't squash the rest; the printed number is always the real one. |
| **Up next** | The idea being tested now (pulsing dot), then the queue by rank, blocked ideas last with what they wait on. |
| **Scoreboard** | Every tested idea with WF Sharpe, deflated Sharpe, PBO, trades a week, net return a year, the note and a link to its PR. Hover a column name for its meaning. |
| **Activity** | The last ten changes: queued, started, blocked, result. |

## 2. The three numbers that decide a grade

**Walk-forward Sharpe.** Pick settings on years 1-5, trade them on year 6,
step forward, repeat. Only the out-of-sample years are scored, after spreads,
swaps and fees. Sharpe is mean return over its standard deviation, yearly:

$$ \text{Sharpe} = \frac{\bar r}{\sigma_r}\sqrt{N_{\text{periods per year}}} $$

**Deflated Sharpe (DSR).** If you try 50 settings with no edge, the best one
still looks good by luck. DSR asks: given how many settings were tried (and how
fat-tailed the returns are), what is the probability the Sharpe is real? It
compares the observed Sharpe with the best you'd *expect* from $N$ useless
strategies, roughly $\sigma_{SR}\sqrt{2\ln N}$. We want DSR > 0.9.

**PBO (probability of backtest overfitting).** Split the history into blocks,
pick the best setting on half of them and see where it ranks on the other
half; repeat over many splits. PBO is how often the in-sample winner ends in
the bottom half out of sample. 0.5 is a coin flip; we want < 0.3.

**Worked example.** Donchian on 7 majors: WF Sharpe 0.19 (> 0, so at least
Weak), PBO 0.80 (the winner usually flops out of sample) and DSR 0.03. Not
Promising (needs Sharpe > 0.3 *and* PBO < 0.5), so it stays **Weak**.

| Grade | Rule (same as `strategy_lab.grade`) |
|---|---|
| Credible | WF Sharpe > 0.5 **and** DSR > 0.9 **and** PBO < 0.3 |
| Promising | WF Sharpe > 0.3 **and** PBO < 0.5 |
| Weak | WF Sharpe > 0 |
| No edge | everything else |

A missing DSR or PBO counts as failing that test, so an idea can't look
better just because a number wasn't measured.

## 3. Why a JSON file and a small command, not a database

* **One source of truth, in git.** `docs/strategy_search.json` changes in the
  same PR as the test that produced the result, so every number is reviewed
  next to the code that made it, and `git log` is the search's history.
* **Validated writes.** `python log_strategy.py` refuses unknown statuses,
  unknown metrics, non-numbers, duplicate ids and a verdict without a date,
  then writes the file in a fixed key order so diffs stay small. It also
  writes the file atomically (temp file, then rename), so the dashboard never
  reads half a file.
* **Standard library only.** JSON needs nothing new installed (YAML would need
  PyYAML).
* **"Live" without a server.** The tab re-reads the file on the dashboard's
  auto-refresh timer. When a new research PR is merged and you `git pull`,
  the page updates by itself within a few seconds.

The markdown scoreboard stays for the prose (method, lessons learned); the
JSON file is the source for statuses and numbers.

## 4. Recording a result

```
python log_strategy.py queue orb-5m "5-min opening range breakout" --source "Zarattini & Aziz" --rank 1
python log_strategy.py start orb-5m --note "downloading 5-min candles"
python log_strategy.py result orb-5m --wf-sharpe 0.21 --dsr 0.12 --pbo 0.55 --trades-week 4.5 --net-return 1.8 --pr 27 --report reports/orb.html --note "beats coin flip, not costs"
python log_strategy.py block hvn-absorption --note "needs paid order-book data"
python log_strategy.py list
```

## 5. How to review this PR

1. **Run it.** `git pull` (after merge) or check out the branch, then
   `python run_dashboard.py` and open the **Strategy search** tab. Toggle dark
   mode (top-right menu → Settings) and check both look right.
2. **Check the seed data** in `docs/strategy_search.json` against the
   scoreboard markdown: 11 tested ideas, 8 queued or blocked, ORB marked as
   testing. Numbers I couldn't find in a report are left empty, not guessed.
3. **Read** `src/quant_lab/research/search_log.py`: `grade()` (thresholds),
   `queue()` (sort order) and `record_result()` (how a verdict is set).
4. **Try the command** on a copy:
   `python log_strategy.py --file %TEMP%\s.json ...` after copying the file,
   including a wrong id, to see the error.
5. **Tests:** `python -m pytest tests/dashboard -q`. One test checks the grade
   agrees with `strategy_lab.grade` on the same inputs; another renders the
   whole dashboard headless with the shipped file.

**Self-check.** Why would an idea with WF Sharpe 0.6 and PBO 0.2 still not be
Credible? (Its DSR may be below 0.9: enough settings were tried that 0.6 is
within what luck produces.)
