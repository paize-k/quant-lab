# Strategy test: intraday index momentum and the overnight gap fade

**Verdict: no edge on OANDA index CFDs, 2018-2026.** This is the first test
from the research shortlist, and both ideas are peer-reviewed.

- **Last-half-hour momentum** (Gao, Han, Li & Zhou 2018): trade the last 30
  minutes in the direction of the morning move. I tested 16 versions.
  - Walk-forward Sharpe −0.66, deflated Sharpe 0.24, PBO 0.60.
  - The paper's own rule (sign of the first 30 minutes, counted from the
    previous close) lost even before costs: −0.32 bps a trade at mid, Sharpe −0.47.
  - The best signal was the half hour just before the last one ("penult").
    It made +0.8 bps at mid but only +0.1 bps after the spread.
  - It beat 90% of random-direction runs, held up on US30 (+0.28 bps net) and
    lost on the DAX (−0.93 bps net).
- **Overnight gap fade** (after Lou, Polk & Skouras 2019): trade against the
  gap from the previous close to the cash open. I tested 12 versions.
  - Walk-forward Sharpe −0.28, deflated Sharpe 0.07, PBO 0.47.
  - The last pick earned +0.2 bps net, less than always long in the same window (+0.4).

Code:
- `src/quant_lab/forex/intraday_mom.py`
- `intraday_lab.py`
- `tests/forex/test_intraday_mom.py` (4 tests)

It ran on Praise's PC in 69 seconds. The output is in `reports/intraday_momentum.txt`.

---

## 1. The idea and the evidence

Gao et al. (2018, *Journal of Financial Economics*) studied the S&P 500 ETF
(SPY) from 1993 to 2013. The return from yesterday's close to 10:00 New
York predicted the return of the last half hour (15:30-16:00). Their
explanation: some traders rebalance late in the day, and informed traders
who arrive late trade in the morning's direction.
- Predictive R² was about 1.6%.
- The effect was stronger on volatile days, high-volume days and around news.

Baltussen, Da, Lammers & Martens (2021, *JFE*) found the same pattern in
more than 60 futures markets. They tied it to option dealers who hedge
gamma.

The overnight / intraday split (Lou, Polk & Skouras 2019, *JFE*; Cliff,
Cooper & Gulen 2008) says that returns earned overnight and returns earned
during the day behave differently. That suggests part of the opening gap
should reverse during the day.

Why it might not work for us:
- The papers measure at mid prices on ETFs and futures.
- A CFD pays the bid/ask on every trade, and 30 minutes only moves about 15 bps.
- Studies after publication report the effect has weakened since about 2013.

## 2. The rules as equations

Bars are close-labelled 5-minute bars. Times are each market's local time:
- US indices: cash session 09:30-16:00 New York.
- DAX: 09:00-17:30 Frankfurt.

```
r_first  = close(open + F) / close(previous cash close) − 1        F = 30 or 60 minutes
r_penult = close(close − 30m) / close(close − 60m) − 1
side     = sign(r_first)                 "first"
         = sign(r_penult)                "penult"
         = sign(r_first) if both agree   "both"
         = sign(r_first + r_penult)      "sum"
filter   = skip the day if |r_first| < 1 × its median over the previous 60 days (optional)
entry    = open of the bar at close − 30m (ask to buy, bid to sell)
exit     = close of the bar ending at the cash close (bid / ask)
bps      = side × (exit − entry) / entry_mid × 10,000
```

Gap fade:

```
gap   = close(bar ending at the cash open) / previous cash close − 1
side  = −sign(gap)
entry = open + 5 or 30 minutes,   hold 30m, 60m or to the close
```

## 3. Worked example

The test file builds this day:
- SPX closed at 100 yesterday.
- At 09:30 it jumps to 101, so r_first = +1% and side = buy.
- From 15:30 it rises 0.1 a bar to 101.6.

With a 0.02 spread:
- Entry is 101.01 (the ask) and exit is 101.59 (the bid).
- Net: (101.59 − 101.01) / 101 × 10,000 = **+5.7 bps**.
- At mid it would be +5.9 bps.

The spread is ~0.2 bps on SPX and ~0.6-0.9 bps on the others. That looks
small, but the edge we are hunting is about 1 bp.

## 4. Results (NAS100 + SPX500 discovery, Dec 2018 - Dec 2026)

| | bps mid | bps net | Sharpe | trades/yr |
|---|---|---|---|---|
| Paper rule: first 30m | −0.32 | −1.03 | −0.47 | 482 |
| Penult (best signal) | +0.80 | +0.10 | +0.04 | 492 |
| Reversed penult | −0.80 | −1.50 | −0.66 | 492 |
| Always long, last 30m | +0.32 | −0.38 | −0.16 | 492 |
| Random direction (30 seeds) | −0.05 | −0.75 | −0.45 | 492 |
| US30 holdout (penult) | +0.88 | +0.28 | +0.14 | 248 |
| DAX holdout (penult) | −0.02 | −0.93 | −0.72 | 252 |

The penult signal by year (bps net summed):
- 2019: −1,048
- 2020: +809
- 2021: +701
- 2022: +1,784
- 2023: −901
- 2024: −581
- 2025: −748

It made money in the high-volatility years 2020-22 and lost every year
since. That fits the papers' finding that the effect is strongest when
volatility is high. It also means there is nothing to trade today.

Gap fade:
- All 12 versions lose at 5-minute entries.
- Entering 30 minutes after the open and holding to the close earns
  +0.2 bps net. That is below always long over the same hours (+0.4).
- US30 made +3.0 bps net, but always long made +2.3 bps on the same days.
  The DAX lost −3.6 bps.

## 5. What this means

The research is real. But the edge in it is about 1 bp at mid on a
liquid index, and a CFD round trip costs 0.5-1 bp. Firms that trade this
pattern use futures at a fraction of a tick and size into the closing
auction.

Our test also gave the paper rule its best chance:
- It ran on the most liquid US indices.
- It measured at real quotes.
- It covered 8 years.

The paper's own signal still lost money. Two more lines of evidence point the same way:
- The best of 16 settings is well inside what chance gives (DSR 0.24).
- The DAX holdout fails.

**Recommendation:** drop both for CFDs. Revisit only if we get index
futures with low fees (e.g. MES/MNQ), where the cost per trade is about a
third as large.

## How to review this PR

1. `src/quant_lab/forex/intraday_mom.py`:
   - `daily_points` picks out the bar closing at, and the bar opening at, each
     local clock time, using each market's own time zone, so daylight saving
     is handled.
   - `momentum` and `gap_fade` turn those into trades at bid/ask.
   - Check that every signal uses only bars that close before the entry bar
     opens.
2. `tests/forex/test_intraday_mom.py` covers four cases:
   - A hand-built day checked to the bp.
   - The penult signal ignoring the last window.
   - A gap fade checked to the bp.
   - A daylight-saving week.
3. `intraday_lab.py` runs the grid, then the walk-forward pick's baselines
   (reversed, always long, random direction) and the US30/DAX holdouts.
   Run `python intraday_lab.py` and compare with the table above.
4. The random-walk check (`--data-dir` pointed at random-walk files) gave
   Weak / No edge, so the lab does not invent edges.
