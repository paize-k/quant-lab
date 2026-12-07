# Gold paper bot: a gold rule small enough to copy onto a $2,500 prop account

You asked for a gold bot whose trades you can hand-copy onto the three
$2,500 Alpha Direct accounts. This PR adds one, and the backtest behind it.
The result first, so nothing below reads as a sales pitch:

> **No edge.** Walk-forward Sharpe −0.17, deflated Sharpe 0.01, PBO 0.18,
> grade **No edge**. The setting the bot runs breaks even in the backtest
> (−0.002R a trade after costs). It is a paper bot that sends copyable
> alerts. It is not a reason to expect profit.

Report: `reports/gold_session.html` (run `python gold_session_lab.py`).
Rules: `src/quant_lab/forex/strategies/gold_session.py`.

---

## 1. Why the rule had to be intraday

The prop account limits one instrument's open loss to about **$25** (1% of
$2,500). On Alpha's MT5, gold (`XAUUSD`) is normally **100 ounces per lot**,
so the smallest order, **0.01 lot, is 1 ounce**, and it gains or loses
**$1 for every $1 gold moves**.

So the stop has to be close:

$$\text{loss at stop} = \text{stop distance (\$/oz)} \times \text{ounces} \times 1.1 \le \$25
\quad\Rightarrow\quad \text{stop} \le \frac{25}{1 \times 1.1} \approx \$22.70$$

(The 1.1 is the 10% buffer `prop.py` adds for spread and slippage.)

How far does gold move? From the OANDA data, late 2026 (gold around $4,000):

| Time frame | Typical move |
|---|---|
| 1 hour (ATR) | about $14 |
| 4 hours | about $30 |
| 1 day | about $80 |

A daily or 4-hour trend system needs stops of $60 to $150, which even 0.01
lot can't carry. That rules out the Donchian logic the other bots use, and
the "hold gold with volatility sizing" idea from the earlier gold test
(no stops, no discrete trades, holds over weekends). Only an **hourly** stop
fits.

## 2. The rule

All times New York, because Alpha's trading day rolls at 17:00 New York
(MT5 midnight) and so does the strategy's.

1. **Range.** Record the high and low of the Asian session, 19:00 to 03:00.
2. **Entry.** In the London morning (03:00 to 08:00), the first hourly
   candle that **closes** above the range high goes long, below the range
   low goes short. The order is a market order at the next candle's open.
   One trade a day at most.
3. **Trend filter.** A long also needs that close above the 100-hour EMA,
   a short below it.
4. **Stop** 1.5 × ATR(14) of hourly candles from the entry close.
   **Target** 3 × the stop distance (3R).
5. **Exit** anything still open on the candle that closes at **16:00**, an
   hour before the daily close. So it never holds overnight and **never
   over a weekend**.
6. **News.** No entry on a candle that closes at 10:00 or 14:00, because the
   order would go in at the exact minute of US 10:00 releases (ISM, JOLTS,
   consumer confidence) and FOMC decisions. 08:30 releases fall in the
   middle of a candle, 30 minutes before any order could go in. The Telegram
   alert still checks the calendar (PR #40) and warns you about the rest.

Worked example. Asian range $3,990 to $4,010. At 05:00 an hourly candle
closes at $4,014, above $4,010 and above the EMA. ATR is $14, so the
stop is 1.5 × 14 = $21 away at $3,993, and the target is 3 × 21 = $63 away
at $4,077. On the prop account: 0.01 lot loses $21 × 1 × 1.1 = $23.10 with
the buffer. That's under $25, so the alert says **0.01 lot**. If ATR had
been $16, the stop would be $24 and the alert would say **SKIP: stop too
wide**.

## 3. How it was tested (same bar as every other strategy)

* **16 settings**: window (London morning or New York morning) × stop (1 or
  1.5 ATR) × target (1.5R or 3R) × EMA filter (off or 100). Ten years of
  OANDA hourly bid/ask candles, so every fill pays the real spread.
* **Walk-forward**: pick the best setting on the past, trade it on the next
  unseen stretch, repeat. Its Sharpe on the unseen stretches is the honest
  number: **−0.17**.
* **Deflated Sharpe 0.01.** With 16 settings tried, the best one would look
  this good by luck most of the time. (Chapter 4 explains the formula.)
* **PBO 0.18.** Low, which sounds good, but it only says the in-sample
  ranking carried over; when every setting is near zero or negative, a
  stable ranking doesn't make money.
* **Frozen setting** = the one walk-forward picked for the last window,
  exactly as for the ORB bot. Picking any other one because it looks better
  now would be fitting to the past again.

### Baselines

| Version | Avg R after costs | Sharpe |
|---|---|---|
| Frozen setting | −0.002 | −0.06 |
| Always long on the same breakouts | −0.105 | −0.88 |
| Every trade reversed | | −0.97 |
| Coin-flip direction (30 seeds, mean) | | −0.47 |

Gold went from $1,200 to $4,000 in these ten years, so the first thing to
rule out is "it only works because it's long gold". It isn't: always-long
on the same breakouts did worse. The breakout direction does beat 87% of
the coin flips, but "less bad than random" is not an edge.

### Untouched instruments

The same 16 settings on the 7 FX majors (hourly, ATR-scaled, same clock):
**0 of 16 positive**. Nothing here generalises.

### Costs in R

Before costs the frozen setting makes **+0.075R** a trade. The spread and
fills cost **0.077R** a trade, which leaves −0.002R. Why so much? Cost in R
is cost divided by the stop:

$$\text{cost in R} = \frac{\text{spread + slippage (\$/oz)}}{\text{stop (\$/oz)}} \approx \frac{\$0.67 \text{ (+ exit)}}{\$21} \approx 0.03\text{–}0.08R$$

Tight stops make every dollar of spread a bigger share of the risk. The
1-ATR versions pay even more (about 0.1R) and all lost.

## 4. What it means on the prop account

From the report's last section (frozen setting, sized at $17.50 a trade):

* **Last 12 months: 90 signals, only about 20% had a stop under $22.70.**
  Gold has been volatile (hourly ATR $14 to $24 this year), so most alerts
  will say SKIP. Expect roughly **one copyable alert every three weeks**
  until gold calms down. That is the cost of choosing the walk-forward
  setting (you picked this over the tighter 1-ATR stop, which fits more
  often but lost more in the backtest).
* **Trailing drawdown.** The 5% trailing limit is $125, about **7 losing
  trades of $17.50**. With an average of zero and a spread of 1.38R per
  trade (36% winners, most losers are full 1R stops), the account's swing
  after n trades is roughly

  $$\sigma_n \approx 1.38\,R \times \sqrt{n}, \qquad n = 50 \Rightarrow \approx 9.8R \approx \$170$$

  which is more than $125. In the backtest, a fresh account copying every
  trade broke the 5% trailing or 3% daily limit within a year **97% of the
  time** (median 72 days). A break-even strategy can't survive a tight
  trailing limit for long; it needs a positive edge to pull away from it.
  Skipped trades slow this down; they don't change it.
* **Weekend and 2-minute rules**: never an issue. Every trade is closed by
  16:00 New York, and trades last hours (7% hit their stop or target inside
  the first hour; hourly candles can't tell if any was under 2 minutes, but
  that would need a $20 move in under 2 minutes).

## 5. Running it (Windows, from `trade-backtest-engine`)

**One-time setup**

1. In the OANDA hub, add another **practice** sub-account and copy its ID.
2. Put it in `.env`:

   ```
   OANDA_GOLD_ACCOUNT_ID=101-004-1234567-004
   ```

   Its own account, because bots on one shared account used to apply each
   other's fills (PR #37). Its own database too: `forex_gold.db`.
3. In Alpha's MT5, right-click `XAUUSD` > Specification and check the
   contract size. If it isn't 100, set it in `.env`, e.g.
   `PROP_CONTRACT_SIZES=NAS100_USD=1,SPX500_USD=1,XAU_USD=100`.

**Start it**

```powershell
python run_forex_bot.py --strategy gold --broker oanda
```

or from the dashboard's Control tab (Strategy: `gold`). Telegram alerts and
the prop lines work as for the other bots (they come through the same
`Reporter`). Leave it running from Sunday evening; it trades only 03:00 to
08:00 New York and is flat by 16:00. Kill switch: dashboard, "forex gold".

**Fix in this PR for every bot:** `prop.py` used the FX contract size
(100,000) for gold, because only symbols with digits counted as indices.
Every gold alert would have said SKIP. Gold is now 100 oz a lot (silver
5,000), and the alert reminds you to confirm it in MT5.

## 6. How to review this PR

Order: rules, then the test, then the bot wiring.

1. **`forex/strategies/gold_session.py`** (the rule). Check:
   * Times are New York and the day starts at 17:00 (`_m`, `trading_day`).
     A candle is judged by the time *inside* it (`ts − 1 s`) for the range
     and window, and by its *close* time for the news skip and the 16:00
     exit. Why both? Try the 03:00 candle by hand.
   * No look-ahead: the range only uses candles that closed before the entry
     window; the entry uses the closed candle; the fill is the next open
     (the engine does this).
   * `mode="long"` and `flip` only exist for the baselines.
2. **`tests/forex/test_gold_session.py`**: one trade a day, entries only in
   the window, flat by 16:00, never on the 10:00 candle, stop = 1.5 × ATR,
   target = 3 × stop, reversed trades mirror the real ones.
3. **`gold_session_lab.py`**: reuses `ifvg_lab.Universe` and
   `strategy_lab.analyse` (walk-forward, DSR, PBO), so the grade is computed
   the same way as every other test. New part: `prop_fit()`. Check that the
   $ stop is `initial_risk / qty` (dollars per ounce) and the fit test is
   `stop × 1 oz × 1.1 ≤ $25`.
4. **Open the report** and check the numbers in this note match it.
5. **`run_forex_bot.py`**: `GOLD_FROZEN`, the defaults (H1, 500 warm-up
   candles, `OANDA_GOLD_ACCOUNT_ID`), and the refusals (only XAU_USD, only
   H1). **Dashboard** (`processes.py`, `app.py`): the same defaults; a test
   checks they match the script.
6. **`core/live/prop.py`**: `METAL_CONTRACTS`, and
   `tests/live/test_gold_live.py::test_prop_sizing_treats_gold_as_100_ounces_a_lot`
   (a $15 stop gives 0.01 lot; a $26 stop gives SKIP).
7. **`tests/live/test_gold_live.py`**: the live bot replaying candles makes
   exactly the backtest's trades, and a restart after an entry doesn't take
   a second trade that day.
8. Run `python -m pytest -q` (all pass) and, if you like,
   `python run_forex_bot.py --strategy gold --days 20 --no-telegram` for a
   synthetic smoke run.

Questions worth asking yourself: why is PBO low when nothing works? Why do
tighter stops make costs worse in R? Why can a break-even strategy still
blow a trailing limit almost surely?
