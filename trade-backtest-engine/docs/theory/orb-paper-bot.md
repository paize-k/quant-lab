# ORB paper bot: forward-testing the opening range breakout on Nasdaq and S&P

The ORB backtest (PR #28, [strategy-orb.md](strategy-orb.md)) graded **weak**:
it looked good on the Nasdaq 100 and S&P 500 CFDs (walk-forward Sharpe 0.83)
but was flat on the Dow and the DAX, which it never saw, and its deflated
Sharpe was only 0.52. The only honest way to learn more without overfitting
further is to trade **one setting, frozen now**, on prices nobody has seen
yet. This bot does that on your OANDA **practice** account, next to the
other two bots and fully separate from them.

No real money. The live server still needs `--live` *and*
`QL_CONFIRM_LIVE=yes`, unchanged.

---

## 1. Starting it (Windows, from `trade-backtest-engine`)

**One-time setup**

1. In the OANDA hub, add a third **practice** sub-account and copy its ID.
2. Put it in `.env` (see `.env.example`):

   ```
   OANDA_ORB_ACCOUNT_ID=101-004-1234567-003
   ```

   Same API token as the others. A separate account keeps the ORB trades,
   balance and P&L apart from the Donchian and EUR/USD bots, so the forward
   test's numbers are clean. The bot refuses to start against the broker
   without it (or `--account-env OANDA_ACCOUNT_ID` if you really want to share).
3. Check the account can trade index CFDs: in the OANDA web platform, open
   NAS100_USD and SPX500_USD. (US-regulated OANDA accounts have no CFDs; UK
   and EU ones do.)

**Start it**

```powershell
python run_forex_bot.py --strategy orb --broker oanda
```

or in the dashboard: **Control → Forex bot → Strategy `orb` → Mode "OANDA
practice account" → Start**. Everything else defaults: NAS100_USD and
SPX500_USD, 5-minute candles, 5000 warm-up candles, database `forex_orb.db`.
Telegram alerts work as for the other bots (they now say "points" rather
than "pips" for indices and drop the "lots" figure).

**Leave it running all day.** The opening range is 09:30 to 09:45 New York
(14:30 to 14:45 UK time for most of the year, an hour earlier for the few
weeks when the US and UK change clocks on different dates; the bot works in
New York time, so daylight saving is handled for you). A bot that starts at 11:00 still trades that day if the breakout
comes later, but one that's off all morning misses the day. Network drops
and crashes restart by themselves (PR #23).

**Kill switch:** dashboard → Kill switch → "forex ORB (OANDA practice)", or
`python run_forex_bot.py --strategy orb --broker oanda --kill`.

## 2. What it does each day

The frozen setting is `or15 breakout range rr2`:

1. **09:30 to 09:45 New York**: record the high and low of the first three
   5-minute candles. That's the opening range.
2. **09:45 to 12:00**: the first 5-minute candle to **close** above the high
   (buy) or below the low (sell) triggers a market order at the next
   candle's open.
3. **Stop** at the other side of the range (never closer than 2% of the
   daily ATR). **Target** 2R, sent with the order, so OANDA holds both.
4. **16:00**: anything still open is closed. Never held overnight, so no
   financing.
5. At most one trade per index per day, 0.5% of the sub-account's balance
   at risk each, so 1% at most across both.

Days with no close outside the range by 12:00 have no trade.

## 3. Why this setting, and not the best-looking one

In the report, `or5 candle atr rr10` had the highest average R. Picking it
would be picking the best of 24 settings by hindsight, exactly the bias the
deflated Sharpe warned about. `or15 breakout range rr2` is the setting
**walk-forward chose for the last window**, using only data before that
window. It's the rule-based choice, and it's the one the baselines were run
on (it beat all 30 coin-flip versions and "always long").

Its backtest numbers on Nasdaq + S&P are modest: **+0.04R per trade after
costs**, Sharpe 0.59, about +11% a year with a 33% worst drawdown at 0.5%
risk per trade. The setting is written once in `run_forex_bot.py`
(`ORB_FROZEN`) and a test pins it. **Don't change it while the test runs**:
the moment it's re-tuned on the new data, the forward test is no longer out
of sample.

## 4. How long until we know anything?

Each trade's result in R is roughly a draw from a distribution with a
standard deviation of about 1.2R (a 2R target and a 1R stop, plus close-outs
in between). The standard error of the average after $n$ trades is

$$
\text{SE}(\bar R) \approx \frac{\sigma_R}{\sqrt{n}} \approx \frac{1.2}{\sqrt n}
$$

| Paper test | Trades (both indices, roughly 0.8 a day each) | SE of avg R |
|---|---|---|
| 1 month | ~35 | 0.20R |
| 3 months | ~100 | 0.12R |
| 6 months | ~200 | 0.085R |
| 2 years | ~800 | 0.042R |

The backtest edge is +0.04R. To tell that from zero (two standard errors)
you need $n \approx (2 \times 1.2 / 0.04)^2 \approx 3600$ trades, which is
years. **Three months can't prove the edge exists.** What it can do:

* **catch a broken strategy**: if live R after 100 trades is around −0.25R
  or worse, that's two standard errors below the backtest, a strong sign it
  doesn't work live (or costs are far worse than modelled);
* **check the plumbing and consistency**: same days, same direction as the
  backtest (section 5);
* **measure real costs**: spreads at 09:45 New York are the widest of the
  day. The live fills show what the backtest's bid/ask candles missed.

So the plan after 2 to 3 months is: compare, then decide whether it's worth
running for longer (or moving to the futures version, where costs are much
lower), rather than expecting a verdict.

## 5. Comparing live with the backtest

```powershell
python fetch_forex_history.py --pairs NAS100_USD,SPX500_USD --granularity M5 --days 200
python orb_compare.py
```

`orb_compare.py` reruns the frozen setting on the freshly downloaded candles
and lines up both trade lists by New York day (the numbers below are made
up, to show the layout):

```
NAS100_USD  2026-12-07 to 2027-03-05
day         live                         backtest
2026-12-07  BUY    21412.3 +2.00R target BUY    21411.8 +2.00R target
2026-12-08  -                            SELL   21380.1 -1.00R stop     <-- differs
...
same day and direction 52, opposite 0, live only 0, backtest only 3; avg entry slippage +0.40 points
avg R after costs: live +0.021R (52 trades), backtest +0.055R (55 trades)
```

How to read the differences:

* **backtest only**: the bot was off, or an entry was blocked (look for
  `entry_blocked` or `stale_bar` in the dashboard's events for that day).
* **opposite direction or live only**: shouldn't happen. Either OANDA's live
  candles differed from the history download (they sometimes revise a candle
  by a tick), or it's a bug. Read that day's `bar` events.
* **slippage**: live fill minus backtest fill, signed so positive means you
  paid more. A few tenths of a point is normal.

## 6. Logged as "paper testing"

The strategy search log has a new `paper` field, so the dashboard's
**Strategy search** tab shows ORB under **On paper now** with its frozen
setting and start date, while its backtest grade stays *weak*. Recorded
with:

```powershell
python log_strategy.py paper orb-5m --setting "or15 breakout range rr2" --instruments NAS100_USD,SPX500_USD --bot "run_forex_bot.py --strategy orb --broker oanda" --pr 29
python log_strategy.py paper-stop orb-5m --note "3 months: live +0.02R vs backtest +0.05R"   # when it ends
```

## 7. Self-check questions

1. Why does the bot ignore the setting with the best backtest R?
2. After 100 live trades the average is −0.05R. Is the strategy dead?
   *(No: SE ≈ 0.12R, so −0.05R is within one SE of +0.04R.)*
3. Why does a restart at 10:30 not trade a second time on a day it already
   traded? *(The warm-up replays the morning through the strategy, which
   marks the day as traded; see `test_restart_after_the_entry_...`.)*
4. Why does the ORB bot need a 5000-candle warm-up when the Donchian bot
   needs 600? *(The minimum stop uses a 14-session daily ATR built from
   5-minute candles: 14 sessions × ~276 candles a day.)*

---

## How to review this PR

1. **Runner** (`run_forex_bot.py`): find `ORB_FROZEN`, `DEFAULTS["orb"]`
   and `DEFAULT_PAIRS`. Check the guard that refuses non-US indices and
   anything but M5, and `default_db` (`forex_orb.db` on practice).
2. **Strategy**: unchanged from PR #28 (`forex/strategies/orb.py`). This PR
   builds on that branch, so merge PR #28 first.
3. **Tests** (`tests/live/test_orb_live.py`): the key one is
   `test_paper_bot_reproduces_the_backtest`: the live bot, fed the same
   candles through a paper broker, makes exactly the backtest's trades
   (prices, exit reasons, P&L) on 40 days of random index-like data. Then
   the restart test, the runner refusals, and the dashboard defaults.
4. **Dashboard** (`dashboard/processes.py`, `app.py`): strategy `orb` in
   Control fills in the two indices, M5 and `forex_orb.db`; the kill switch
   has an ORB option; pair names like `NAS100_USD` are now accepted. Run
   `python run_dashboard.py` and look at Control and Strategy search.
5. **Search log** (`research/search_log.py`, `log_strategy.py`): the
   optional `paper` field is only written when set, so the other entries in
   `docs/strategy_search.json` didn't change.
6. **Telegram** (`core/live/telegram.py`): "points" and no "lots" for
   index CFDs.
7. **Try it without OANDA**: `python run_forex_bot.py --strategy orb --days
   20` runs a synthetic paper replay (FX-shaped prices, so the numbers look
   odd for an index; it only checks the plumbing).
8. **Then start it for real** (section 1), and run `orb_compare.py` once a
   month.
