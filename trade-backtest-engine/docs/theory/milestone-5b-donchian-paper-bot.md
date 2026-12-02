# Milestone 5b: the Donchian paper bot with live macro filters

Milestone 5a found one idea worth a real-time test: **trend following that
doesn't fight the carry**. Donchian on the seven majors with all four macro
filters had the best walk-forward result (Sharpe 0.66), but deflated Sharpe
said that could still be luck. A backtest can't settle that; months of
trading on prices nobody has seen yet can. This milestone runs that strategy
as a **paper bot on the OANDA practice account**, next to the EUR/USD hybrid
bot and fully separate from it.

No real money. The live server still needs `--live` *and*
`QL_CONFIRM_LIVE=yes`, unchanged.

---

## 1. Starting it (Windows, from `trade-backtest-engine`)

**One-time setup**

1. In the OANDA hub, add a second **practice** sub-account (Manage funds or
   Add account). Copy its ID (looks like `101-004-1234567-002`).
2. Add it to `.env` (see `.env.example`):

   ```
   OANDA_DONCHIAN_ACCOUNT_ID=101-004-1234567-002
   ```

   The same API token works for every sub-account. Why a separate account:
   OANDA nets positions per instrument, so two bots trading EUR/USD in one
   account would close each other's trades. The bot refuses to start against
   the broker without this variable (or an explicit `--account-env
   OANDA_ACCOUNT_ID` if you really want to share).
3. Download the macro data once:

   ```powershell
   python fetch_macro_data.py
   ```

   It writes `data/macro/calendar.csv`, `policy_rates_bis.csv`,
   `cot_tff.csv` and `dxy.csv` (about a minute).
4. Schedule the daily refresh (run once, in this folder):

   ```powershell
   schtasks /Create /SC DAILY /ST 07:00 /TN "QuantLab macro refresh" /TR "\"%CD%\refresh_macro.bat\""
   ```

   `refresh_macro.bat` runs `fetch_macro_data.py` and appends to
   `logs\macro_refresh.log`. To run it by hand: `schtasks /Run /TN "QuantLab
   macro refresh"`. (If you use PowerShell rather than cmd, replace `%CD%`
   with the full folder path.)

**Start the bot**

```powershell
python run_forex_bot.py --strategy donchian --pairs EUR_USD,GBP_USD,AUD_USD,USD_JPY,USD_CHF,USD_CAD,EUR_JPY --broker oanda
```

Everything else defaults for this strategy: 4-hour candles, 600 warm-up bars,
all four filters, database `forex_donchian.db`. Leave it running in its own
terminal, alongside the hybrid bot's. Ctrl+C stops it cleanly; it picks up
where it left off on restart.

Variations: `--macro carry` (only the carry filter), `--macro none` (plain
Donchian, a useful comparison to run in a *third* sub-account later),
`--kill` (flatten, cancel, halt every pair).

**Watching it**: `python run_dashboard.py`, pick `forex_donchian.db`. Each
pair is a bot. Every vetoed entry is logged as a `macro_block` event with
the candle time, pair, direction, which filter, and the reason (for example
`short USD_JPY pays 2.88%/yr (USD 3.62%, JPY 0.75%)`); the redesigned
dashboard's **Blocked signals** tab lists them grouped by filter (until that
lands they appear in the events log). Data problems show under **Problems**
as `macro_warning` (logged at warning level).

**What to expect.** About 70 trades a year across all seven pairs in the
backtest, so one or two a week, and weeks with none. Most entry signals will
be blocked (the filters vetoed about 88% of signals in the backtest). Judge
it after months, not days: at one or two trades a week, telling a 0.6
Sharpe strategy from a zero one takes a year or more of results (section 5).

---

## 2. How the filters run live

```
OANDA H4 candle closes
   -> feed hook: LiveMacro.on_bar  (re-read data/macro/*.csv if the refresh replaced them; check staleness)
   -> LiveBot -> MacroFiltered.on_bar
        -> DonchianTrend.on_bar -> ENTER_LONG / ENTER_SHORT / hold / exit
        -> entry? ask each filter about bar.ts (the moment the order would go in)
             vetoed -> log macro_block {pair, side, filter, reason}; hold
             allowed -> the order goes to OANDA exactly as before (stop, sizing, breakers)
```

* **Same code as the backtest.** `MacroFiltered`, the four filters and their
  settings (±60 min news window, never pay carry, 100-day DXY trend, COT
  extremes at 15%) are the ones `macro_lab.py` tested. Only the data source
  differs: files refreshed daily instead of a fixed history.
* **Exits are never filtered.** Stops, the trailing exit channel and the kill
  switch work exactly as without filters.
* **Point in time still applies.** The live data has the same publication
  lags as the backtest (COT usable a week after its date, BIS rates from the
  next month), so live and backtest see the same thing at the same moment.
* **Upcoming events.** ALFRED only knows past releases. For the live
  calendar the refresh also reads FRED's release calendar for this year and
  next, and the Fed's meeting calendar, so the next jobs report, CPI and FOMC
  are already in `calendar.csv`.

### Failing open, and warnings

If a data file is missing, corrupt or stale, that filter has **no opinion**
and the trade goes ahead; a `macro_warning` is logged once a day:

| Warning | Means |
|---|---|
| `macro filter 'cot' is off: ... not found` | run `fetch_macro_data.py` |
| `calendar has no US event in the next 35 days` | the refresh hasn't run for a while |
| `latest usable COT report is from ...` | COT more than two weeks old |
| `dollar index data is more than 4 days old` | DXY refresh failing (check OANDA keys) |
| `interest rates are more than 75 days old` | BIS refresh failing |

Failing open is a choice for a paper bot: it keeps trading and collecting
evidence while you fix the refresh. A real-money bot might prefer failing
**closed** (no data, no new trades). That is a one-line change in `LiveMacro`
and a decision for later.

---

## 3. The daily refresh, step by step

`fetch_macro_data.py` (all public sources, no keys except DXY):

| Output | Source | Notes |
|---|---|---|
| `calendar.csv` | ALFRED (past), FRED release calendar (upcoming), federalreserve.gov (FOMC) | US jobs, CPI, retail sales, GDP 08:30 ET; FOMC 14:00 ET |
| `policy_rates_bis.csv` | BIS statistics API | month-end policy rates, same format as the committed file |
| `cot_tff.csv` | CFTC public reporting API | leveraged funds in 6 currency futures |
| `dxy.csv` | OANDA daily candles | rebuilt DXY, needs your `.env` keys |

The bot checks file modification times every 10 minutes and rebuilds the
filters when one changed, so it never needs a restart.

---

## 4. Why the 55-bar, 3-ATR, 4-hour setting

The bot can't run "all eight settings", so it uses the one walk-forward
picked for the most recent folds in `macro_lab.py` (both with all four
filters and with carry only): 55-bar breakout on 4-hour candles, 3 ATR
initial stop, 10-bar exit channel, 100-bar trend EMA. Picking the latest
walk-forward choice is the same rule the walk-forward test itself followed,
so the live run continues the out-of-sample experiment rather than starting a
new, hindsight-chosen one.

---

## 5. How long until we know anything?

The standard error of an annualised Sharpe ratio measured over $T$ years is
roughly

$$
\text{SE}(\widehat{SR}) \approx \sqrt{\frac{1 + SR^2/2}{T}}
$$

For a true Sharpe of 0.6: after 1 year, SE ≈ 1.09, so a 95% interval of about
0.6 ± 2.1, which includes everything from disaster to brilliance. After 4
years, SE ≈ 0.54; still includes zero. **A paper run can't prove the edge
quickly.** What it *can* check quickly:

* the plumbing: filters block what they should, with sensible reasons;
* **live vs backtest consistency**: run the same weeks through `macro_lab.py`
  later and check the bot took the same trades (differences mean a bug or a
  data difference);
* **costs**: real spreads and financing on the practice account vs the
  backtest's assumptions (carry especially, since that's where the edge
  seemed to come from).

---

## 6. Self-check questions

1. Why does the bot need its own OANDA sub-account?
2. The COT file failed to download for three days. What does the bot do,
   and where do you see it?
3. A signal is blocked by the carry filter on Monday. On Tuesday the breakout
   is still in place. Will the bot enter on Tuesday?
4. Why ask the filters about `bar.ts` and not about the time the candle
   opened?
5. After six months the bot shows Sharpe 1.2. What can you conclude?

(Answers: 1. OANDA nets positions per instrument, so two bots on EUR/USD in
one account would cancel each other. 2. Fails open for COT only, logs a
`macro_warning` once a day, visible in the dashboard's Problems table. 3. Only
if Donchian signals again: it signals on the breakout bar, and the carry
filter would still block unless rates changed, so usually no. 4. `bar.ts` is
the candle's close, which is when the order is actually sent; asking about
the open would use a moment that's already 4 hours old. 5. Very little: with
an SE of about 1.5 over half a year, that is well within luck. Check
consistency with the backtest instead.)

---

## 7. How to review this PR

1. `src/quant_lab/forex/macro/live.py`: reload-on-change, fail-open, warnings
   once a day. Is failing open what you want for paper?
2. `run_forex_bot.py`: `DEFAULTS` and `BOT_PARAMS` for donchian, the
   account-ID check before any OANDA call, and the wrapping in
   `MacroFiltered` with the `on_block` logger. Check the hybrid bot's
   behaviour is unchanged (no `--macro` means no filters, same defaults).
3. `filters.py`: each filter's `explain()` returns the reason shown in the
   dashboard; `MacroFiltered` only calls it when a logger is attached, so
   backtests stay fast.
4. `fetch_macro_data.py` + `refresh_macro.bat`: run it once by hand and open
   the four CSVs. Check the next US jobs report and FOMC date in
   `calendar.csv`.
5. Dashboard (the blocked-signals view comes with the dashboard redesign): start the bot on paper first
   (`--broker paper --data oanda`, orders simulated on live prices, database
   `forex_donchian_paper.db`) and look at the blocked entries before using the
   practice account.
6. Tests: `python -m pytest tests/forex/test_macro_live.py -q` (9 tests,
   including a full paper run where every entry is blacked out).
