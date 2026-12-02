# Milestone 4b: a dashboard for the live bots

Until now the bots were driven from a terminal: type a command, watch JSON
scroll past, open `forex_state.db` in a SQLite viewer to see what happened.
This milestone adds a local web page that does the same jobs with buttons
and charts. It changes **nothing** about how a bot trades: same scripts, same
database, same safety rules. This note explains how it is built, the ideas it
leans on (processes, signals, concurrent readers of a database, how
Streamlit runs a page), and the small amount of maths on the P&L panel.

---

## 1. What was built

```powershell
cd trade-backtest-engine
pip install -e ".[dashboard]"     # first time only: installs Streamlit
python run_dashboard.py           # opens http://localhost:8501
```

| Tab | What it shows / does |
|---|---|
| **Monitor** | One card per bot (state, last activity, net P&L, trades, breaker lock). For the selected bot: today's P&L, win rate, profit factor, loss streak, bars seen; open positions and working orders; equity curve with drawdown; recent bars with buy/sell markers; every order sent; rejections, blocks and warnings; closed trades; the full event log. Refreshes itself every 5 to 60 s. |
| **Control** | Start a forex or futures bot from dropdowns (it shows the exact command it will run), see the bots started from here, read each one's log, **Stop** (like Ctrl+C), and the **kill switch** (`--kill`: flatten, cancel, halt; you type KILL to confirm). |
| **Reports** | The HTML backtest reports in `reports/` (from `backtest_report.py`), shown inline, with a download button. |

Files (paths relative to `trade-backtest-engine/`):

| File | Role |
|---|---|
| `run_dashboard.py` | Starts Streamlit on 127.0.0.1 (this computer only). |
| `src/quant_lab/dashboard/data.py` | Read-only queries of a state database, plus the P&L maths. |
| `src/quant_lab/dashboard/processes.py` | Builds bot commands from fixed choices; starts, tracks and stops bot processes. |
| `src/quant_lab/dashboard/launch.py` | 30-line wrapper so a bot can be stopped like Ctrl+C on Windows. |
| `src/quant_lab/dashboard/app.py` | The page itself. |
| `tests/dashboard/test_dashboard.py` | 18 tests, including a real start/stop of a child process. |

---

## 2. The shape of it: three separate programs

```
 ┌──────────── your browser ────────────┐
 │  http://localhost:8501                │
 └──────────────▲───────────────────────┘
                │ websocket
 ┌──────────────┴───────────────┐     start / Ctrl+Break       ┌───────────────────────┐
 │ dashboard (Streamlit, python) │ ───────────────────────────▶ │ bot process           │
 │  reads, never writes          │                              │ run_forex_bot.py ...  │
 └──────────────┬───────────────┘                              │ writes state + events │
                │ read-only SQL                                 └──────────┬────────────┘
                ▼                                                          ▼
          forex_state.db  ◀────────────────── WAL mode ─────────────────────┘
```

The dashboard and each bot are **separate operating-system processes**. They
share no memory; they communicate only through the database (bot writes,
dashboard reads) and through signals (dashboard asks the bot to stop).

Why not run the bot *inside* the dashboard, as a thread? Because then a
dashboard bug, a browser refresh, or closing the page could take the bot
down mid-trade. With separate processes:

* closing the dashboard does not stop a bot (reopen it and it finds the bot again);
* a crash in one cannot corrupt the other's memory;
* a bot started from the dashboard is *exactly* the command you would type in
  a terminal, so everything you learned in Milestone 4 still holds.

This is the same idea as the broker holding your stop order "server side":
put each responsibility where a failure elsewhere cannot reach it.

---

## 3. Reading a database while someone else writes to it

SQLite normally lets only one connection change the file at a time, and a
writer briefly blocks readers. The bot's `StateStore` turns on
**WAL (write-ahead log) mode**: new writes are appended to a side file
`forex_state.db-wal`, and readers keep reading the last committed snapshot.
So readers never block the writer and the writer never blocks readers.

The dashboard opens the file with a URI like
`file:///C:/.../forex_state.db?mode=ro`. `mode=ro` means *read-only*: even a
bug in the dashboard cannot `UPDATE` or `DELETE` a bot's state (a test tries
and checks it fails). Each query opens a fresh connection and closes it, so
every refresh sees the newest committed rows and never holds a long lock.

**Consistency.** Each SQL statement sees one snapshot, so a single table is
always self-consistent. Two separate queries (say, trades then positions)
could straddle one bot write; the next refresh fixes it. For a monitor that
is fine; for anything that *acts* on the numbers it would not be, which is
one more reason the dashboard never decides anything on the bot's behalf.

---

## 4. Stopping a process politely: signals

Pressing Ctrl+C in a terminal does not kill the program outright. The
operating system delivers an *interrupt signal*; Python turns it into a
`KeyboardInterrupt` exception, and the bot (from PR #9) catches it, writes
`stopped` to the database and disconnects from the broker. Open positions
keep their stop orders, which live at the broker.

The dashboard needs to press "Ctrl+C" on a program in another window:

* **macOS/Linux**: the bot is started in its own *session/process group*
  (`start_new_session=True`), and the dashboard sends `SIGINT` to that group.
  `SIGINT` *is* Ctrl+C.
* **Windows**: one program cannot send Ctrl+C to another. It *can* send
  **Ctrl+Break** to a *process group*, so the bot is started with
  `CREATE_NEW_PROCESS_GROUP` and receives `CTRL_BREAK_EVENT`. Python reports
  that as `SIGBREAK`, which by default just ends the program. `launch.py`
  installs one line, `signal.signal(SIGBREAK, default_int_handler)`, which
  makes Ctrl+Break raise the same `KeyboardInterrupt` as Ctrl+C. Then it runs
  the bot script unchanged with `runpy`.

If the bot has not exited 20 s later (for example it is stuck in a network
call), the dashboard terminates it. That is the same as closing the terminal
window: no clean `stopped` state, but positions are still protected at the
broker, and the next start logs `crash_recovery` and reconciles. Milestone 4
built crash safety precisely so this is safe.

**Finding bots again.** Started bots are recorded in `dashboard_runs.json`
(process id, command, log file). On reopening, the dashboard asks the OS
"is process 1234 still alive?" (`OpenProcess`/`GetExitCodeProcess` on
Windows, `kill(pid, 0)` elsewhere). Logs go to `logs/`. Both are git-ignored.

---

## 5. How Streamlit runs a page

Streamlit is unusual: **the whole script re-runs from top to bottom every
time you click anything.** A widget like `st.selectbox(...)` returns its
current value on each run. That makes pages short to write (no callbacks),
but it means:

* **Anything that must survive reruns is cached.** `BotManager` is created
  once with `@st.cache_resource`; otherwise every click would forget the
  child processes it owns.
* **Live refresh uses fragments.** `@st.fragment(run_every=10)` re-runs only
  the monitor function every 10 s, not the whole page, so the forms on the
  Control tab do not flicker or lose what you typed.
* **No hidden state.** Every number on the page is recomputed from the
  database on every refresh, so it can never drift from what the bot wrote.

---

## 6. The numbers on the Monitor tab

All P&L is the bot's own `net_pnl` per closed trade (after fees, in the
account currency) from the `trades` table. Let a bot have closed trades with
net P&L $p_1, \dots, p_n$.

**Net P&L** $= \sum_i p_i$. **Today's P&L** sums only trades closed since the
bot's current trading day began (New York day for forex, Chicago day for
futures, the same clock the daily-loss breaker uses).

**Win rate** $= \#\{p_i > 0\} / n$.

**Profit factor** $\displaystyle PF = \frac{\sum_{p_i>0} p_i}{\sum_{p_i<0} |p_i|}$.
Above 1 the strategy made money; 1.3+ over many trades is decent.

**Expectancy** $= \frac1n \sum p_i$, the average money per trade.

**Equity curve** $E_k = \sum_{i\le k} p_i$, plotted at each trade's close time.
**Drawdown** $DD_k = E_k - \max(0, \max_{j\le k} E_j)$: how far below the best
point so far you are (0 at a new high, negative otherwise).

*Worked example* (the test fixture): trades $+30, -10, +25$.

| k | $p_k$ | $E_k$ | running peak | $DD_k$ |
|---|---|---|---|---|
| 1 | +30 | 30 | 30 | 0 |
| 2 | −10 | 20 | 30 | −10 |
| 3 | +25 | 45 | 45 | 0 |

Win rate $2/3 = 67\%$; $PF = 55/10 = 5.5$; expectancy $45/3 = 15$.

**Caveats.** This is *realised* P&L: an open trade only counts once it
closes. With three trades these ratios mean almost nothing; chapter 4
explains why you need dozens of trades (and ideally the Monte Carlo in
`backtest_report.py`) before reading anything into a win rate.

**Bars and signals** come from the per-bar `bar` events that live runs write
(added in PR #9: close, signal, bot state, regime, whether entries were
blocked). Replays on synthetic data do not write them, so that panel is
empty for them. Markers show bars where the strategy asked for something
other than `hold`; a marker with no order next to it usually has an
`entry_blocked` or `entry_rejected` row in **Problems** explaining why.

---

## 7. Safety rules, and where they are enforced

| Rule | Where |
|---|---|
| The dashboard never writes a bot's database. | `data.connect_ro` (`mode=ro`); test `test_dashboard_cannot_write` |
| It never reads `.env`. Bots load their own credentials, as from a terminal. | the bot scripts' `load_env()` |
| Commands are built from fixed choices; pairs must match `ABC_XYZ`; the database must be a plain `*.db` name. No free text reaches the command line. | `processes.forex_command`, `futures_command`; tests `test_forex_command_rejects_bad_pairs`, `test_command_rejects_bad_choices_and_db_paths` |
| The real-money server (`--live`) cannot be started from the page. | no option exists; `test_forex_command` asserts `--live` is absent |
| Two copies of the same instrument cannot run into the same database. | `BotManager.start`; test `test_start_stop_cleanly_and_log` |
| A bot that looks active but was not started here (a terminal, or a crash) needs a tick box before a second copy starts. | `app.start_ui` |
| The kill switch needs you to type KILL. | `app.py`, kill switch expander |
| The page listens on 127.0.0.1 only, so other devices on your Wi-Fi cannot open it. | `run_dashboard.py` |

---

## 8. Known limitations

* **Windows: don't close the terminal window that runs the dashboard if bots
  should keep going.** Bots started from the dashboard share that console;
  closing the window ends them abruptly (Ctrl+C in it is fine: that only
  stops the dashboard). Positions stay protected by their broker stops either
  way. Minimising the window is fine.
* **Unrealised P&L** for an open position is not shown yet (only entry, stop,
  targets and size). The OANDA account's live P&L would need the dashboard to
  call OANDA, which it deliberately does not do.
* **Bars and signals need PR #9** (per-bar logs). Before it merges, a Stop is
  still safe but the bot will not write `stopped`, so its next start logs
  `crash_recovery` first.
* Bots started from a terminal show up in **Monitor** but can only be stopped
  from that terminal.

---

## 9. How to review this PR

1. **Run it** (10 minutes):
   ```powershell
   git fetch origin
   git checkout claude/project-thread-g02s0p
   cd trade-backtest-engine
   pip install -e ".[dev,dashboard]"
   pytest -q tests/dashboard        # 18 passed
   python run_dashboard.py
   ```
   On **Control**, start a *paper, synthetic data* forex bot. Watch its log,
   then switch to **Monitor** and pick `forex_state.db`: cards, equity curve,
   orders and problems should fill in. Start a *paper, live OANDA prices*
   bot, wait one bar, then press **Stop** and check the log ends with
   `stopped_from_dashboard`.
2. **Read in this order**:
   `processes.py` (command building first, then `start`/`stop`), `launch.py`,
   `data.py` (`connect_ro`, then `summary` and `equity_curve` against the
   table in section 6), and `app.py` last; it is mostly layout.
3. **Tests**: `test_start_stop_cleanly_and_log` is the important one: it
   starts a real child process, stops it, and checks the stop went through
   the Ctrl+C path rather than a hard kill.
4. **Questions to ask**: what happens if you press Stop while the bot is
   waiting on OANDA? (Up to 20 s for a clean stop, then terminate; positions
   keep their broker stops.) What if you start a bot from the page that is
   already running in a terminal? (The warning and tick box in section 7.)
   Could anything on this page place an order directly? (Only by starting a
   bot or the kill switch, both of which run the existing scripts.)

### Self-check

1. Why does `launch.py` exist only because of Windows?
2. The dashboard shows `in_position` for a bot that is not running. What two
   situations could cause that, and what does the bot do when you next start it?
3. Recompute profit factor and the deepest drawdown for trades
   $+40, -20, -30, +15$.
   (Answer: $PF = 55/50 = 1.1$; equity $40, 20, -10, 5$; deepest drawdown $-50$.)

---

## 10. Update: keeping paper results out of broker results

**What went wrong.** Every bot wrote to `forex_state.db` whatever it was
trading against. A synthetic replay started by mistake therefore added 12
made-up trades to the EUR_USD numbers that the OANDA practice bot also
reports. It also overwrote that bot's *state* (trading day, start-of-day
equity, loss streak). The breakers reset that state at the next real bar, but
it should never have been shared.

**Fix 1: one file per mode** (prevention). When `--db` isn't given:

| Mode | State file | Tag on orders and trades |
|---|---|---|
| `--broker oanda` (practice) | `forex_state.db` | `oanda-practice` |
| `--broker oanda --live` | `forex_live.db` | `oanda-live` |
| paper on live OANDA prices | `forex_paper.db` | `paper-oanda-prices` |
| paper on synthetic data | `forex_synthetic.db` | `paper-synthetic` |
| futures `--broker ib` / `rithmic` | `futures_state.db` | `ib-paper` / `rithmic-paper` |
| futures paper | `futures_paper.db` | `paper-synthetic` / `paper-csv` |

The dashboard picks the matching file for you. Each run also writes a
`run_config` event recording its broker, data source and strategy.

**Fix 2: a `source` tag on every row** (labelling). `brackets` and `trades`
gained a `source` column. Older files are upgraded in place the first time a
bot opens them; their existing rows stay untagged.

**Classifying untagged rows from evidence.** For rows written before the tag
existed, `data.classify` reasons like this:

1. A fill with a broker transaction id means a real broker. OANDA and IB
   always send one; the paper broker never does.
2. Fills with no transaction id mean paper.
3. With no fills, look at the order id, which contains the bar's timestamp
   (`EUR_USD-20260213T100000-9`). If that bar is more than a day older than
   the moment the order was written, it must be a replay: a live bot only
   ever trades the bar that just closed.
4. Anything else is `unknown`.

Unknown rows are **shown** with broker results and **never deleted**. When
in doubt, the safe mistakes are "show too much" and "delete too little".

**The Results to show switch** in the sidebar (broker by default, paper, or
everything) filters cards, P&L, positions, orders, trades, problems and the
event log.

**Clean-up.** When a bot has finished paper orders, Monitor offers
*Clear old paper and synthetic results*. You type CLEAR, and then it:

1. copies the whole database to `<name>.<time>.bak` with SQLite's backup API,
   which gives a consistent copy even while a bot is writing. To undo, rename
   the copy back;
2. deletes those orders and their fills, trades and events in **one
   transaction**, so either everything is deleted or nothing is;
3. never touches broker rows, unknown rows, open orders, or the bot's own
   state.

That transaction is the only thing in the dashboard that writes to a
database. Tests: `test_classify_tagged_and_untagged_rows`,
`test_views_keep_paper_out_of_broker_results` and
`test_clear_paper_results_backs_up_and_never_touches_broker_rows`.

---

## 11. Update: the visual redesign, and why it looks the way it does

| Before | After |
|---|---|
| ![before](img/dashboard/before-monitor-light.png) | ![after](img/dashboard/after-monitor-light.png) |

Dark mode: ![after, dark](img/dashboard/after-monitor-dark.png)

The first version used Streamlit's defaults. Those are fine for a prototype,
but on a trading screen they fight the content. These are the principles
behind the redesign, based on Tabler's admin design system (blue accent,
grey page, white cards, soft badges, Inter):

1. **Colour carries meaning, so it is spent carefully.** Streamlit's default
   accent was red, which on a P&L screen reads as "loss" on every button. Now
   blue is used only for interaction (tabs, buttons, selection). **Green and
   red are reserved for money going up or down**, and amber means "look at
   this" (locked entries, blocked signals, a bot that may be running
   elsewhere).
2. **One focal point.** The first thing you see is *Net P&L, all bots*, the
   largest number on the page. Each bot card then repeats the same four
   numbers at a smaller size, so you can compare bots side by side.
3. **Labels small, values large.** Labels are small uppercase grey "eyebrows",
   and values are larger with tabular figures, so digits line up and the
   numbers stand out.
4. **Soft status badges** (tinted background, darker text of the same hue)
   replace the emoji dots. A page full of statuses stays calm, and the
   badges keep their contrast in dark mode.
5. **Charts without chart-junk.** There are no axis lines or ticks, and the
   gridlines are faint. The equity line is green or red depending on whether
   you're up overall, with a dashed zero line and a separate drawdown strip
   underneath. Signal markers are shapes (▲ long, ▼ short, ■ exit), so they
   read without colour too.
6. **Less scrolling.** The seven tables (positions, blocked signals, orders,
   trades, problems, bars, events) are now tabs inside one card, each with
   its count in the tab name.

Code: `src/quant_lab/dashboard/theme.py` (palette, badges, KPI tiles, chart
styling) and `.streamlit/config.toml` (widget colours and fonts for light
and dark).

### Blocked signals (ready for the macro-filter bot)

The **Blocked signals** tab lists every time a strategy wanted to trade and
something said no, grouped by reason, with the most recent ones alongside.

![blocked](img/dashboard/after-blocked-light.png)

It reads any event whose kind contains `block`. The reason is taken from the
event's `reason` field (or `filter`), and the text before the first `:` is
used as the group. So a filter bot that logs

```python
bot.report("entry_blocked", reason="macro: rate differential against trade",
           signal="enter_long", tag=sig.tag)
```

will appear here with no dashboard changes. For a learning bot this is often
the most useful tab: a filter that blocks the trades which would have lost is
helping, and one that blocks the winners is not.
