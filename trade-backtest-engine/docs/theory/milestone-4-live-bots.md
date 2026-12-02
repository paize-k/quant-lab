# Milestone 4: live bots, and the theory behind running a strategy for real

A backtest answers "what would have happened?". A live bot has to survive
what *does* happen: orders that fill late or not at all, a laptop that
sleeps, a Wi-Fi drop mid-trade, a data feed that silently freezes. This
milestone builds the machinery for that, paper first, with the same
strategy objects the backtester runs.

Contents

1. What was built
2. Backtest-to-live parity: the most important test
3. Server-side brackets, OCA and scale-out legs
4. The state machine
5. Persistence and crash safety
6. Circuit breakers, with the maths
7. Currency exposure across FX pairs
8. Brokers: paper, OANDA, IB Gateway, Rithmic
9. Running the bots
10. Known limitations
11. How to review this PR

---

## 1. What was built

```
core/live/              generic, used by both engines
  types.py              BracketRequest, Leg, Fill, BrokerPosition, AccountSnapshot
  broker.py             BrokerAdapter: the only interface the bot talks to
  paper.py              PaperBroker: a simulated broker *server*
  store.py              SQLite: kv, brackets, fills, trades, events
  state_machine.py      BotState + allowed transitions
  breakers.py           daily loss, loss streak, stale feed
  alerts.py             JSON log lines, webhook alerts
  feed.py               DataFeed, ReplayFeed, HookedFeed
  bot.py                LiveBot (one instrument), run_together (many)
futures/execution/      build_futures_bot, IBGatewayAdapter + IBBarFeed, RithmicAdapter (placeholder)
forex/execution/        build_forex_bot, OandaAdapter + OandaCandleFeed, CurrencyExposureGuard
run_futures_bot.py      CLI, state in futures_state.db
run_forex_bot.py        CLI, state in forex_state.db
```

The isolation rule still holds (and `tests/test_isolation.py` still
enforces it): `core.live` imports neither engine, and futures and forex
never import each other.

One bar in the life of the bot:

```
broker fills resting orders during bar t   (real broker: live; paper: PaperBroker.on_bar)
bar t closes ──► LiveBot.step(bar t)
   1. read fills ─► SQLite ─► state machine   (scale-out leg filled? move stop to breakeven)
   2. expire unfilled entries; roll the trading day; daily-loss breaker
   3. must be flat? (futures: 10 min before close) ─► market close
   4. strategy.on_bar(bar t, position)       ◄── the same object the backtest ran
   5. modify stop / exit / size + send a new bracket ─► fills during bar t+1
```

## 2. Backtest-to-live parity: the most important test

If the live bot and the backtest disagree on the same data, one of them is
wrong, and you won't know which until real money tells you. So the paper
broker uses the backtester's own fill rules and the same `ExecutionModel`
(spread, slippage, fees, sizing), and the tests replay synthetic data
through both and compare trade by trade.

Results on synthetic data:

| Engine / strategy | Trades (bt vs live) | Entry, exit, reason | Net P&L |
|---|---|---|---|
| FX London/NY breakout, Asian reversion, hybrid | identical | identical | identical to the cent |
| Futures, no scale-out | identical | identical except flatten | within a few ticks per flattened trade |
| Futures with 1.5R scale-out | identical | same exit reasons | close, not exact |

Two differences are real and deliberate, because a live bot *cannot* do
what the backtest does:

* **Session flatten.** The backtest closes at the bar's close price. A live
  bot only learns the bar has closed after it has, so its market order
  fills at the *next* open. The gap is usually a tick or two.
* **Scale-out level.** The backtest puts the 1.5R level at
  `fill + 1.5 × (fill − stop)`. Live, the order is sent before the fill, so
  the level uses the expected entry (last close). On a 1-tick slippage
  that moves the level by 1.5 ticks.

A third difference is sizing: live sizes from the **balance** at decision
time, the backtest from cash at fill time. With lot rounding they agree in
these tests.

**Lesson.** A good live system is designed so that the differences are few,
small, known and tested, not "the backtest looked better and we don't know
why".

## 3. Server-side brackets, OCA and scale-out legs

A **bracket** is an entry with a protective stop and a profit target
attached. **Server-side** means the stop and target rest on the broker's
servers, not in your Python process. If your laptop dies, the stop still
protects you. That is the single most important safety property here.

**OCA (one-cancels-other):** the stop and target are linked; when one fills
the broker cancels the other, so you can't end up short after your stop
filled and then your target filled too.

**Scale-out** (take half off at 1.5R, move the rest to breakeven) needs the
position split in two. Brokers express partial OCA differently, so the
design uses the lowest common denominator: **legs**, each its own OCA
pair.

Worked example, MES long, entry 5000.00, stop 4990.00 (R = 10 points =
$50 per contract), strategy target 5030.00, 4 contracts:

| Leg | Qty | Target | Stop |
|---|---|---|---|
| 0 | 2 | 5015.00 (= 5000 + 1.5 × 10) | 4990.00 |
| 1 | 2 | 5030.00 | 4990.00 |

* Price hits 5015: leg 0 fills, +2 × 15 × $5 = **+$150**. Its stop is
  cancelled (OCA). The bot moves leg 1's stop to 5000.25 (breakeven + 1
  tick).
* Worst case now: leg 1 stops at 5000.25, +2 × 0.25 × $5 = +$2.50.
  Fees ≈ 4 contracts × 2 sides × $0.95 = $7.60. The trade nets about
  **+$145**, so after the scale-out the trade can no longer lose money,
  apart from slippage on the stop.
* Best case: leg 1 hits 5030, another +2 × 30 × $5 = +$300.

In R terms (initial risk = 4 × $50 = $200): stopped before scale-out = −1R;
scale-out then breakeven = 0.75R; scale-out then target = 2.25R. Compare
with no scale-out: −1R or +3R. Scaling out raises the win rate and lowers
the average win. Whether that helps is an empirical question for the
backtest, not a law.

If the strategy's own target is *closer* than 1.5R, the target would be hit
first, so the bot sends a single leg (that's what the backtest does too).

## 4. The state machine

A **finite state machine** (FSM) is a fixed set of states plus the only
moves allowed between them:

```
STOPPED ─► STARTING ─► RECONCILING ─► FLAT ⇄ ENTRY_PENDING ─► IN_POSITION ─► EXITING ─► FLAT
                                        any state ─► HALTED (needs a human) ─► STOPPED
```

Why bother, instead of a few booleans? Because booleans allow nonsense
combinations ("in position" *and* "entry pending" means you are about to
double your size). With an FSM, `IN_POSITION → ENTRY_PENDING` simply raises
`IllegalTransition`. Bugs become loud.

Circuit breakers are deliberately *not* states. A daily-loss lockout blocks
new entries, but an open position should keep its server-side stop and run
its course, so the lockout is a flag on top of the position state.

## 5. Persistence and crash safety

Every state change, bracket, fill and trade is written to SQLite
(`futures_state.db`, `forex_state.db`). SQLite gives **ACID transactions**:
a write either fully happens or doesn't, even if the power goes mid-write.
WAL mode lets you open the file in a viewer while the bot runs.

Two rules make crashes safe:

1. **Write first, then send.** A bracket is stored as `pending` *before*
   it goes to the broker.
2. **Idempotency keys.** The bracket's `client_id` is deterministic
   (`MES-20261130T150500-123`), and every adapter treats a repeated
   `client_id` as "already have it". Re-sending after a crash can't
   double the position.

On start-up the bot **reconciles**: it reads fills it missed, then compares
the database with the broker. The broker is the truth about *what* is held;
the database is the truth about *why*.

| Database says | Broker says | Action |
|---|---|---|
| flat | flat | FLAT, carry on |
| bracket open | same position, orders resting | resume IN_POSITION |
| `pending`, broker never heard of it | flat | crashed before send: mark cancelled, FLAT |
| bracket open | flat, no orders | closed while offline but fills unseen: mark `reconciled_missing`, alert |
| anything | a position the database doesn't explain | **HALT** and alert. Never guess. |

The test `test_restart_mid_trade_resumes_and_matches_uninterrupted_run`
kills the bot mid-trade, restarts it from the files, and checks the result
equals a run that never crashed.

## 6. Circuit breakers, with the maths

**Daily loss, −2%.** With 0.5% risk per trade, −2% is four full stop-outs
(fees and gaps make it a little fewer). The point isn't that the fifth trade
has negative expectancy; it's that a day this bad is evidence something is
off (news, a regime change, a bug), and stopping caps the damage of the
"something".

**Loss streak, 4.** How often should four losses in a row happen by chance?
If trades are independent with win rate $p$, the chance that a given trade
starts a run of 4 losses is $(1-p)^4$:

| Win rate $p$ | $(1-p)^4$ | Roughly once every |
|---|---|---|
| 0.60 | 2.6% | 39 trades |
| 0.40 | 13% | 8 trades |
| 0.34 (M3 Asian reversion) | 19% | 5 trades |

So for a low-win-rate strategy, 4 in a row is normal and the breaker fires
often. Read it alongside the strategy's win rate. The backtester runs the
same breaker, so the tear sheet already reflects it.

**Stale feed, 2 seconds.** If no data arrives for more than 2 s the bot
blocks entries until it resumes. Deciding on stale prices is deciding
blind. Positions keep their server-side stops. For OANDA the heartbeat is a
successful *tradeable* price poll; for IB, the last tick time.

All three are logged as JSON lines and, if you set a webhook URL, pushed to
your phone.

## 7. Currency exposure across FX pairs

Each FX trade is two currency bets. Long EUR/USD = long EUR, short USD.
Write a trade with risk $r$ (fraction of equity lost at the stop) as a
vector over currencies:

$$\text{long BASE/QUOTE}: \quad e_{BASE} \mathrel{+}= r,\quad e_{QUOTE} \mathrel{-}= r.$$

Worked example at 0.5% risk each:

| Trade | EUR | GBP | USD | CHF |
|---|---|---|---|---|
| long EUR/USD | +0.5% | | −0.5% | |
| long GBP/USD | | +0.5% | −0.5% | |
| short USD/CHF | | | −0.5% | +0.5% |
| **net** | +0.5% | +0.5% | **−1.5%** | +0.5% |

Three "different" trades are one big short-USD bet. Why that matters:
for two trades of risk $r$ with correlation $\rho$, the portfolio's risk is

$$\sigma_p = r\sqrt{2 + 2\rho}.$$

EUR/USD and GBP/USD typically have $\rho \approx 0.7$–$0.9$: at
$\rho = 0.9$, $\sigma_p = 1.95r$, nearly the same as one trade of double
size. The cap (default 1% net per currency) blocks the third trade above.
Trades that *reduce* a currency's exposure (here, a long USD/CHF) are
always allowed. `CurrencyExposureGuard` reads every pair's open brackets
from the shared `forex_state.db`.

## 8. Brokers

* **Paper** (default). `PaperBroker` simulates the broker server with the
  backtester's rules. Nothing leaves your machine.
* **OANDA v20** (`forex/execution/oanda.py`). Stdlib HTTP, no extra
  packages. Credentials only from `OANDA_API_TOKEN` and `OANDA_ACCOUNT_ID`.
  Practice server by default; the live server needs `--live` **and**
  `QL_CONFIRM_LIVE=yes`. Each leg is one order with `stopLossOnFill` and
  `takeProfitOnFill`, tagged `client_id:L<leg>` so trades map back. Fills
  come from the transaction stream, and realised P&L is taken from OANDA in
  your account currency (GBP for you). Note: UK retail margin on majors is
  3.33% (30:1); the paper default is 2%, so set `margin_rate` to match your
  account before trusting the margin cap.
* **IB Gateway** (`futures/execution/ib_gateway.py`). Optional
  `pip install ib_async`. Each leg is a native IB bracket (parent + LIMIT
  target + STOP, children OCA'd by IB). Setup: log into Gateway with your
  paper account, Configure > Settings > API > Settings, enable socket
  clients, port 4002, trusted IP 127.0.0.1. The front month and the roll
  date come from the M2 rollover code.
* **Rithmic**: a placeholder that explains itself. It needs FCM onboarding
  and Rithmic's conformance test first; the per-leg design maps onto
  Rithmic's native brackets when we get there.

**Pre-trade price check (added after the first practice run).** Before an
OANDA bracket is sent, the adapter fetches the live bid/ask and compares it
with the price the bot sized from. If they differ by more than half the stop
distance, the order is refused with a clear error, because the signal was
computed on prices that are not the live market. Market entries send the
stop as a **distance** (`stopLossOnFill.distance`), which OANDA applies to
the actual fill, so slippage can't put the stop on the wrong side. The bot
also refuses to send orders on a bar older than two bar lengths
(`max_bar_age`), which catches a feed that is replaying history.

Why this mattered: the first practice run used `--broker oanda` without
`--data oanda`, so the script replayed *synthetic* January bars (EUR/USD
near 1.10) into a live account trading near 1.16. A short's stop computed
from the made-up price sat below the real price, i.e. already "hit", and
OANDA rejected it with `STOP_LOSS_ON_FILL_LOSS`. OANDA's own check did its
job; now the script makes that mistake impossible (`--broker oanda` always
uses live candles) and the adapter catches any other source of stale
prices.

The OANDA and IB adapters are tested against fakes that mimic their APIs.
They have **not** been run against the real servers from here. The first
real run should be on practice/paper, watching the broker's own app.

## 9. Running the bots

```
# Paper, synthetic data, no account (Windows PowerShell or cmd)
python run_futures_bot.py --symbol MES --strategy hybrid
python run_forex_bot.py --pairs EUR_USD,GBP_USD,USD_CHF --strategy hybrid

# Paper on live OANDA prices (simulated orders)
set OANDA_API_TOKEN=...        (PowerShell: $env:OANDA_API_TOKEN="...")
set OANDA_ACCOUNT_ID=...
python run_forex_bot.py --pairs EUR_USD --data oanda

# OANDA practice account, real orders on demo money (always on live candles)
python run_forex_bot.py --pairs EUR_USD --broker oanda

# IB paper via Gateway
python run_futures_bot.py --symbol MES --broker ib --ib-port 4002

# Kill switch: flatten, cancel, halt
python run_forex_bot.py --pairs EUR_USD --broker oanda --kill
```

Alerts: set `QL_WEBHOOK_URL` to a Discord/Slack/ntfy webhook. Look inside
the state file with any SQLite viewer (DB Browser for SQLite on Windows):
`events` is the full story of a session.

## 10. Known limitations

* After a restart the strategy re-warms its indicators from history, but
  per-day counters inside a strategy (e.g. "trades taken today") restart
  from zero.
* A stop/limit entry lives for one bar, matching the backtest. Strategies
  that want resting orders for longer need `entry_ttl_bars`.
* A reversal signal closes the position; the new entry needs a fresh
  signal on a later bar (the backtest reverses in one step).
* MODIFY moves stops only, not targets.
* Paper state on replayed synthetic data is per run. When you paper trade
  on live OANDA prices (`--data oanda`) the simulated account is saved to
  `forex_state_<PAIR>_paper.json` so it survives restarts.
* Swaps/financing are booked by the paper broker and by OANDA, but the
  bot's `trades` table records P&L net of fees, with OANDA's financing
  included only when OANDA reports it on the closing fill.

## 11. How to review this PR

Read in this order:

1. **`core/live/types.py`** and **`broker.py`**: the vocabulary and the
   interface. Ask: could IB, OANDA and Rithmic all implement this?
2. **`core/live/paper.py`** `on_bar`: compare line by line with
   `Backtester._manage_intrabar` in `core/engine.py`. They should agree
   on order of checks (close, entry, stop, target) and on gap handling.
3. **`core/live/bot.py`** `step`, `_enter`, `_apply_fill`, `reconcile`:
   check the write-first ordering in `_enter`, and the truth table in
   `reconcile` against section 5.
4. **`core/live/breakers.py`**: thresholds and when they reset.
5. **`forex/execution/exposure.py`**: redo the table in section 7 by hand
   against `test_exposure_guard_counts_currency_legs_across_pairs`.
6. **Adapters**: `forex/execution/oanda.py` order bodies (compare with
   OANDA's v20 docs for `MarketOrderRequest`), and
   `futures/execution/ib_gateway.py` `place_bracket` (parent `transmit=False`,
   last child `transmit=True`).
7. **Tests** in `tests/live/`: start with
   `test_live_matches_backtest_entry_exit_and_pnl` and
   `test_restart_mid_trade_resumes_and_matches_uninterrupted_run`.
8. **Run it**: `python run_forex_bot.py --pairs EUR_USD,GBP_USD` and open
   `forex_state.db`. Find an `entry_blocked` event and explain why it
   fired.

Questions worth asking in review: what happens if the bot dies between the
broker filling the entry and the bot reading the fill? (Answer: the stop is
already at the broker, and reconcile picks up the fill on restart.) And
what if the broker rejects the bracket? (`order_rejected`, back to FLAT,
alert.)
