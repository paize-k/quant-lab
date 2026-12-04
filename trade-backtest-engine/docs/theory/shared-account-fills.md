# Why the SPX500 card said "Flat" with a trade open

*4 Dec 2026. Fix for the ORB and Donchian bots, plus the dashboard labels.*

## 1. What you saw

The SPX500_USD card showed a **Flat** badge next to **Open 1**, while OANDA
showed a live short of 9 units at 7319.5. The NAS100 card showed +158.67, and
the price chart had a cluster of grey exit squares at the end.

## 2. What actually happened

The ORB bot runs NAS100 and SPX500 in one process on one OANDA sub-account.
Each pair has its own `OandaAdapter`, and each adapter asks OANDA for "every
transaction on the account since last time". So **both bots saw both pairs'
fills**, and each one applied them:

| time (UTC) | event | effect of the bug |
|---|---|---|
| 14:50 | both shorts filled | SPX bot also recorded NAS's entry fill (and vice versa) |
| 21:00:03 | NAS bot's strategy exits | NAS sends the close |
| 21:00:04 | SPX bot polls, sees **NAS's** close fill | records a second copy, closes NAS's trade *itself*, and moves **its own** state `in_position -> flat` |
| 21:00:04 | SPX strategy says EXIT (16:00 New York) | ignored: the bot thinks it is flat, so there is nothing to exit |
| every bar after | SPX strategy says EXIT again | still ignored; these are the grey squares |

Three consequences:

1. **Wrong label.** The card badge came from the bot's state flag (`flat`),
   while "Open" came from the orders table (one open short).
2. **Wrong P&L.** Two copies of NAS's close fill (each +79.33, OANDA's own
   realised P&L) were summed: +158.67. The true result is **+79.33**.
3. **A missed exit.** The ORB rule is "flat by 16:00 New York"; SPX stayed
   open overnight (still protected by its stop and target at OANDA).

The Donchian bot (7 pairs, one sub-account) had the same bug: USD_CHF's entry
fill was copied into 6 other pairs' logs. No trade had closed yet, so no P&L
was wrong, but the first close would have done the same thing.

## 3. The fix

**Bot (`core/live/bot.py`, `_apply_fill`).** A fill whose order belongs to
another bot is ignored. A fill already recorded (same order, broker
transaction id, kind and leg) is ignored too, so a replay can never double
count. The broker is still the source of truth; each bot now only listens to
its own orders.

**Dashboard (`dashboard/app.py`, `dashboard/data.py`).**

* The card badge now shows **what is held**, read from the orders: `Short 9 @
  7319.5`, `Closing`, `Entry pending` or `Flat`. The bot's own state is shown
  in small text ("bot state flat").
* If the two disagree, the card shows **State out of sync** with what to do.
* "Open trades" on the card and "Open positions" in the header both count
  filled trades (open or closing), not entries still waiting.
* The Positions tab says "(1 open)" or "(1 open, 1 pending)".
* **Price chart:** markers are now the bot's real fills at their fill price
  (▲ long entry, ▼ short entry, ■ exit), not strategy signals. A strategy
  repeats "exit" every bar until it is flat, which is what made the cluster.
  Signals are still listed in the Bars tab. Prices use 1 decimal for indices,
  3 for yen pairs, 5 for other FX.
* The equity chart draws points, so a single closed trade is visible.

**Repair (`repair_shared_account.py`).** Removes the duplicate fill rows,
the fill events logged under the wrong bot, and recomputes affected trades
from OANDA's realised P&L. It only reports unless you pass `--apply`, and it
saves a `.bak` first. On a copy of your files it found:

```
forex_orb.db:      3 duplicate fills, 4 stray events,
                   NAS100 trade +158.67 -> +79.33, SPX500 out of sync -> restart
forex_donchian.db: 6 duplicate fills, 6 stray events
```

![after](img/shared-account-after-spx.png)

## 4. After merging

1. Stop the ORB and Donchian bots (Control tab, Stop).
2. `git pull`
3. Dashboard, **Control** tab, expander **Repair copied fills**: pick
   `forex_orb.db`, read what it will change, type REPAIR, press Repair. Then
   the same for `forex_donchian.db`. (Terminal alternative:
   `python repair_shared_account.py`, then again with `--apply`.) The button
   is disabled while a bot started from the dashboard is writing to that file.
4. Start both bots again. On start each bot re-checks with OANDA
   ("reconcile"), so SPX500 goes back to *in position*. Its strategy then
   sees a short held outside the session and **closes it on the first 5-minute
   bar outside 09:30-16:00 New York** (the never-hold-overnight rule). If you'd rather keep it to its
   stop or target, close nothing and leave the ORB bot off until it closes.

## 5. How to review this PR

1. **Read the test first:** `tests/live/test_shared_account.py`. It wires two
   bots so each sees the other's fills, like OANDA. Bot A exits; the test
   checks bot B is still in position and nothing is counted twice. It fails
   on `main` and passes here.
2. **The fix itself** is about ten lines at the top of `_apply_fill` in
   `core/live/bot.py`, plus `has_fill` in `store.py`.
3. **Dashboard:** `position_label`, `state_mismatch` and `fills` in
   `dashboard/data.py`; `bot_card` and `price_chart` in `dashboard/app.py`.
   Tests: the last four in `tests/dashboard/test_dashboard.py` rebuild your
   4 Dec `forex_orb.db` situation in miniature.
4. **Repair:** `core/live/repair.py`. Check that it never edits `kv` (the bot
   state) or `brackets`, only duplicate fills, stray events and trade P&L.
5. Run `python -m pytest tests/live tests/dashboard -q`.
