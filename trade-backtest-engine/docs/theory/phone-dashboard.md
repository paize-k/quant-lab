# Phone dashboard: watching the bots from your iPhone

The dashboard used to be reachable only from the PC it runs on
(`http://localhost:8501`). This change adds:

1. an **Overview** tab built for a phone screen: one card per bot across
   *every* state database at once (hybrid, Donchian, ORB, gold), plus a card
   for the **memecoin collector**;
2. a **phone mode** (`python run_dashboard.py --phone`): a second, read-only
   copy of the dashboard with a password;
3. a safe way to reach it from the phone: **Tailscale**, with no port opened to
   the internet.

## 1. Set it up (once, about 10 minutes)

On the PC:

1. Pull the change and reinstall nothing (no new packages):
   `git pull` in `Documents\Quant Lab`.
2. Pick a new password (10+ characters, not one you use anywhere else) and add
   it to `trade-backtest-engine\.env`:
   `QL_DASHBOARD_PASSWORD=your-long-passphrase-here`
3. If the memecoin collector is not in `Documents\memecoin-lab`, also add
   `QL_MEMECOIN_DB=C:\path\to\memecoin_lab.db`.
4. Install Tailscale for Windows from tailscale.com/download and sign in.
5. Start the phone view: `python run_dashboard.py --phone`
   (it serves `http://127.0.0.1:8502`; your normal dashboard on 8501 is
   untouched and can run at the same time).
6. In a second terminal: `tailscale serve --bg 8502`. The first time, it
   asks you to allow HTTPS certificates for your tailnet; say yes. It prints an
   address like `https://your-pc.tail1234.ts.net`. `tailscale serve status`
   shows it again later. `--bg` keeps it on after the terminal closes and after
   a reboot.

On the iPhone:

7. Install **Tailscale** from the App Store and sign in with the **same**
   account. Turn the VPN toggle on.
8. Open the `https://...ts.net` address in Safari, type the password.
9. Share button → **Add to Home Screen**. The saved link carries a "remember
   key", so the icon opens straight to the dashboard without the password.

To start the phone view at login, add one line to the logon task's script in
`Documents\trading-autostart` (next to the existing dashboard line):
`python run_dashboard.py --phone`. The `tailscale serve` setting survives
reboots by itself.

To turn remote access off: `tailscale serve reset`.
**Never** use `tailscale funnel`: that publishes to the whole internet.

## 2. Why Tailscale, and not "open a port"

There are three common ways to see a home PC's web page from a phone:

| Way | Who can reach the page | Risk |
|---|---|---|
| Port forward on the router (8501 → PC) | anyone on the internet | bots scan every address for open ports within minutes; any Streamlit bug or weak password is exposed to the world |
| Public tunnel (ngrok, Cloudflare quick tunnel, `tailscale funnel`) | anyone who finds the URL | same as above, just a harder-to-guess address |
| **Private network (Tailscale)** | only devices signed in to *your* Tailscale account | someone would need your Tailscale login *and* the dashboard password |

Tailscale builds an encrypted network (WireGuard) between your own devices.
The phone and the PC each get a private address; traffic between them is
encrypted end to end and goes PC ↔ phone directly when it can. Nothing on the
PC listens on the public internet.

**Defence in depth.** The design has three locks, each enough on its own
against a stranger:

1. Streamlit listens on `127.0.0.1` only (*loopback*: the PC talking to
   itself). Even another device on your home Wi-Fi cannot connect to it.
   `tailscale serve` is the one door: it accepts HTTPS connections from your
   tailnet and forwards them to `127.0.0.1:8502`.
2. Only devices in your tailnet can reach `tailscale serve`.
3. The page shows nothing until the password (or remember key) is right.

And a fourth, against mistakes rather than strangers: the phone copy is
**read-only**. It has no Control tab, no paper clean-up, no fill repair, and
the code under it opens every database with SQLite's `mode=ro`, which the
database engine itself enforces. A tap on the phone cannot start, stop or
change a bot.

## 3. The password and the remember key

A password check sounds trivial, but three details matter:

**Constant-time comparison.** `given == expected` in Python stops at the first
different character, so a wrong guess that shares the first 5 characters takes
a tiny bit longer than one that shares none. With enough tries an attacker can
measure that and guess the password one character at a time (a *timing
attack*). `hmac.compare_digest` always compares every byte, so its timing says
nothing. A wrong password also waits 1.5 s, which caps guessing at well under
one try a second per session.

**The remember key is an HMAC, not the password.** After a correct password
the page URL gets `?key=...`, where

    key = first 32 hex characters of HMAC-SHA256(password, "quant-lab dashboard remember-key v1")

HMAC (hash-based message authentication code) mixes a secret (the password)
with a message through SHA-256. Properties used here:

* you can't get the password back from the key (SHA-256 is one-way);
* you can't make a valid key without the password;
* change the password and every old key stops matching, which is how you "log
  out" a lost phone.

Worked example: with password `correct horse battery` the key is
`d2d552c4f9c5f495349be53408652297` (this is what the test checks against).
Add one `!` to the password and the key is completely different: that is the
avalanche property of hashes.

**Why 10+ characters.** The launcher refuses to start the phone view with a
shorter or empty password. 10 random lower-case letters is 26¹⁰ ≈ 1.4 × 10¹⁴
possibilities; at one guess per 1.5 s that is millions of years. (It is still
the *second* lock: a stranger can't even reach the login page without being in
your tailnet.)

## 4. Is the memecoin collector alive?

The collector (paize-k/memecoin-lab) writes an event every 60 s while its live
feed is connected (`feed_heartbeat`). The card uses the same rule as the
collector's own daily report:

* **Collecting**: the last heartbeat (or `feed_connected`) is at most 150 s
  old (60 s rhythm plus slack for a slow write);
* **Feed down, retrying**: the newest event is a `feed_disconnected` /
  `feed_silent` from the last 5 minutes. The feed retries with a wait that
  doubles up to 60 s, logging each failure, so while the program is alive
  there is always a fresh one;
* **Stopped**: it logged `collector_stopped`, *or* there is no sign of life
  for longer than that. A crash, a closed window or a sleeping PC write
  nothing at all, so silence has to count as stopped.

Example: last heartbeat 13:00:00, now 13:02:00 → 120 s → Collecting.
Now 13:03:00 → 180 s > 150 s, newest event still that heartbeat → Stopped
(probably the PC went to sleep).

**Keeping it cheap on a 2.5 GB file.** The card refreshes every 10 s, so a
slow query would make the phone sluggish and compete with the collector for
the disk. Each query is chosen to touch little data:

* `SELECT ... FROM events ORDER BY id DESC LIMIT 2000`: `id` is the table's
  primary key (a B-tree), so SQLite walks it backwards and stops after 2,000
  rows: about 33 hours of heartbeats, enough for the 24 h warning count;
* `SELECT id, ts FROM snapshots ORDER BY id DESC LIMIT 1` instead of
  `COUNT(*)`: counting would read every one of millions of rows, while the
  largest id of an insert-only table *is* the number of rows ever written;
* only `tokens` is scanned (one row per coin, ~85k rows, milliseconds).

The collector uses SQLite's WAL mode (write-ahead log), so readers never block
it and it never blocks readers.

## 5. Bot health on the Overview

Each bot card shows what it holds (from its orders, the same badge as the
Monitor tab) and a health badge:

* **Live**: the bot's newest event is younger than three of its bars
  (EUR/USD hybrid M15 → 45 min; Donchian H4 → 12 h; ORB M5 → 15 min; gold H1
  → 3 h). Bots write one line per closed bar, so three missed bars usually
  means the process or the PC stopped;
* **Quiet 5 h** (amber): older than that. Over a weekend every bot is quiet,
  which is true, not a bug;
* **Stopped / Halted**: from the bot's own state.

Money is **broker results only** (OANDA practice), so a synthetic replay can't
inflate the total. Each account's currency is summed as-is.

## 5b. Unrealised (open) P&L

*Realised* P&L is booked: the trade closed and the money is in the balance.
*Unrealised* P&L is what an open trade would make if you closed it right now;
it moves with the price and only becomes real at the exit. The cards show it
as **Open P&L** next to the closed-trade numbers (Overview, the Monitor strip
and bot cards, and a column in the Positions table).

Where the number comes from (`src/quant_lab/dashboard/unrealised.py`):

1. **Live from OANDA.** `GET /v3/accounts/{id}/openTrades` gives each open
   trade's `unrealizedPL`, already in the account's currency at the current
   price (the figure the OANDA app shows). Each bot order's legs are tagged
   `<order id>:L0`, `:L1`, so they are summed back into one number per order.
   Each state file reads its own sub-account (`forex_donchian.db` →
   `OANDA_DONCHIAN_ACCOUNT_ID`, and so on). Only GET requests, cached 15 s.
2. **Estimate** (marked "estimate, last bar") when OANDA can't be asked:

       open P&L ≈ side × (last bar close − fill) × open size

   Worked example: short 3,000 GBP/USD filled at 1.2710, last close 1.2672:
   −1 × (1.2672 − 1.2710) × 3,000 = −1 × −0.0038 × 3,000 = **+11.40** (USD,
   the quote currency). It lags the live price by up to one bar and, for pairs
   like USD/JPY, is in the quote currency (yen), not the account's.

Open P&L is *not* added into Net P&L: a trade that is +40 now can still close
at its stop. Watching it is useful for prop-account limits (Alpha's 1% max
open loss per asset counts open P&L), but don't judge a strategy by it.

## 6. How to review this PR

See `00-how-to-review-a-pr.md` for the general steps. Here:

1. **Security first.** In `run_dashboard.py`, check `--server.address` is
   `127.0.0.1` in every mode (`test_launcher_binds_loopback_only`), and that
   `--phone` refuses to start without a 10+ character password
   (`test_launcher_refuses_phone_view_without_password`).
2. **Read-only.** In `app.py`, search for `READ_ONLY`: the Control tab is
   skipped, `paper_ids` is empty so the clean-up never shows, and the repair
   panel lives inside the Control tab. `test_phone_view_is_read_only...`
   asserts there is no Control tab and no "Clear paper" button.
3. **Password gate.** `require_password()` runs before any tab is drawn and
   calls `st.stop()` otherwise. `test_phone_view_asks_for_password_first`
   checks nothing (not even a bot name) shows before the password, a wrong
   password shows an error, and the right one sets the remember key.
4. **Collector rules.** `memecoin.py` `classify()` against the table in
   section 4; `test_collector_health_rules` has one case per row.
5. **Try it.** `python run_dashboard.py --phone`, open
   `http://127.0.0.1:8502` on the PC, and drag the browser window narrow (or
   press F12 → phone icon): cards stack into one column.
6. Run `pytest tests/dashboard`.
