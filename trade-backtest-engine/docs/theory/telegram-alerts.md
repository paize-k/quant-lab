# Telegram trade alerts: copying the bots by hand

The paper bots trade OANDA practice accounts through OANDA's API. A prop
account with no public API can't be connected the same way, so the next best
thing is a **signal**: the bot tells you, on your phone, what it just did,
and you place the same trade yourself. This chapter covers how to set it up,
how the alerts are built so they can never hurt the bot, and the maths of
copying a trade onto an account of a different size with different loss
rules.

Code: `src/quant_lab/core/live/telegram.py`, wired in `run_forex_bot.py`.
Tests: `tests/live/test_telegram.py`.

---

## 1. Setup (about five minutes, on your phone and PC)

1. **Create the bot.** In Telegram, search for **@BotFather** (blue tick),
   press Start, send `/newbot`. Give it a name (e.g. `Quant Lab Alerts`) and
   a username ending in `bot` (e.g. `praise_quantlab_bot`). BotFather replies
   with a **token** like `123456789:AAH...`. Treat it like a password: anyone
   with it can send messages as your bot. Never paste it in a chat (including
   this one).
2. **Start a chat with your bot.** Tap the `t.me/...` link BotFather gives
   you and press **Start**. (A bot can't message you until you have.)
3. **Put the token in `.env`** (in `trade-backtest-engine`, next to the OANDA
   keys):

   ```
   TELEGRAM_BOT_TOKEN=123456789:AAH...
   ```
4. **Find your chat id.** In PowerShell, from `trade-backtest-engine`:

   ```powershell
   python run_forex_bot.py --telegram-test
   ```

   With no chat id set yet, it asks Telegram which chats have messaged the
   bot and prints a line like `TELEGRAM_CHAT_ID=987654321 (Praise)`. Copy
   that line into `.env`.
5. **Test it.** Run the same command again. You should get
   "Quant Lab test: Telegram alerts are working." on your phone.
6. **Restart the bots** (dashboard Control tab, or the usual commands). Each
   one prints `Telegram alerts on` at start and sends "Bot started ...".

Options in `.env`:

| Setting | Effect |
|---|---|
| `TELEGRAM_BLOCKED=1` | Also send signals a filter blocked (macro filters, exposure cap, breakers). Off by default: the Donchian bot can block often. |
| `TELEGRAM_COPY_BALANCE=10000` | Every new-trade alert also shows the size for an account of that balance (see §4). |
| `--no-telegram` | Command-line flag: no alerts for this run. |

If the token or chat id is wrong, the bot still runs normally and prints
`telegram: message not sent (HTTP 401: Unauthorized)` (never the token).

---

## 2. What you get

```
[donchian H4] NEW TRADE: BUY EUR_USD
Entry: market, about 1.085
Stop: 1.083 (20.0 pips)
Target: none (the bot exits on its signal or trailing stop)
Size: 250,000 units (2.50 lots)
Risk: 0.50% of balance (500.00 of 100,000.00)
Your size at 10,000: 25,000 units (0.25 lots)
Reason: donchian_long
```

| Alert | When | What you do |
|---|---|---|
| NEW TRADE | The order was accepted by OANDA | Place the same trade: direction, stop distance in pips, target, your size |
| FILLED | The bot sees the fill (next candle) | Nothing; confirms the price |
| MOVE STOP / MOVE STOP TO BREAKEVEN | Trailing stop tightened, or the first target hit | Move your stop |
| ENTRY EXPIRED | A limit/stop entry didn't fill in time | Cancel your pending order |
| CLOSED | Trade finished: exit, reason, P&L and **R** | Close yours if it's still open (e.g. a signal exit) |
| RISK LOCK / HALTED / CRASHED / NETWORK DOWN | Bot problems | Your copies keep their stops, but nobody is managing them |
| BLOCKED (optional) | A filter vetoed an entry | Nothing; shows the bot is alive and why it isn't trading |

Copy the **stop distance in pips**, not the stop price: your prop broker's
quotes differ slightly from OANDA's, and the distance keeps the risk the same.

---

## 3. Why sending can't hurt the bot

Talking to Telegram is a network call. Network calls can hang for seconds or
fail (the bots already died once on a dropped connection). If the bot waited
for Telegram, a slow Telegram would mean late orders; if a Telegram error
raised an exception, it could crash the trading loop. So:

**Producer / consumer queue.** `notify()` only formats the text and puts it
on a `queue.Queue` (microseconds). A separate **daemon thread** takes
messages off the queue and sends them. The trading loop is the producer, the
thread is the consumer, and the queue decouples their speeds. If Telegram
hangs, only the thread waits.

**Bounded queue.** The queue holds at most 200 messages. If it is full (Telegram
down for a long time), new messages are dropped and counted rather than
growing memory forever. Dropping an alert is better than stalling trading.

**Retries with exponential back-off.** A failed send is retried after 1 s,
then 2 s (wait `2^attempt` seconds), three attempts in all. Back-off gives a
temporary fault time to clear without hammering the server. Two cases are
special:

* **HTTP 429 (too many requests)**: Telegram says how long to wait in
  `retry_after`; the thread waits exactly that.
* **HTTP 400/401/403/404**: a bad token or chat id. Retrying can't fix it,
  so the thread gives up at once.

**Rate limit.** Telegram allows about one message per second to one chat, so
the thread spaces messages at least 1 s apart. When seven pairs all act on
the same H4 candle, their alerts queue up and arrive a few seconds apart
instead of being rejected.

**Belt and braces.** `Reporter` wraps the notifier call in `try/except`, so
even a bug in message formatting can't reach the bot.

**The token never appears in logs.** Telegram puts the token *in the URL*
(`https://api.telegram.org/bot<TOKEN>/sendMessage`), and some network errors
quote the URL. Every error text goes through `scrub()`, which replaces the
token with `***`, before it is printed. A test checks this.

---

## 4. Sizing a copy: same risk %, different account

The bot sizes every trade with **fixed-fractional risk** (chapter 2):

$$\text{units} = \frac{f \cdot B}{d \cdot v}$$

where $f$ is the risk fraction (0.5%), $B$ the balance, $d$ the stop
distance in price, and $v$ the value of one unit of price move per unit, in
account currency. For a copy on an account of balance $B'$, keep $f$, $d$
and $v$ the same:

$$\text{units}' = \text{units} \cdot \frac{B'}{B}$$

**Worked example.** The bot has $B$ = 100,000 and buys 250,000 EUR/USD with
a 20-pip stop: risk = 250,000 × 0.0020 = 500 = 0.5%. On a 10,000 prop
account, $10{,}000/100{,}000 = 0.1$, so 25,000 units = 0.25 lots, risking 50
= 0.5% of 10,000. That is the "Your size at 10,000" line.

This assumes both accounts are in the same currency. If not, use the
**risk %** line, which is always right: risk $f \cdot B'$ with the same stop
in pips, and let your platform's lot calculator do the conversion.

---

## 5. The prop rules in R

The account in your screenshot ("Alpha Direct": 1:30 leverage, 5% trailing
max loss, 3% max daily loss, 90% profit split) closes the account if either
loss limit is touched. Measure both in **R**, the risk of one trade:

* At 0.5% per trade, **3% daily = 6R** and **5% trailing = 10R**.
* **Trailing** means the 5% is measured from the highest balance (or
  equity) reached, not from the start. Make 4% and the floor rises with you;
  check the firm's rules for whether it stops rising once it reaches the
  starting balance.

How likely is a 10R drawdown? For a trend follower that wins about 35% of
trades, a run of $k$ losses in a row has probability $0.65^k$ per starting
point: $0.65^{10} \approx 1.3\%$, so over a few hundred trades a 10-loss
streak is **more likely than not**, and drawdowns made of mixed wins and
losses are deeper still. At 0.5% risk, the 5% trailing limit is tight for
this kind of strategy; 0.25% (5% = 20R) is much safer.

**Correlated trades count together.** The Donchian bot trades seven pairs,
and several can be open at once. Long EUR/USD, long GBP/USD and short
USD/CHF are all one bet against the dollar, and a single US data release can
stop all three out on the same day. The bot's currency-exposure cap (1% per
currency) limits this, but two or three stops in one day is 1.0 to 1.5%,
and the 3% daily limit includes open losses on many prop firms.

The bot's own daily breaker is 2% of *its* balance. That protects the paper
account, not your copy: if you copy at a larger risk %, your daily loss
grows in proportion.

---

## 6. Limits of copying by hand

* **Delay.** You see the alert seconds to minutes after the bot's fill. On
  H4 candles a few minutes rarely matter; on M15 they can.
* **Missed alerts.** If your phone is off, a trade can open and close
  without you. The CLOSED alert tells you what the result would have been.
* **Different prices.** Spreads and quotes differ between brokers, so your
  P&L won't match the bot's exactly. That is why the stop is given in pips.
* **No edge proven yet.** The strategy lab found no forex strategy with a
  trustworthy edge after deflated Sharpe and PBO. The paper test exists to
  find out. Copying onto money you can lose before that test has run its
  course is a bet on the backtest.
* **Firm rules.** Some prop firms restrict copy trading or third-party
  signals. Copying your own bot is usually allowed, but check the terms.

---

## Self-check

1. Why does `notify()` put the message on a queue instead of sending it?
2. A 401 is not retried but a 429 is. Why?
3. The bot risks 0.5% on 100,000 with a 30-pip stop. What size is the copy
   on a 25,000 account? (Answer: bot = 500 / 0.0030 = 166,667 units; copy =
   41,667 units, about 0.42 lots.)
4. With 0.5% risk, how many full losses in one day hit a 3% daily limit?
