# Keeping live bots up through network drops

On 3 Dec 2026, around 20:04 UK time, both OANDA practice bots died within two
minutes of each other. The Donchian bot got `WinError 10054` ("an existing
connection was forcibly closed by the remote host") and the EUR_USD bot got a
TLS handshake timeout. Both errors came from the price heartbeat, a harmless
read, yet the whole process exited. This note explains the fix and the ideas
behind it.

## 1. Transient vs permanent errors

Intuition: some failures fix themselves if you wait (the Wi-Fi blinked, a load
balancer recycled a connection, OANDA had a busy second). Others never fix
themselves (a wrong or revoked token). Retrying the first kind is cheap;
retrying the second kind just hides a problem you need to see.

| Failure | Example | Treatment |
|---|---|---|
| Could not connect | DNS failure, `WinError 10054` during the TLS handshake, handshake timeout | retry (any request) |
| Connection broke after sending | read timeout, reset while reading | retry reads only |
| Server trouble | HTTP 500/502/503/504, 429 too many requests | retry reads only |
| Credentials refused | HTTP 401/403 | **stop loudly**, never retry |
| Request wrong | HTTP 400/404 | report as a normal broker error |

In code: `BrokerConnectionError` (transient) and `BrokerAuthError` (permanent)
in `src/quant_lab/core/live/broker.py`; the classification is in
`OandaClient.request` (`src/quant_lab/forex/execution/oanda.py`).

## 2. Exponential backoff

After failure *k* (counting from 1) the client waits

$$ w_k = b \cdot 2^{k-1} $$

with base $b = 2$ s and at most 3 tries, so the waits are 2 s then 4 s. The
worst case for one request is the tries plus the waits:
$3 \times 10\text{ s timeout} + 2 + 4 = 36$ s. Why double each time? If the
outage is short, the first retry catches it; if it is long, you stop hammering
a server that is already struggling.

The dashboard launcher uses the same idea one level up, with much longer
waits: 15 s, 30 s, 60 s ... capped at 10 minutes, giving up after 10 crashes in
a row. A run that stayed up for an hour resets the count.

## 3. Idempotency: why an order is not resent blind

A request is **idempotent** if sending it twice has the same effect as sending
it once. Asking for prices is idempotent. Sending a market order is not: if
the first attempt reached OANDA and only the *reply* was lost, a resend could
open a second position.

So the client resends a non-GET request only when the failure happened
*before* anything left the machine (`sent=False`: the connection or TLS
handshake failed, which is exactly what `URLError` means in `urllib`). If the
connection broke after sending, the bot does not guess. The order path already
handles this: the bracket is written to SQLite first, the client id is
deterministic, and the next fill poll or `reconcile` finds out what OANDA
actually did.

## 4. Not losing a bar

Each closed bar runs: read fills -> housekeeping -> read the account ->
strategy decides -> act. If the network fails in the *reads*, the strategy has
not seen the bar, so the bot keeps the bar and offers it again 5 s later
(`LiveBot.try_step`). Once the strategy has seen the bar it is "committed"
and never replayed, because replaying would feed the indicators the same
candle twice. Either way the open position keeps its stop and target on
OANDA's servers, so a network drop never leaves a trade unprotected.

## 5. What you will see in the log

* `network_retry` (stderr): one line per retry, with the wait and error.
* `network_error` / `network_ok` (SQLite events, dashboard): when a bar step
  could not finish, and when the network came back.
* `feed_error` / `feed_ok`: the price heartbeat could not be read; the stale
  feed breaker blocks new entries until prices are fresh again.
* `bot_restarting` / `bot_crashed` (stderr): the launcher restarted the
  script, or decided not to (bad credentials, or too many crashes).

## Self-check

1. Why is retrying a `GET /pricing` after a read timeout safe, but retrying a
   `POST /orders` after a read timeout not?
2. With base 2 s and 3 tries, how long does the client wait in total before it
   gives up? (Answer: 6 s of waiting, plus the timeouts.)
3. Why does a 401 stop the bot instead of retrying for an hour?
