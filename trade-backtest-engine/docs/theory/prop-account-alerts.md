# Prop-account alerts: sizing a copy for a $2,500 Alpha Direct account

The paper bots size every trade for a 100,000 OANDA practice account. You copy
them by hand onto three $2,500 Alpha Capital "Alpha Direct" accounts in MT5,
where a different set of rules applies. This change makes every Telegram
alert answer the two questions you have when the phone buzzes:

1. **How many lots do I place?**
2. **Does this trade fit the prop firm's rules, and how much room is left?**

A word first, because it matters more than the maths: **none of these bots
has a proven edge.** Every test so far (deflated Sharpe, PBO, the strategy
scoreboard) says the same. The alerts make your copies fit the rules. They do
not make the trades good, and each alert says so in its last line.

## What an alert looks like now

```
[donchian H4] NEW TRADE: BUY EUR_USD
Entry: market, about 1.085
Stop: 1.083 (20.0 pips)
...
--- Alpha Direct $2,500 (EURUSD) ---
Lots: 0.07 -> about $15.40 at the stop ($2.20 per 0.01 lot, incl. 10% for spread/slippage)
News soon: USD CPI at 15:18 UTC (MT5 17:18). Don't let the stop or target fill between ...
Per-asset room on EUR_USD: $9.60 of $25
Room left: daily $59.60 of $75 | drawdown $109.60 of $125 | lots 1.18 of 1.25 (today's P&L +0.00, open risk $15.40)
Unproven bot: no tested edge. Copy only what you can afford to lose.
```

Other lines you may see: `SKIP SUGGESTED: ...` (with the reason),
`NEWS WINDOW: ...` (this entry or close is inside the ±5 minute window),
`FRIDAY: no weekend holds ...`, `Place ONE order and close part by hand at
Target 1` (the bot scales out; two orders within 60 s counts as splitting),
and `Same-direction re-entry within 10 min of a $X loss`. Fill and close
alerts add your copy's size and its estimated P&L, and timed messages arrive
on their own: `FRIDAY CLOSE` (14:00 and 16:00 New York on Fridays) and `NEWS
AHEAD` (about 20 minutes before a window, while a copy is open).

## 1. The sizing maths

### Money lost at the stop, per lot

The bot tells us its own size `q_bot` (units) and its loss at the stop
`L_bot` (dollars). Their ratio is the dollars lost **per unit** if the stop
is hit:

$$ \ell = \frac{L_\text{bot}}{q_\text{bot}} $$

This is the trick that keeps the code short: `L_bot` already includes the
conversion from the quote currency to dollars (for USD_JPY the loss is in
yen first), so `ℓ` is in dollars for every pair.

One MT5 lot is `C` units: 100,000 for FX, and for index CFDs whatever the
symbol specification says (NAS100 at many brokers is 1 unit per lot, so
1.00 lot = $1 per point, but **check it in MT5**: right-click the symbol,
Specification, Contract size, then set `PROP_CONTRACT_SIZES`). Add a buffer
`b` (default 10%) for spread and slippage, because a stop in a fast market
fills worse than its price. Dollars lost per lot:

$$ \text{per\_lot} = \ell \cdot C \cdot (1 + b) $$

### Lots

You aim to lose about `T = $17.50` (0.7% of $2,500) if the stop is hit. The
lots are that target divided by the loss per lot, **rounded down** to the lot
step (0.01), because rounding up could take you over a limit:

$$ \text{lots} = \left\lfloor \frac{\min(T,\ R_\text{asset},\ R_\text{day})}{\text{per\_lot}} \right\rfloor_{0.01} $$

where `R_asset` and `R_day` are the room left under the per-asset and daily
limits (section 2). Then:

* if even the **minimum lot** (0.01) loses more than the $25 per-asset limit,
  the alert says **SKIP SUGGESTED: stop too wide**. There is no size that
  fits;
* if the minimum lot fits the limits but is above the $17.50 target, the
  alert uses 0.01 and says so;
* the total open lots may not pass 1.25, so the size is cut to fit.

### Worked example 1: EUR_USD

The bot buys 250,000 units with a 20-pip stop and $500 at risk.

* `ℓ = 500 / 250,000 = $0.002` per unit
* `per_lot = 0.002 × 100,000 × 1.10 = $220`
* `lots = floor(17.50 / 220) = floor(0.0795) = 0.07`
* risk at the stop: `0.07 × 220 = $15.40`

Sanity check by hand: a 20-pip stop on 0.07 lots is `20 pips × $0.70 per pip
= $14`, plus 10% = $15.40.

### Worked example 2: a wide stop

The bot risks $3,000 on 100,000 units (a 300-pip stop). `per_lot = 0.03 ×
100,000 × 1.10 = $3,300`, so 0.01 lots already loses **$33**, over the $25
per-asset limit. The alert says to skip. This happens with the H4 Donchian
bot's 3-ATR stops on volatile pairs: a $2,500 account is simply too small
for some of its trades.

### Worked example 3: USD_JPY lot granularity

The bot sells 40,000 units with a 120-pip stop and $320 at risk.
`per_lot = 0.008 × 100,000 × 1.1 = $880`, so `17.50 / 880 = 0.0199`, rounded
down to **0.01** lots ($8.80 at risk). On a small account the 0.01 lot step
is coarse: you will often risk well under the target, never over it.

## 2. The limits and the tally

| Rule (Alpha Direct, $2,500) | Setting | How the alerts handle it |
|---|---|---|
| Max open loss per asset 1% = $25 | `PROP_MAX_ASSET_LOSS` | open risk on that symbol is subtracted before sizing |
| Daily loss 3% = $75 | `PROP_DAILY_LOSS` | `R_day` below |
| Trailing drawdown 5% = $125 | `PROP_MAX_DRAWDOWN` | estimated, shown in "Room left" |
| Max 1.25 lots open | `PROP_MAX_LOTS` | sizes are cut to fit |
| No weekend holds | `PROP_FRIDAY_*` | Friday flags and reminders |
| No open/close ±5 min of high-impact news | `PROP_NEWS_MINUTES` | warnings |
| Average trade over 2 min | | close alert notes trades under 2 min |
| No splitting an order within 60 s | | "Place ONE order" note |

### Open risk

For each copy that is open or still an order, the money still at risk is
the distance to its stop:

$$ \text{risk} = \max\big(0,\ (\text{entry} - \text{stop}) \times \text{side}\big) \times \text{money per price unit} \times \text{lots} $$

When the bot moves the stop to breakeven or beyond, this becomes 0. (Profit
already locked in is not counted as extra room, to stay on the safe side.)

### Daily room

Alpha measures the daily loss from the start-of-day balance (or equity,
whichever is higher) at MT5 midnight, which is 17:00 New York. Your loss
right now, in the worst case where every open copy hits its stop, is

$$ \text{worst loss today} = -\text{realized today} + \text{open risk} $$

and that must stay under $75, so the room left is

$$ R_\text{day} = 75 + \text{realized today} - \text{open risk} $$

A winning trade today gives you more room; a losing one takes it away.

### Per-asset room

$$ R_\text{asset} = 25 - \text{open risk on that symbol} - \text{recent same-direction loss} $$

The last term is Alpha's anti-workaround rule: closing a losing trade and
opening another the same way on the same asset within 10 minutes counts as
one position, so that loss still uses the room.

### Trailing drawdown (an estimate)

The tally replays the copies' closed P&L to find the peak balance and the
current one, and shows `125 − (peak − now) − open risk`. It is an estimate:
it does not see intraday equity peaks, and it only knows the trades the
alerts suggested.

### Example: two trades and a loss

Start of day, nothing open: daily room $75. The EUR_USD copy above opens:
room `75 − 15.40 = $59.60`. It loses: the bot loses $500 on 250,000 units,
so the copy (7,000 units) loses `500 × 7,000 / 250,000 = $14`. Now realized
today is −$14, open risk 0, room `75 − 14 = $61`. Five minutes later the bot
buys EUR_USD again: per-asset room is `25 − 14 = $11`, so the copy is
`floor(11 / 220) = 0.05` lots.

## 3. News windows

The calendar is the one the macro filters already download
(`data/macro/calendar.csv`, refreshed daily): US non-farm payrolls, CPI,
retail sales, GDP and FOMC decisions. A release affects an instrument if its
currency is in the symbol: both currencies of an FX pair, and the quote
currency of an index or gold (`NAS100_USD` → USD).

* At entry: if now is within 5 minutes of a release, `NEWS WINDOW`; if a
  release is coming soon, `News soon` (your stop or target must not fill in
  the window either).
* While a copy is open: `NEWS AHEAD` about 20 minutes before the window, so
  you can close first.

**Limit:** only US releases are in the calendar. ECB, BoE, BoJ and other
releases are not, so check a calendar yourself for EUR, GBP and JPY trades,
or put those dates in your own CSV (`PROP_NEWS_CSV`, same columns).

## 4. The tally only knows what you told it

The tally lives in `prop_ledger.db` and every bot process shares it, because
the daily limit covers the whole account. It assumes you copied each trade
at the suggested size. When you don't, tell it:

```
python prop_ledger.py                  # what it thinks is open, and room left
python prop_ledger.py skip  EUR_USD-2026     # you skipped this one
python prop_ledger.py lots  EUR_USD-2026 0.05
python prop_ledger.py close EUR_USD-2026 -12.40
```

MT5 is always the truth; the tally is a helper. If you copy every alert onto
all three accounts at the same size, one tally describes each of them.
(Alpha asks you to email support before copying between your own accounts.)

## Set-up

In `.env` (all lines are in `.env.example`):

```
PROP_BALANCE=2500
PROP_TARGET_RISK=17.5
PROP_CONTRACT_SIZES=NAS100_USD=1,SPX500_USD=1   # check in MT5
PROP_SYMBOLS=NAS100_USD=NAS100,SPX500_USD=US500 # your MT5 names
```

Restart the bots. The "Bot started" message then says "Sized for Alpha
Direct $2,500". For another prop account, change the numbers: money limits
take dollars (`25`) or a percent of the balance (`1%`).

Assumptions: the OANDA account and the prop account are both in USD.

---

# How to review this PR

1. **Start with the maths**: `src/quant_lab/core/live/prop.py`, function
   `size_copy`. Check it against worked example 1 above with a calculator.
   Things to look for: rounding is *down*; the skip check uses the minimum
   lot; the buffer is applied once.
2. **Rules**: `PropRules` and `PropRules.from_env`. Are the defaults the
   Alpha Direct numbers you agreed to? Is `day_start_ny = 17:00` right for
   your MT5 server (it shows GMT+2 in winter, GMT+3 in summer)?
3. **Tally**: `PropDesk.tally` and `open_risk`. Read the daily-room formula
   and compare it with section 2.
4. **Alerts**: `telegram.py`, the new `_prop` helper. A failure in the prop
   desk must never lose the trade alert itself: the test
   `test_prop_failure_never_loses_the_alert` checks that.
5. **Tests**: `tests/live/test_prop.py` (18 tests). Run
   `python -m pytest tests/live/test_prop.py -q`.
6. **Try it**: set `PROP_BALANCE=2500` in `.env`, run
   `python prop_ledger.py` (should print an empty tally), then restart a
   bot and wait for the "Sized for Alpha Direct" start message.
7. **Before the first real copy**: check your NAS100 and US500 contract
   sizes in MT5 and set `PROP_CONTRACT_SIZES`. A wrong contract size makes
   every index lot size wrong.
