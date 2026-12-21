# IBS paper bot (NAS100 + SPX500)

This is a forward test of the anomaly lab's best result,
[IBS mean reversion](strategy-anomalies.md) (walk-forward Sharpe 1.47,
decision made at 15:55). It runs on the OANDA **practice** account that the
stopped EUR/USD hybrid bot used (`OANDA_ACCOUNT_ID`). It keeps its own
database, `forex_ibs.db`, so its results never mix with the hybrid bot's.

    python run_forex_bot.py --strategy ibs --broker oanda

## The rule (frozen 21 Dec 2026, don't re-tune it mid-test)

The bot decides once a day, on the 5-minute bar that closes at 15:55 New York:

```
IBS = (price − today's cash-session low) / (session high − session low)       session = 09:30-16:00 NY
flat:  buy  if IBS < 0.1  and price > average of the last 200 session closes
long:  sell if IBS > 0.7  or the trade has been held 3 nights
stop:  3 × daily-range ATR(14) below entry (a safety net; the backtest had none)
```

The order is a market order at the next bar's open, so it fills between
15:55 and 16:00.

The backtest filled at the 16:00 close instead. Live fills come up to
5 minutes earlier, which is a small difference we'll be measuring.

**200-day average at start-up.** Five-minute warm-up candles only reach
back about 17 days. So the bot loads the last 300 OANDA daily candles when
it starts. Those close at 17:00 New York, an hour after the cash close,
which makes almost no difference to a 200-day average. From then on, every
session the bot sees replaces the loaded value for that date.

## What to expect

The backtest made about 16 trades a year per index, with each trade held
1-3 nights. It was in the market 12% of the time.

Three months gives roughly 8 trades. That is enough to catch broken
plumbing or fills much worse than the backtest assumed, but nowhere near
enough to prove the edge.

## Prop account (Alpha Direct)

Alpha bans holding positions over the weekend. The bot follows the
backtest, which does hold over weekends. So a copied trade still open on
Friday has to be closed by hand before the weekend. The Friday warning in
the Telegram copy lines covers this.

## How to review

- `src/quant_lab/forex/strategies/ibs.py`: the strategy.
- `tests/forex/test_ibs.py` covers four things:
  - entry at 15:55
  - the trend filter
  - exits, both on a strong close and after the maximum number of days
  - seeded closes being replaced by live sessions
- `run_forex_bot.py`: `IBS_FROZEN`, the account default and `seed_daily`.
- The dashboard's Control tab and kill switch list `ibs`.

## Stale-price check (added after go-live)

Every bot refuses new entries when its last OANDA price is more than 2 seconds old. On the PC that happens on about 3% of 5-minute bars (56 of 1,704 for the ORB bot since 16 Dec). ORB has dozens of chances a day, but IBS decides once, on the bar closing at 15:55 New York, so a 3% block rate would quietly skip about one trade in 33. The IBS bot therefore accepts a price up to 30 seconds old (`IBS_STALE_FEED_SECONDS` in `run_forex_bot.py`). For a market order placed once a day, a 30-second-old quote changes nothing that matters. Other bots keep 2 seconds.
