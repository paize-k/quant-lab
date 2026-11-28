# Milestone 3: the forex engine, and the theory behind it

This report explains what the forex engine does and *why*, with the maths
and worked numbers. Read it alongside the code: every section names the
file where the idea lives. The last section is a guide to reviewing the PR.

Contents

1. Prices, pips and what a pip is worth
2. Position sizing from risk
3. Bid, ask and the spread
4. Overnight financing (swaps) and triple Wednesday
5. Sessions: why time of day matters in FX
6. The indicators, defined
7. The four strategies
8. Using a higher timeframe without looking ahead
9. Validation: what the numbers mean
10. What the synthetic results teach
11. Known limitations
12. How to review this PR

---

## 1. Prices, pips and what a pip is worth

`forex/config/pairs.py`

A pair `BASE/QUOTE` such as EUR/USD = 1.1000 means **1 EUR costs 1.1000
USD**. You always buy or sell the *base* currency and pay in the *quote*
currency.

A **pip** is the conventional "unit" of movement: 0.0001 for most pairs,
0.01 when the quote is JPY. Brokers quote one more decimal (a fractional
pip, or "pipette"), which is why `price_precision` is 5 or 3.

If you hold $u$ units and the price moves by one pip, your profit **in the
quote currency** is

$$\text{pip value}_{\text{quote}} = u \times \text{pip size}.$$

Your account is in USD, so that has to be converted:

$$\text{pip value}_{\text{USD}} = u \times \text{pip size} \times \underbrace{\text{(USD per 1 unit of quote)}}_{q}$$

`quote_to_account_rate` computes $q$:

| Pair (USD account) | $q$ | Why |
|---|---|---|
| EUR/USD | 1 | the quote already is USD |
| USD/JPY at 150 | 1/150 | 1 JPY = 1/150 USD |
| EUR/JPY | 1/(USD/JPY) | a cross: needs a USD/JPY rate passed in `rates` |

**Worked example.** 100,000 units:

* EUR/USD: $100{,}000 \times 0.0001 \times 1 = \$10.00$ per pip.
* USD/JPY at 150: $100{,}000 \times 0.01 \times \tfrac{1}{150} = \$6.67$ per pip.
* EUR/JPY at 162 with USD/JPY at 150: also $\$6.67$ per pip, because the
  pip is measured in JPY either way.

Profit on a closed trade is the same idea with the full move:

$$\text{P\&L}_{\text{USD}} = (\text{exit} - \text{entry}) \times \text{side} \times u \times q, \qquad \text{side} = +1 \text{ long}, -1 \text{ short}.$$

For USD/JPY, $q$ depends on the price itself; the engine values it at the
exit price.

## 2. Position sizing from risk

`ForexPairSpec.units_for_risk`, `ForexExecutionModel.size`,
`core/sizing.py`

The idea is **fixed-fractional risk**: decide how much of your equity you
are willing to lose if the stop is hit (for example 0.5%), and let that
choose the size. A tight stop gives a big position and a wide stop a small
one, but the money at risk stays the same.

$$\text{units} = \left\lfloor \frac{\text{equity} \times \text{risk}}{\text{stop pips} \times \text{pip value per unit}} \right\rfloor_{\text{lot step}}$$

The floor (rounding *down*) matters: rounding up would risk more than you
chose.

**Worked example.** Equity $10,000, risk 1% = $100, EUR/USD stop 20 pips
below entry. Pip value per unit is $0.0001, so

$$\text{units} = \frac{100}{20 \times 0.0001} = 50{,}000.$$

If the stop is hit you lose $20 \times 0.0001 \times 50{,}000 = \$100$, as
planned (plus the spread, see section 3).

**The margin cap.** US retail FX requires 2% margin on majors (50:1
leverage). Margin is

$$\text{margin} = u \times \text{(USD value of 1 base unit)} \times 2\%.$$

For 50,000 EUR/USD at 1.10: $50{,}000 \times 1.10 \times 0.02 = \$1{,}100$.
A very tight stop can ask for more units than your margin allows; the model
then caps the size at $\text{equity} / (\text{base value} \times 2\%)$. In
the USD/JPY test, a 2-pip stop on $10,000 asks for 750,000 units but the cap
is 500,000.

## 3. Bid, ask and the spread

`core/engine.py` (`quote`, `half_spread`), `forex/engine.py` (`quote_bar`),
`forex/data/candles.py`

A dealer shows two prices: the **bid** (what they pay you when you sell)
and the **ask** (what you pay when you buy). The gap is the **spread**, the
main trading cost in spot FX.

$$\text{mid} = \frac{\text{bid} + \text{ask}}{2}, \qquad \text{spread} = \text{ask} - \text{bid}.$$

Rules the engine follows, and why:

| Action | Executes on | So it triggers when |
|---|---|---|
| Buy to open a long | ask | – |
| Sell to close a long (stop, target, exit) | bid | long stop: **bid** low ≤ stop |
| Sell to open a short | bid | – |
| Buy to close a short | ask | short stop: **ask** high ≥ stop |

Charts usually show mid (or bid) prices, so a chart can say "the high never
reached my stop" when the *ask* did. The test
`test_short_stop_triggers_on_ask` builds exactly that case: the mid high is
1.10195, the stop is 1.1020, and the stop still fires because the ask is 0.8
pips higher.

**Modelled spread.** With mid-only data the engine adds half the spread
each way: ask = mid + s/2, bid = mid − s/2. From 21:00 to 23:00 UTC (the
daily rollover, when banks are closed and liquidity is thin) the spread is
multiplied by 3. The 3x is an estimate, not a published number.

**Cost of a round trip.** Opening and closing on an unchanged mid costs
exactly one spread. At 1.6 pips on 50,000 EUR/USD that is
$1.6 \times \$5 = \$8$. The tear sheet reports this as *Total
Slippage/Spread*: each fill's distance from mid, times size.

**Why the spread matters more than it looks.** Measure it against your
stop. Let $S$ be the stop and $T$ the target in pips, and $c$ the spread.
A winner makes $T - c$ and a loser loses $S + c$ (roughly). The win rate
$p$ needed just to break even solves $p(T - c) = (1-p)(S + c)$:

$$p^* = \frac{S + c}{S + T}.$$

* Breakout: $S = 20, T = 40, c = 1.6$ gives $p^* = 21.6/60 = 36\%$.
* Asian reversion: $S = 6, T = 4, c = 1.6$ gives $p^* = 7.6/10 = 76\%$.

Tight-stop, small-target strategies need very high hit rates once the
spread is included. Section 10 shows this in the results.

## 4. Overnight financing (swaps) and triple Wednesday

`ForexPairSpec.swap_amount`, `ForexExecutionModel.carry`,
`forex/config/costs.py`

Spot FX settles two business days after the trade (T+2). Holding a
position past the daily cut-off (17:00 New York) means rolling it forward
a day, which is effectively borrowing one currency and lending the other.
You earn the interest rate of the currency you are long and pay the rate
of the one you are short, minus the broker's markup:

$$\text{swap per night} \approx u \times P \times \frac{r_{\text{base}} - r_{\text{quote}} - m}{365} \quad \text{(in quote currency, long position)}.$$

**Worked example.** Long 100,000 EUR/USD at 1.10, $r_{EUR} = 2\%$,
$r_{USD} = 4\%$, markup $m = 0.25\%$:

$$100{,}000 \times 1.10 \times \frac{0.02 - 0.04 - 0.0025}{365} = -\$6.78 \text{ per night}.$$

The paper-default profile uses OANDA's published −$8.83 per 100k (Feb 2026),
which is in the same range. Real rates change with central-bank policy, so
replace them with live values.

**Triple Wednesday.** A Wednesday trade settles on Friday. Rolling it at
Wednesday's 17:00 ET moves settlement over the weekend to Monday, so
Wednesday's rollover books **three** nights. The engine finds each 17:00 ET
between one bar and the next (`rollovers_between`) and charges
`swap_nights` = 3 on Wednesday, 1 on other weekdays, 0 at the weekend.
Using New York time means daylight saving is handled automatically (17:00
ET is 22:00 UTC in winter and 21:00 UTC in summer).

## 5. Sessions: why time of day matters in FX

`forex/config/sessions.py`

FX trades 24 hours, but liquidity moves around the globe:

| Session (UTC) | Character |
|---|---|
| Asian 00:00–07:00 | quiet, narrow ranges, more mean reversion |
| London 07:00–16:00 | the biggest centre; volatility jumps at the open |
| New York 13:00–21:00 | US data releases, often at 13:30 |
| **London/NY overlap 13:00–17:00** | both centres open: deepest liquidity, biggest moves |
| Rollover 21:00–23:00 | banks rolling positions; spreads widen |

Volatility tends to cluster: quiet periods are followed by expansion. The
breakout strategy relies on that, entering when the overlap breaks out of
a tight Asian range. The reversion strategy relies on the opposite effect:
in the quiet Asian hours, pokes outside the early range often fail.

## 6. The indicators, defined

`core/indicators.py`. Each updates one closed bar at a time, so the same
code runs in backtests and live.

**ATR (Average True Range)**, a measure of how far price typically
travels in a bar:

$$TR_t = \max(H_t - L_t,\ |H_t - C_{t-1}|,\ |L_t - C_{t-1}|), \qquad ATR_t = ATR_{t-1} + \frac{TR_t - ATR_{t-1}}{n}.$$

(Wilder smoothing: like an EMA with $\alpha = 1/n$.) Stops set in ATRs
adapt to volatility.

**RSI (Relative Strength Index)** compares average gains with average losses:

$$RS = \frac{\text{avg gain}_n}{\text{avg loss}_n}, \qquad RSI = 100 - \frac{100}{1 + RS}.$$

Low RSI (below 30–40) means recent closes were mostly down, which in an
uptrend is a pullback.

**Bollinger Bands**: $\text{mid} = SMA_n$, bands $= \text{mid} \pm k\sigma_n$.
For roughly normal returns, a close outside $\pm 2\sigma$ is unusual, which
makes it a statistical stretch.

**ADX (Average Directional Index)** measures *trend strength*, not
direction. With $+DM$ and $-DM$ the up- and down-moves:

$$+DI = 100\frac{\text{smoothed } +DM}{ATR}, \quad -DI = 100\frac{\text{smoothed } -DM}{ATR}, \quad DX = 100\frac{|+DI - -DI|}{+DI + -DI}, \quad ADX = \text{Wilder}(DX).$$

ADX above about 20–25 suggests a trend; below 20 suggests a range.

**ATR percentile.** Where today's ATR ranks within the last $N$ values (0 to
1). It answers "is volatility high or low *for this market right now*?"
without a fixed threshold.

**Hurst exponent** (`forex/strategies/_tools.py`). For a price series $x$,
look at how far it travels over a lag $k$:

$$\operatorname{std}(x_{t+k} - x_t) \propto k^{H}.$$

Take logs: $\log \operatorname{std} = H \log k + \text{const}$, so $H$ is
the slope of a straight-line fit across several lags.

* $H = 0.5$: random walk. Distance grows like $\sqrt{k}$.
* $H > 0.5$: persistent. Moves tend to continue, so distance grows faster.
* $H < 0.5$: anti-persistent. Moves tend to reverse.

A steady drift alone does **not** raise $H$, because the differences are
de-meaned; $H$ measures whether moves *follow* moves. The test builds a
series whose steps repeat 70% of the previous step and gets $H > 0.6$.

## 7. The four strategies

`forex/strategies/`

### London/NY overlap breakout (`london_ny_breakout.py`)

1. Record the Asian high $A_H$ and low $A_L$ (00:00–07:00).
2. **Compression test:** today's range $R = A_H - A_L$ must satisfy
   $R \le k \cdot \overline{R}_{10}$, the mean of the last 10 Asian
   ranges ($k = 0.8$). Quiet days tend to be followed by expansion.
3. In the overlap (13:00–17:00), go long on the first close above
   $A_H + 2$ pips, short below $A_L - 2$ pips.
4. Stop at the range midpoint $(A_H + A_L)/2$ (at least 5 pips away);
   target $2R$.
5. Exit anything still open at 20:00 UTC, before the rollover and its
   swap.

### Multi-timeframe trend pullback (`mtf_trend_pullback.py`)

Trend on 4-hour bars, entries on 15-minute bars:

* 4H trend is **up** if close > EMA(50), ADX ≥ 20 and Hurst ≥ 0.5.
* Buy when the 15m close is at or below the lower Bollinger band **or**
  RSI(14) ≤ 40, which is buying weakness inside strength. Short mirror.
* Stop $1.5 \times ATR$; target $2\times$ that distance; exit early if the
  4H trend flips.

### Asian range reversion (`asian_range_reversion.py`)

1. Build a range over the first 3 hours (00:00–03:00).
2. Skip the day if the range is wider than 30 pips: reversion works when
   it is quiet.
3. Until 06:00, if a bar pokes above the range but **closes back inside**
   (a false breakout), sell. Stop 2 pips above the poke, target the
   midpoint. Mirror for the low.
4. Exit at 07:00, the London open, when quiet conditions end.

### Hybrid (`hybrid.py`, built on `core/meta.py`)

A router: each bar it classifies the regime, then decides which strategy
may open a new trade.

| Regime | Condition | Who may enter |
|---|---|---|
| blocked | rollover window, or within 30 min of a listed news time | nobody |
| asian_quiet | Asian hours and ATR percentile ≤ 0.5 | Asian reversion |
| overlap_trend | 13:00–17:00 and ADX ≥ 22 | breakout, then pullback |
| session_trend | other 07:00–21:00 hours and ADX ≥ 22 | pullback |
| none | anything else | nobody |

`MetaStrategy` (shared with the futures hybrid) keeps every sub-strategy
updated on every bar, and lets the one that opened a trade keep managing
it even if the regime changes.

High-impact news (rate decisions, payrolls) can move price tens of pips in
seconds with very wide spreads. That is why the hybrid accepts a list of
news times (`news_events`) and the engine can block entries in
`news_windows`. A calendar feed is not wired in yet; you pass the times.

## 8. Using a higher timeframe without looking ahead

`HTFAggregator` in `forex/strategies/_tools.py`

This is the most common hidden bug in multi-timeframe backtests. At 10:15
the 4-hour bar that started at 08:00 is not finished; its close is not
known yet. If the code uses it, the backtest has seen the future.

The aggregator builds the 4H bar from 15m bars but only **emits** it on
the 15m bar whose close lands on the 4H boundary (12:00). Until then the
strategy keeps using the *previous completed* 4H bar. The test
`test_htf_aggregator_only_emits_completed_bars` checks exactly this.

## 9. Validation: what the numbers mean

`core/metrics.py`, `core/wfo.py`, `core/monte_carlo.py`,
`forex/validation.py`

* **Sharpe** = mean daily return / std of daily returns × √252. Return per
  unit of total volatility.
* **Sortino**: the same, but only downside volatility counts.
* **Max drawdown** = the largest fall from a running peak, in %.
* **Calmar** = CAGR / max drawdown. How much return per unit of pain.
* **Profit factor** = gross wins / gross losses. Above 1 means profitable
  before considering anything else.
* **Expectancy** = average net P&L per trade. **Avg R** = the same in units
  of initial risk: +0.2R means you make 20% of what you risk, on average.
* **Walk-forward**: split history into folds; in each, pick parameters on
  the first 70% and test them on the unseen 30%. Only the unseen parts are
  stitched into the reported result, which estimates how parameter choice
  generalises.
* **Monte Carlo** (see the Milestone 2 fix): reshuffling the trades gives
  the range of drawdowns from luck in ordering; bootstrapping gives the
  probability the strategy loses money. A pass needs p95 drawdown ≤ 20%
  **and** P(loss) ≤ 25%.

## 10. What the synthetic results teach

`python -m quant_lab.forex.validation` runs everything on 120 days of
synthetic EUR/USD (a random walk with session volatility). Random prices
have no edge, so **every strategy should lose roughly its costs**, and they
do:

| | Breakout | MTF Pullback | Asian Reversion | Hybrid |
|---|---|---|---|---|
| Trades | 26 | 8 | 160 | 177 |
| Net PnL | −$5,803 | −$749 | −$24,073 | −$25,371 |
| Spread paid | $802 | $242 | $13,920 | $14,194 |
| MC pass | no | no | no | no |

The lesson is in the Asian column: more than half the loss is spread. With
6-pip stops and a target at the range midpoint, the 1.6-pip spread puts the
break-even win rate near 76% (section 3). On real data with a tighter ECN
spread (say 0.2 pips plus commission) the picture changes completely,
which is why costs must be configured from your actual broker.

These figures say nothing about real-market performance. Run the same
suite on your OANDA candles to find out.

## 11. Known limitations

* Session windows are fixed in UTC and don't move with London/New York
  daylight saving. The rollover and swap timing *does* use New York time.
* Marking to market uses mid prices; the exit spread is booked when the
  trade closes.
* Currency-exposure caps (e.g. long EUR/USD + long GBP/USD + short USD/CHF
  all being short USD) apply across several pairs. The backtester runs one
  pair at a time, so they arrive with the live bot in Milestone 4
  (`ForexRiskLimits.max_currency_exposure` is ready for it).
* There is no economic-calendar feed; news times are passed in manually.
* Stop/limit *entry* orders are valid for one bar only.

## 12. How to review this PR

Budget about an hour. In order:

1. **Run it.** `pip install -e ".[dev]"`, `pytest` (106 tests), then
   `python -m quant_lab.forex.validation`. You should see the table in
   section 10.
2. **The shared engine change** (`core/engine.py`). The diff adds `Quote`,
   `quote()` and `half_spread()`. Check that every exit uses
   `quote(model, -pos.side, bar)` (the *opposite* side from the position)
   and every entry uses `quote(model, side, bar)`. Futures has neither
   method, so it falls back to mid; its tests must still pass unchanged.
3. **The forex model** (`forex/engine.py`). Check the sign in `quote_bar`
   (+1 is ask = mid + half), the margin cap in `size`, and that `carry`
   counts Wednesday as 3 nights. `tests/forex/test_engine.py` has a hand
   calculation for each: change a number in the code and watch the right
   test fail.
4. **One strategy end to end.** Read `london_ny_breakout.py` and ask, line
   by line: is every value it uses known at this bar's close? (The Asian
   range is finished by 07:00, entries start at 13:00, so yes.)
5. **The look-ahead trap** in `HTFAggregator.update` (section 8). Convince
   yourself a 4H bar cannot be used before it closes.
6. **The router refactor** (`core/meta.py`). The futures hybrid now uses
   it too; its routing rules should be unchanged.
7. **Things to question in your review comments.** Is a 3x rollover spread
   right for OANDA? Should the breakout's 20:00 exit move with daylight
   saving? Should the MTF pullback require *both* RSI and the band instead
   of either? These are design choices, not facts.

To try it on real data: download OANDA candles with `price=BA`, save the
JSON, then:

```python
import json
from quant_lab.core.data import bars_from_dataframe
from quant_lab.forex.config import get_pair
from quant_lab.forex.data import candles_from_oanda
from quant_lab.forex.validation import validate

df = candles_from_oanda(json.load(open("eur_usd_m15.json")))
bars = list(bars_from_dataframe(df, symbol="EUR_USD"))
report = validate(bars, get_pair("EUR_USD"))
print(report.tear_sheets.round(2))
print(report.robustness.round(2))
```
