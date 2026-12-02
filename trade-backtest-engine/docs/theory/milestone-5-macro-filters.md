# Milestone 5a: macro and event filters for forex

The strategy lab showed that none of the price-only forex strategies has a
real edge once you correct for trying many settings. This milestone asks a
different question: **can information from outside the price chart make them
better?** Four kinds of information are tested: the economic calendar,
interest-rate differentials, speculator positioning (COT) and the US dollar
trend (DXY). Each becomes a *filter* that can veto a trade.

The headline lesson is not about any one filter. It is about **how to test a
filter honestly**, because a filter that only removes trades will almost
always make a losing strategy look better, even when it knows nothing.

Results are in section 10 and in `reports/macro_filters.html`.

---

## 1. What was built

```powershell
cd trade-backtest-engine
python fetch_macro_data.py     # calendar + COT into data/macro (about 1 minute)
python macro_lab.py            # every strategy x every filter, writes reports/macro_filters.html
python macro_lab.py --only donchian,carry   # a subset
```

| File | Role |
|---|---|
| `src/quant_lab/forex/macro/pit.py` | `PointInTime`: a series indexed by *when each value became known*. The building block that prevents look-ahead. |
| `src/quant_lab/forex/macro/calendar.py` | `Event`, `EventCalendar`: scheduled releases in UTC, fast "is news near this time?" check, CSV in/out. |
| `src/quant_lab/forex/macro/rates.py` | `RateBook`: the strategy lab's BIS policy rates as a point-in-time lookup; `differential(pair, t)`. |
| `src/quant_lab/forex/macro/cot.py` | `CotBook`: CFTC positioning of leveraged funds, turned into a 0-1 crowding index. |
| `src/quant_lab/forex/macro/dxy.py` | The dollar index rebuilt from the OANDA candles, and its trend. |
| `src/quant_lab/forex/macro/filters.py` | The four filters, `RandomFilter` (the control), `MacroFiltered` (strategy wrapper), `mask_weights` (portfolio version). |
| `src/quant_lab/forex/macro/sources.py` | Downloaders and parsers for ALFRED, federalreserve.gov and the CFTC API. |
| `fetch_macro_data.py` | Downloads the calendar and COT data. No API keys. |
| `macro_lab.py` | The experiment: same settings grid with and without each filter, walk-forward, deflated Sharpe, PBO, random control, bootstrap p-values. |
| `tests/forex/test_macro.py` | 22 tests, most of them about *when* data becomes visible. |

Nothing in the live bots changed. The filters can be added to a live bot later
by wrapping its strategy in `MacroFiltered`, but only if a filter earns it.

---

## 2. The one rule: point-in-time data

A backtest at time *t* may only use information that was **public at *t***.
Price data makes this easy (a bar is known when it closes). Macro data is
treacherous, because it carries a date that is *not* the date you could have
known it:

| Data | Date on the record | Actually public | Gap |
|---|---|---|---|
| COT report | Tuesday (positions as of) | Friday 15:30 New York | 3 days |
| Monthly policy rate | the month it applies to | the month is over | up to a month |
| US jobs report for June | June | first Friday of July | ~5 weeks |
| A dollar index close | the day | that close | none |

If you join macro data to prices **by its own date**, the backtest trades on
Tuesday with Friday's information. That is look-ahead bias, and it is the
most common way macro backtests lie.

### The fix: index by publication time

`PointInTime` stores every value with its `available_at` time and answers
`asof(t)` = "the latest value with `available_at <= t`":

$$
x^{\text{known}}(t) = x_{k^*},\qquad k^* = \max\{k : \text{available\_at}_k \le t\}
$$

Worked example (from `test_point_in_time_never_returns_unpublished_values`):
values 1.0 published 2 Jan, 2.0 published 5 Jan.

| Asked at | Returns | Why |
|---|---|---|
| 1 Jan | None | nothing published yet |
| 2 Jan 00:00 | 1.0 | published at exactly that moment |
| 4 Jan 23:59 | 1.0 | 2.0 is not out yet |
| 5 Jan | 2.0 | |

### How each source is stamped (all err *late*)

* **COT**: report date (Tuesday) **+ 7 days**, i.e. the next Tuesday. The real
  release is Friday, but holidays push it to Monday, so a week is safe and
  costs nothing for a weekly signal. During the US government shutdowns
  (Oct 2013, Dec 2018 to Jan 2019, Oct to Nov 2025) the CFTC stopped
  publishing and released the backlog weeks later; reports from those windows
  are only usable from the date the backlog was cleared (`SHUTDOWN_DELAYS` in
  `cot.py`). Without that, the backtest would "know" positioning during the
  shutdown that nobody had.
* **Rates**: BIS monthly policy rates, usable from the first day of the next
  month (the strategy lab's rule; `momentum.policy_rates`).
* **Calendar**: an event is a *scheduled* time, published weeks ahead, so
  knowing it in advance is legitimate. Two traps avoided:
  * **Unscheduled events are excluded.** The Fed's emergency cuts of 3 and 15
    March 2020 were not on any calendar. A backtest that "avoided" them would be
    using hindsight. The FOMC parser skips meetings marked unscheduled.
  * **Release dates are real, not rules.** "Jobs report = first Friday" is
    wrong several times a year. ALFRED (FRED's archive of past data versions)
    creates a new *vintage* of a series every time it is published, so the
    vintage dates of `PAYEMS` are exactly the jobs-report release dates.
* **DXY**: built from our own candles, so it is known exactly when the prices
  are. No lag needed.

### A test that catches look-ahead

`test_cot_index_uses_only_the_past` appends two extreme future values and
checks that every earlier index value is unchanged. If any rolling
calculation peeked forward (for example a percentile over the *whole* sample),
the earlier values would move and the test would fail. This "append the
future, nothing in the past may change" test works for any indicator.

---

## 3. The economic calendar and event risk

Around a big release (US jobs, CPI, an FOMC decision) three things happen:
liquidity providers pull quotes so **spreads widen** (often 3-10x for a
minute or two), **price gaps** past stops so fills are worse than the stop,
and **direction becomes a coin flip** driven by the surprise in the number.
A strategy whose edge comes from slow trends or calm ranges gets nothing from
that coin flip and pays the costs.

The `EventFilter` blocks new entries from `before` minutes ahead of an event
until `after` minutes past it, for events in either currency of the pair:

$$
\text{blocked}(t) \iff \exists\, e:\ t - \text{after} \le e \le t + \text{before}
$$

The "flatten" variant also closes open trades when an event is due within one
bar.

**Times and daylight saving.** US releases are set in New York time: 08:30
for jobs, CPI, retail sales, GDP; 14:00 for the FOMC statement. In UTC that
is 13:30 in winter and 12:30 in summer (the US changes clocks on different
weekends from the UK, so for a few weeks a year the gap to London is 4 hours,
not 5). `et_to_utc` converts with the real time-zone rules; never hard-code
"13:30 UTC".

**Speed.** The check runs on every bar of every backtest (millions of calls),
so events are kept as sorted integer timestamps per currency and found by
binary search (`np.searchsorted`): O(log n) instead of scanning the list.

**Gap in coverage.** Only US events are in the calendar so far. ECB, BoE, BoJ
and others need a source the cloud can reach; `EventCalendar.from_csv`
accepts any list with UTC times, so they can be added from a broker export.

---

## 4. Carry and the rate differential

If you hold a currency you earn its interest rate; if you are short one you
pay it. A long position in pair BASE/QUOTE therefore earns roughly

$$
\text{carry per year} \approx r_{\text{base}} - r_{\text{quote}} \quad(\text{percentage points of notional})
$$

minus the broker's markup, and a short earns the negative of that.

**Worked example.** USD 5.00%, JPY 0.10%. Long 100,000 USD/JPY:
differential 4.90%, so about 100,000 x 4.90% / 365 = **$13.42 a night**,
roughly $4,900 a year. Short the same position: you *pay* about that, plus the
markup.

**Why it might matter for other strategies.** Theory (uncovered interest
parity) says the high-rate currency should fall by the rate gap, cancelling
the carry. In practice it doesn't, on average: that failure is the "forward
premium puzzle" and the reason the carry trade earns money most years. The
catch is that it loses suddenly in panics (2008, August 2015, March 2020),
when everyone unwinds at once.

The `CarryFilter` says: *don't open a trade that pays interest.* For a trend
follower holding for weeks, paying 4-5% a year is a real drag, so this is a
plausible improvement.

---

## 5. The dollar index (DXY)

The ICE dollar index is a weighted **geometric** average of six exchange
rates:

$$
\text{DXY} = 50.14348112 \times \text{EURUSD}^{-0.576} \times \text{USDJPY}^{0.136} \times \text{GBPUSD}^{-0.119} \times \text{USDCAD}^{0.091} \times \text{USDSEK}^{0.042} \times \text{USDCHF}^{0.036}
$$

The exponents are the weights (the euro is 57.6%). They are negative for
EUR/USD and GBP/USD because those pairs are quoted *per euro / per pound*: when
EUR/USD rises the dollar has fallen. Taking logs turns it into a weighted sum,
which is how `dxy_from_closes` computes it.

Worked example (from the test): EURUSD 1.10, USDJPY 150, GBPUSD 1.27,
USDCAD 1.36, USDSEK 10.5, USDCHF 0.88 gives DXY = **about 103.0**.

We have no USD/SEK candles, so that 4.2% term is dropped. The level is then
off by a factor of USDSEK^0.042 (roughly 1.10), but that factor barely moves
from day to day, so the *trend* (above or below a moving average) is nearly
identical.

**The filter.** Every dollar pair is partly a bet on the dollar. If the
dollar index is above its 100-day average (dollar up-trend), the
`DxyTrendFilter` only allows trades that are long the dollar (short EUR/USD,
long USD/JPY, ...). Pairs without USD (EUR/JPY) are never blocked.

---

## 6. COT positioning

The CFTC's *Traders in Financial Futures* report splits the open positions in
each CME currency future into dealers, asset managers, **leveraged funds**
(hedge funds, CTAs) and others. Leveraged funds are the fast speculative
money. Net positioning as a share of open interest:

$$
\text{net}_t = \frac{\text{long}_t - \text{short}_t}{\text{OI}_t}
$$

Levels are not comparable across currencies or decades, so the **COT index**
ranks this week's value against the last *L* weeks (here 156, three years):

$$
\text{COT}_t = \frac{\#\{s \in [t-L+1, t-1] : \text{net}_s < \text{net}_t\} + \tfrac12 \#\{\text{ties}\}}{L - 1}
$$

0 means "more short than at any time in three years", 1 means "more long".

Worked example: the last five weeks of net were 10%, 12%, 15%, 11%, and this
week is 14%. Of the four earlier weeks, three are lower (10, 12, 11), one
higher: index = 3/4 = **0.75**.

**The filter (contrarian).** When speculators are already extremely long a
currency, the people who want to buy it have mostly bought; the risk is a
crowded exit. `CotFilter(extreme=0.85)` blocks buying a currency whose index
is at or above 0.85 and selling one at or below 0.15. A trade's exposures come
from the pair: long EUR/JPY is long EUR *and* short JPY, so both are checked.

---

## 7. Filters can't create an edge

A filter only ever **removes** trades. If a strategy's trades have average
profit $\mu$, the filtered strategy's average is

$$
\mu_{\text{filtered}} = E[\text{profit} \mid \text{filter allows}]
$$

That is better than $\mu$ only if the allowed trades are better than average:
the filter must *know something*. But there is a second, purely mechanical
effect. Suppose trades are independent with mean $\mu$ and standard deviation
$\sigma$, and you keep a random fraction $f$ of them. Over a year with $N$
trades:

$$
\text{Sharpe} \propto \frac{fN\mu}{\sqrt{fN}\,\sigma} = \sqrt{f}\cdot\frac{\sqrt N\,\mu}{\sigma}
$$

Keeping fewer trades shrinks the Sharpe ratio **towards zero by a factor
$\sqrt f$**, whatever its sign. For a *losing* strategy that looks like an
improvement.

Worked example: a strategy with Sharpe -0.60. A filter that knows nothing and
keeps a random 25% of trades gives about $\sqrt{0.25}\times(-0.60) = -0.30$:
"+0.30 Sharpe improvement" from pure ignorance. Most of the strategies here
have *negative* median Sharpe, so this trap is everywhere.

Costs work the same way: fewer trades means fewer spreads paid. A filter that
halves trading halves costs, which helps any cost-dominated strategy without
any insight.

---

## 8. The control experiment: a random filter

The fix is the oldest idea in experimental science: compare against a
**placebo**. `RandomFilter(p)` blocks a random share *p* of entries. If the
real filter is no better than a random one that removes **the same number of
trades**, its "improvement" is the mechanical effect from section 7.

Two details matter:

1. **Match trades, not signals.** Strategies re-signal: a Donchian breakout
   blocked on one bar often fires again on the next, and a random veto then
   lets it through. So blocking 50% of *signals* may remove only 10% of
   *trades*. `matched_control` adjusts *p* (twice, by the ratio of wanted to
   achieved trade reduction) until the random filter removes about as many
   trades as the real one.
2. **Persistence.** Carry, DXY and COT are regimes that last weeks. The
   random control for them makes one decision per (pair, side, 21-day block),
   so it also blocks in runs. For the hour-long event filter, every signal gets
   its own coin flip.

Three random seeds are averaged so the control itself isn't noisy.

### Paired comparison and the bootstrap p-value

Each setting is compared with *itself* under the random filter, so whatever
luck that setting has cancels out. The daily return difference, averaged
over settings, is $d_t$. Is its mean really above zero?

Daily returns are not independent (volatility clusters, positions last
days), so a plain t-test overstates confidence. The **block bootstrap**
resamples the series in blocks of 20 consecutive days, keeping that
dependence, 2,000 times, after centring $d$ on zero (the "filter does
nothing" world):

$$
p = \Pr\big(\bar d^{*} \ge \bar d_{\text{observed}}\big)
$$

$p = 0.01$: a difference this large turns up in 1% of no-effect worlds.

### Multiple testing

This report runs 6 filters on 3 strategies and 4 on 3 portfolios: **30 tests**. At $p<0.05$
you expect $30\times0.05 = 1.5$ "significant" results by luck alone. Two
defences:

* **Bonferroni**: demand $p < 0.05/30 \approx 0.0017$ for a single claim.
  Very strict, but simple.
* **Consistency**: a real effect should show up in more than one strategy and
  in most settings ("settings better than random" near 100%), not in one corner.

### Filter as a choice (the pooled family)

Finally all settings *and* all filters go into one big family, and walk-forward
picks the best combination on past data only. Deflated Sharpe is charged for
every combination (e.g. 8 settings x 7 variants = 56 trials). This answers the
practical question: "if I let my research process choose filters, does the
unseen-data result improve?"

---

## 9. Pitfalls checklist

* Joining macro data on its own date instead of its publication time.
* Including unscheduled events in a "news filter".
* Using today's revised data instead of the first-released number (ALFRED
  exists because data gets revised; we only use *dates* here, so revisions
  don't matter, but any filter on the *values* would need first-release data).
* Hard-coding release times in UTC (daylight saving moves them).
* Judging a filter against "no filter" instead of against a random filter that
  removes as many trades.
* Tuning the filter's own knobs (window length, threshold) on the same data
  and then reporting the best. Here every filter has one fixed, pre-registered
  setting chosen before looking at results.
* Forgetting that every extra filter tested is another trial for deflated
  Sharpe.

---

## 10. Results

Data: OANDA candles to 2 Dec 2026 (about 10 years of H4 and H1 for the seven
majors, 2 years of 15-minute EUR/USD); 966 scheduled US events; COT from
2007; BIS rates from 2014. Full tables in `reports/macro_filters.html`.

**Walk-forward Sharpe (unseen data) and the filter's gain over a random
filter that removes as many trades.** "p" is the block-bootstrap p-value of
that gain.

| Strategy | No filter | News blackout | Carry | DXY trend | COT | All four | Best gain vs random |
|---|---|---|---|---|---|---|---|
| Donchian trend (4H, 7 pairs) | 0.19 | -0.10 | 0.33 | 0.43 | 0.12 | **0.66** | carry +0.50 (p 0.006); all four +0.57 (p 0.016) |
| Range reversion (1H, 7 pairs) | -2.20 | -2.00 | -1.48 | -0.86 | -1.96 | -0.95 | carry +0.87 (p 0.045) |
| Hybrid, live bot (15m, EUR/USD) | -3.39 | -2.97 | -1.54 | -2.92 | -2.43 | -0.87 | none significant |
| Time-series momentum (daily) | -0.48 | n/a | -0.17 | -0.66 | -0.64 | -0.48 | carry +0.53 (p 0.017) |
| Cross-currency momentum (daily) | -0.47 | n/a | -0.49 | -0.64 | -0.42 | -0.42 | carry +0.60 (p 0.028) |
| Carry trade (daily) | -0.27 | n/a | 0.05 | -0.74 | 0.14 | -0.42 | none significant |

What this says:

1. **The news blackout does nothing useful.** It blocks 2-10% of entries and
   no strategy improves (p 0.2 to 0.9). Hourly-or-slower strategies rarely open
   right on a release, and when they do, the outcome isn't worse than average.
   Flattening before events helped Donchian slightly (+0.15, p 0.02), but it
   also *adds* trades, and one borderline result out of 30 is what luck
   produces.
2. **"Don't pay carry" is the one consistent signal.** It beat the random
   control in four of five strategies it could affect, with 100% of settings
   improving each time. One test at p < 0.05 means little; the same filter
   passing in four different strategies is much harder to explain by luck. It
   fits the theory in section 4: trading against the interest-rate gap means
   paying a steady cost and betting against the forward-premium effect.
   **Caveat:** in the event-driven backtests part of the gain is avoiding the
   *modelled* swap charges, which come from one 2026 table applied to the
   whole history. With swaps switched off (`--no-swaps`), Donchian's carry gain
   falls to +0.28 (p 0.10) and its walk-forward Sharpe to -0.02. In the
   momentum portfolios carry is booked from the point-in-time BIS rates, so the
   gain there is on consistent terms.
3. **DXY trend and COT crowding add nothing reliable.** DXY looks good on
   Donchian (0.43) but no better than random (p 0.13). COT is a coin flip
   everywhere.
4. **Nothing became tradeable.** The best combination is Donchian with all
   four filters: walk-forward Sharpe 0.66. But it trades about 70 times a
   year across 7 pairs, its median setting is only 0.04, and when walk-forward
   has to *choose* the filter as well as the settings (56 combinations) the
   deflated Sharpe is 0.10, far from the 0.95 that would rule out luck. Graded
   "Promising", not "Credible". Without the swap model the same combination
   still shows 0.63 but its gain over random is p 0.07.
5. **Every losing strategy "improved" with every heavy filter**, often by
   +0.5 to +1.2 Sharpe against no filter. Almost all of that matched the random
   control: it is the $\sqrt f$ effect from section 7. Without the control,
   this report would have declared most filters a success.

**Bottom line.** Macro filters don't rescue strategies that have no edge. The
idea worth keeping is *don't fight the carry*: as a filter on Donchian (or as
the carry trade itself, which the strategy lab tests) it is the only
information here that consistently picked better trades. A sensible next step
is a forward (paper) test of Donchian with the carry filter, and adding real
historical swap rates so the event-driven backtests stop relying on one
table.

---

## 11. Self-check questions

1. A COT report is dated Tuesday 7 May. On which day would this code first let
   a strategy use it, and why not Friday 10 May?
2. Why does the FOMC parser skip the meeting of 15 March 2020?
3. US CPI is released at 08:30 New York time. What time is that in UTC on
   15 January and on 15 July?
4. A strategy has Sharpe -0.8. A filter keeps a random 36% of its trades.
   Roughly what Sharpe do you expect, and what does that tell you about
   reading "+0.3 Sharpe" in a report?
5. Why is the random control matched on trades rather than on signals?
6. Thirty filter tests, three with $p<0.05$. How excited should you be?
7. Long EUR/JPY when the EUR COT index is 0.9 and the JPY index is 0.5: does
   `CotFilter(0.85)` allow it?
8. The DXY rebuilt without USD/SEK is about 10% off ICE's level. Why does
   that not matter for the trend filter?

(Answers: 1. Tuesday 14 May, a week later, because releases slip to Monday
after holidays and a week is safe for weekly data. 2. It was unscheduled:
nobody could have known it in advance. 3. 13:30 UTC in January, 12:30 UTC in
July. 4. About $\sqrt{0.36}\times(-0.8)\approx-0.48$; a filter that knows
nothing "improves" a losing strategy. 5. Strategies re-signal, so blocked
signals often trade a bar later; matching signals would remove far fewer
trades than the real filter. 6. Not very: about 1.5 are expected by luck; look
for p below ~0.0017 or the same filter helping across strategies. 7. No: it is
long EUR and EUR is at 0.9 >= 0.85. 8. The missing factor USDSEK^0.042 moves
very little from day to day, so the index's direction relative to its
moving average is almost unchanged.)

---

## 12. How to review this PR

Follow the four passes in chapter 0. What to hand-check here:

1. **Look-ahead, first and always.** Read `pit.py` (50 lines) and confirm
   `asof` uses `side="right"` on publication times. Then check every place a
   `PointInTime` is built: `cot.py` (`report_available_at`, +7 days and
   shutdowns), `rates.py` (BIS index is already the next month),
   `dxy.py` (index = daily close time from `daily_panel`).
2. **Fill timing.** In `filters.py`, `MacroFiltered.on_bar` asks the filters
   about `bar.ts`. The engine fills at the next bar's open, which is this bar's
   close time, so that is the moment the trade would be opened. Convince
   yourself this is neither early nor late.
3. **Exits are never blocked.** `MacroFiltered` only touches entry signals
   (and adds an exit for "flatten"). A filter must never keep you in a trade.
   `test_wrapper_vetoes_entries_but_never_exits` covers it.
4. **Calendar spot-check.** Open `data/macro/calendar.csv` after running the
   fetch, pick three dates you remember (a jobs report, a CPI day, an FOMC day)
   and check date and UTC time.
5. **The control.** In `macro_lab.py`, read `matched_control` and the
   `trades/yr ... vs control ...` lines it prints: the control's trade count
   should be close to the filter's.
6. **Run the tests:** `python -m pytest tests/forex/test_macro.py -q`.
7. **Read the report's verdicts** and compare with section 10.

Questions worth asking in review: is the 60-minute window sensible for
4-hour bars? Should the event filter cover non-US events before it is judged?
Is a 3-year COT window too long for a filter?
