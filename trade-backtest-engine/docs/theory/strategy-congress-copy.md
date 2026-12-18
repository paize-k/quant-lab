# Strategy test: copying Congress members' disclosed stock trades

**Verdict: no edge for a copier (lab grade Weak, one year of data only).** If
you copied every stock purchase a member of Congress disclosed in 2026, the
day after it was filed, and held it 21 trading days, you trailed the S&P 500
by 0.10% a copy. Only 47% of copies beat it. Random stocks bought on the same
dates did as well (+0.00%). The best of 24 variations looked good in hindsight
(Sharpe 1.45), but walk-forward it fell to 0.38. PBO was 0.85, which means the
"best" setting is very likely luck.

Code: `src/quant_lab/research/congress.py`, `congress_lab.py`,
`tests/core/test_congress.py` (4 tests). Data on Praise's PC (scratch clone
only): `data/congress/` holds capitolstockwatch.com's free CSV (CC BY 4.0) and
Yahoo daily prices fetched with `data/congress/fetch_prices.py`. Runtime: 81
seconds.

---

## 1. The idea

Alex Carter's TikTok ("Claude becomes an AI trader", Dec 2026) is mostly an
ad. Claude is asked to "watch a specific investor's disclosed trades and check
for new ones throughout the day", and then mirrors them on an $80k paper
account. The dataset on screen is "Congress Trading". The testable claim:
**copying politicians' disclosed trades beats the market.**

The catch is the law. Under the STOCK Act (2012), members must report a
trade within 45 days. A copier can only act once the filing appears. In this
data the median delay was 26 days and the mean 80 days, because some filings
are very late.

## 2. The rules as equations

For each disclosed stock purchase or sale with a ticker:

```
entry   = open of the first trading day after the filing date
exit    = close h trading days later            (h = 5, 21, 63)
excess  = side × (stock return − SPY return over the same days) − 0.1%
side    = +1 for a purchase, −1 for a sale (short it against SPY)
```

The **daily book** holds every open copy in equal weight, and each day it
earns the average of side × (stock − SPY). The Sharpe, walk-forward, deflated
Sharpe and PBO are all computed on this series.

The grid has 24 settings: hold 5/21/63 days × purchases only or purchases and
sales × four filters (all trades, reported amount ≥ $15,001, filed within 14
days, or "follow the best", meaning members whose earlier copies, already
closed, averaged a positive excess).

## 3. Worked example

A member buys NVDA on 3 March and files on 1 April. The copier buys at the
open on 2 April, at $180, and sells at the close 21 trading days later, at
$189: a 5.0% gain. SPY gained 3.0% over the same days, so the excess is
5.0 − 3.0 − 0.1 = +1.9%. If the member had *sold* NVDA, the copy would be
short NVDA against SPY, and the excess would be −2.1%.

## 4. Results (filings 2 Jan to 10 Dec 2026, 97 members, 3,482 copies)

| | Result |
|---|---|
| Video's version (copy every purchase, hold 21 days) | 1,568 copies, −0.10% excess per copy, 47% beat SPY |
| Same dates, random stocks (200 seeds) | +0.00%; the copies beat 39% of them |
| Member's own timing (day after the trade, not copyable) | −0.51% |
| Grid of 24 settings | WF Sharpe 0.38, DSR 0.45, PBO 0.85, lab grade Weak |
| Settings with a positive average excess | 7 of 24 |
| Walk-forward picks | always "filed within 14 days"; House only (no Senate trades pass it) |
| Best setting (hold 21, buys and sales, filed ≤ 14 days) | +0.12% a copy, beat 88% of random stocks, t = 0.29 |

Two things stand out:

* **Even the members' own timing didn't beat the market this year** (−0.51%).
  So there was nothing to copy, with or without the delay.
* **Fast filers are the only hint.** Every walk-forward window picked "filed
  within 14 days". That makes sense, because a fresher trade means less of
  any information has already leaked into the price. But it's +0.1% to +0.6% a
  copy, with t below 1 on one year. That isn't evidence.

The table of individual members (for example 80 Ro Khanna buys at +2.3%, and
138 April McClain Delaney buys at −2.7%) is in-sample and luck-dominated.
Picking the "best politician" each time from their earlier trades
("follow the best") lost money on 4 of 6 settings.

## 5. What longer studies say

One year is too short to settle this, so here is the published evidence:

* Senators' trades after the STOCK Act showed **no skill**: their purchases
  did not beat the market ([NBER w26975, Belmont et al.](https://www.nber.org/papers/w26975.pdf);
  [Cato summary](https://www.cato.org/research-briefs-economic-policy/relief-rally-senators-feckless-rest-us-stock-picking)).
* Some work finds that **congressional leaders** (committee chairs, party
  leaders) do outperform after they gain power
  ([summary, ACSH 2026](https://www.acsh.org/news/2026/01/09/congressional-stock-portfolio-how-congressional-leaders-outperform-market-49907)).
  That edge is in a handful of people and has mostly been studied at the
  trade date, not the filing date a copier gets.
* Copy-trading studies that act on the disclosure date find the returns
  mostly disappear after the delay
  ([Gothenburg thesis](https://gupea.ub.gu.se/items/0e1aeba3-3354-493e-b192-bee7df3c107c);
  [QuantConnect: following senators' purchases](https://www.quantconnect.com/research/21469/following-the-stock-purchases-of-senators/)).

## 6. Why it doesn't work for a copier

* **The delay.** Whatever the member knew is weeks old by the time it's
  public, and copy-trading apps and ETFs act on it within minutes.
* **Most trades aren't information.** Most are portfolio rebalancing by money
  managers, often by a spouse or a trust.
* **Prop account fit.** Alpha Direct offers indices, FX and gold CFDs, not
  single US stocks, so this couldn't be traded there anyway.

## 7. Self-check questions

1. Why compare with random stocks on the *same dates*, not just with SPY?
   (2026 had times when the average stock beat or trailed SPY. Same-date
   random picks remove that.)
2. Why is "best member last year" a weak filter with ~20 trades each? (A
   20-trade average of ±8% swings has ±1.8% of noise. That's bigger than the
   edges in question.)
3. What would make this worth revisiting? (Several years of filing-date data
   in which fast filers or leaders beat same-date random stocks each year.)

## How to review this PR

1. `src/quant_lab/research/congress.py`: check that `events` enters strictly
   after the filing date (`searchsorted(..., side="right")`), that sales are
   negated, that `follow_best` only counts copies that closed before the new
   filing, and that `daily_excess` compounds to the single-copy excess (there's
   a test for this).
2. `tests/core/test_congress.py`: the entry day, sale sign, member timing,
   follow-the-best look-ahead, and that the daily book matches a single copy.
3. `congress_lab.py`: the grid, the random-ticker and own-timing baselines,
   and the House/Senate split.
4. Run it: `python -m pytest -q tests/core/test_congress.py`, then
   `python congress_lab.py` with the two files in `data/congress/`.
