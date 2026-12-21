"""Quant Lab bot dashboard (Streamlit).

Start it with ``python run_dashboard.py`` (from ``trade-backtest-engine/``);
it opens http://localhost:8501 in your browser. Five tabs:

* **Overview**  one phone-sized card per bot across every state database,
  plus the memecoin collector's health. The first thing to check.
* **Monitor**  state, positions, P&L, bars and signals, orders, rejections and
  the event log of every bot in a state database. Refreshes itself.
* **Control**  start a forex or futures bot, stop it, read its log, and the
  kill switch.
* **Strategy search**  every strategy idea tested or queued, from
  ``docs/strategy_search.json`` (written by ``log_strategy.py``).
* **Reports**  the HTML backtest reports in ``reports/``.

Streamlit re-runs this file top to bottom on every click; functions marked
``@st.fragment(run_every=...)`` re-run on their own timer, which is how the
monitor stays live without reloading the page.

``python run_dashboard.py --phone`` runs a second copy in *read-only* mode
(``QL_DASHBOARD_READONLY=1``) for viewing on a phone through Tailscale: no
Control tab, no clean-up or repair buttons, and a password
(``QL_DASHBOARD_PASSWORD``) before anything is shown. See
docs/theory/phone-dashboard.md.
"""

from __future__ import annotations

import os
from html import escape
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from quant_lab.dashboard import auth as A
from quant_lab.dashboard import data as D
from quant_lab.dashboard import memecoin as MC
from quant_lab.dashboard import unrealised as U
from quant_lab.dashboard import theme as T
from quant_lab.core.live.repair import describe as describe_repair, repair as repair_db
from quant_lab.research import lab_progress as LP
from quant_lab.research import search_log as SL
from quant_lab.dashboard.processes import (
    FOREX_DBS, FOREX_STRATEGIES, FUTURES_BROKERS, FUTURES_DBS, FUTURES_STRATEGIES, FUTURES_SYMBOLS, GRANULARITIES,
    STRATEGY_GRANULARITY, STRATEGY_PAIRS, BotManager, CommandError, forex_command, forex_default_db,
    futures_command, pretty_log,
)

WORKDIR = Path(os.environ.get("QL_DASHBOARD_DIR") or Path(__file__).resolve().parents[3]).resolve()
READ_ONLY = os.environ.get("QL_DASHBOARD_READONLY") == "1"
PASSWORD = os.environ.get("QL_DASHBOARD_PASSWORD") or None

st.set_page_config(page_title="Quant Lab bots", page_icon="📈", layout="wide",
                   initial_sidebar_state="collapsed" if READ_ONLY else "auto")
P = T.palette(getattr(getattr(st.context, "theme", None), "type", None))
st.html(T.css(P))


def require_password() -> None:
    """Stop the page here until the right password (or remember key) is given.
    Only active when a password is configured; the --phone launcher refuses
    to start without one."""
    if not PASSWORD or st.session_state.get("authed"):
        return
    if A.key_ok(st.query_params.get("key"), PASSWORD):
        st.session_state["authed"] = True
        return
    html('<div class="ql-eyebrow">Quant Lab</div><div class="ql-title">Bot dashboard</div>')
    with st.form("login"):
        given = st.text_input("Password", type="password")
        go = st.form_submit_button("Open", type="primary")
    if go:
        if A.password_ok(given, PASSWORD):
            st.session_state["authed"] = True
            st.query_params["key"] = A.remember_key(PASSWORD)
            st.rerun()
        import time
        time.sleep(1.5)                     # slows down guessing
        st.error("Wrong password.")
    st.stop()


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


require_password()


@st.cache_resource
def manager() -> BotManager:
    return BotManager(WORKDIR)


# ================================================================ helpers
def local(ts, tz: str):
    if ts is None or (isinstance(ts, float) and pd.isna(ts)):
        return "-"
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return t.tz_convert(tz).strftime("%d %b %H:%M:%S")


def ago(ts) -> str:
    if ts is None:
        return "never"
    s = (datetime.now(timezone.utc) - ts).total_seconds()
    if s < 90:
        return f"{s:.0f}s ago"
    if s < 5400:
        return f"{s / 60:.0f} min ago"
    if s < 172800:
        return f"{s / 3600:.1f} h ago"
    return f"{s / 86400:.0f} days ago"


def money(x, sign: bool = False) -> str:
    if x is None:
        return "–"
    return f"{x:+,.2f}" if sign and abs(x) >= 0.005 else f"{x:,.2f}"


def section(title: str, note: str = "") -> None:
    n = f'<span class="ql-note" style="margin-left:8px">{note}</span>' if note else ""
    html(f'<div class="ql-section">{title}{n}</div>')


# Table columns: friendly names and number formats (Tabler tables: quiet headers, aligned numbers).
COLS = {
    "symbol": st.column_config.TextColumn("Symbol"), "side": st.column_config.TextColumn("Side"),
    "status": st.column_config.TextColumn("Status"), "type": st.column_config.TextColumn("Type"),
    "entry": st.column_config.NumberColumn("Limit", format="%.5f"),
    "fill": st.column_config.NumberColumn("Fill", format="%.5f"),
    "stop": st.column_config.NumberColumn("Stop", format="%.5f"),
    "targets": st.column_config.TextColumn("Targets"),
    "qty": st.column_config.NumberColumn("Size", format="%,.0f"),
    "open_qty": st.column_config.NumberColumn("Open size", format="%,.0f"),
    "risk": st.column_config.NumberColumn("Risk", format="%,.2f"),
    "tag": st.column_config.TextColumn("Setup"), "created": st.column_config.TextColumn("Sent"),
    "updated": st.column_config.TextColumn("Updated"), "source": st.column_config.TextColumn("Source"),
    "client_id": st.column_config.TextColumn("Order id"),
    "entry_price": st.column_config.NumberColumn("Entry", format="%.5f"),
    "exit_price": st.column_config.NumberColumn("Exit", format="%.5f"),
    "gross_pnl": st.column_config.NumberColumn("Gross", format="%,.2f"),
    "fees": st.column_config.NumberColumn("Fees", format="%,.2f"),
    "net_pnl": st.column_config.NumberColumn("Net P&L", format="%+,.2f"),
    "exit_reason": st.column_config.TextColumn("Exit"), "closed": st.column_config.TextColumn("Closed"),
    "ts": st.column_config.TextColumn("Time"), "level": st.column_config.TextColumn("Level"),
    "kind": st.column_config.TextColumn("Event"), "details": st.column_config.TextColumn("Details", width="large"),
    "bar_ts": st.column_config.TextColumn("Bar"), "close": st.column_config.NumberColumn("Close", format="%.5f"),
    "signal": st.column_config.TextColumn("Signal"), "state": st.column_config.TextColumn("Bot state"),
    "regime": st.column_config.TextColumn("Regime"), "reason": st.column_config.TextColumn("Reason", width="medium"),
    "family": st.column_config.TextColumn("Filter"),
    "open_pnl": st.column_config.NumberColumn("Open P&L", format="%+,.2f",
                                              help="Unrealised: what the trade would make if closed now"),
    "pnl_source": st.column_config.TextColumn("P&L from"),
}


def table(df: pd.DataFrame, cols, height=None) -> None:
    st.dataframe(with_local_times(df[[c for c in cols if c in df]], TZ), hide_index=True, width="stretch",
                 column_config=COLS, height=height or "auto")


def with_local_times(df: pd.DataFrame, tz: str, cols=("ts", "closed", "bar_ts")) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df and pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].dt.tz_convert(tz).dt.strftime("%d %b %H:%M:%S")
    for c in ("created", "updated"):
        if c in df:
            df[c] = [local(v, tz) for v in df[c]]
    return df


def bot_status(db: Path, bot: str, runs) -> dict:
    kv = D.kv(db, bot)
    last = D.last_activity(db, bot)
    state = kv.get("fsm_state", "unknown")
    here = any(r.running and r.db == db.name and bot in r.symbols for r in runs)
    if here:
        where = ("Running here", P["up"])
    elif state in D.ACTIVE_STATES:
        where = ("Running elsewhere?", P["warn"])
    else:
        where = ("Not running", P["muted"])
    return {"kv": kv, "state": state, "last": last, "where": where, "here": here}


@st.cache_data(ttl=15, show_spinner=False)
def broker_open_pnl(db_name: str):
    """OANDA's unrealised P&L per bot order on the account behind ``db_name``,
    or None if there are no credentials or OANDA can't be reached. Cached
    15 s so the auto-refresh doesn't hammer the API."""
    cred = U.credentials(db_name)
    if not cred:
        return None
    try:
        return U.oanda_open_pnl(**cred)
    except Exception:          # network, auth, anything: fall back to the estimate
        return None


def with_open_pnl(db: Path, bot: str, opens: pd.DataFrame) -> pd.DataFrame:
    """The bot's filled trades with ``open_pnl`` (OANDA's figure, else the
    last-bar estimate) and ``pnl_source``."""
    h = D.held(opens)
    if h.empty:
        return U.attach(h, None, {})
    at_broker = any(D.source_group(x) != D.VIEW_PAPER for x in h.get("source", []))
    b = D.bars(db, bot, limit=20)
    last = float(b["close"].iloc[-1]) if not b.empty and pd.notna(b["close"].iloc[-1]) else None
    return U.attach(h, broker_open_pnl(db.name) if at_broker else None, U.estimate(h, last))


def open_pnl_kpi(t: dict, label: str = "Open P&L", small: bool = False) -> str:
    """KPI tile for unrealised P&L; 'est.' when any part is a last-bar estimate."""
    if not t.get("n"):
        return T.kpi(label, money(0.0), "nothing open", small=small)
    if t["pnl"] is None:
        return T.kpi(label, "–", "no price yet", small=small)
    note = "estimate, last bar" if t["estimated"] else "live, from OANDA"
    return T.kpi(label, money(t["pnl"], True), note, T.signed_class(t["pnl"]), small=small)


DB_BARS = {"forex_state.db": "M15", "forex_donchian.db": "H4", "forex_orb.db": "M5", "forex_gold.db": "H1",
           "forex_ibs.db": "M5"}
BAR_SECONDS = {"M1": 60, "M5": 300, "M15": 900, "H1": 3600, "H4": 4 * 3600}


def health(s: dict, db: str = "") -> tuple:
    """(badge style, text) for how alive a bot looks, judged by its last event.
    The bots write one line per closed bar, so silence for three bars
    usually means the process or the PC stopped (or the market is shut:
    weekends show as quiet too, which is true)."""
    if s["state"] == "halted":
        return "danger", "Halted"
    if s["state"] not in D.ACTIVE_STATES:
        return "neutral", "Stopped"
    if s["last"] is None:
        return "neutral", "No events"
    quiet = (datetime.now(timezone.utc) - s["last"]).total_seconds()
    limit = 3 * BAR_SECONDS.get(DB_BARS.get(db, ""), 4 * 3600)     # three missed bars
    return ("success", "Live") if quiet <= limit else ("warning", f"Quiet {ago(s['last'])[:-4]}")


def closed_badge(s: dict, db_name: str) -> str:
    """Badge + note for an order OANDA has closed but the bot hasn't booked.
    A live bot books it itself when its next bar closes (up to an hour for
    the H1 gold bot); a stopped one needs sync_broker_closes.py."""
    if health(s, db_name)[1] == "Live":
        return (f'<div style="margin-top:8px">{T.badge(P, "primary", "Closed at OANDA, booking at next bar")}</div>'
                '<div class="ql-note" style="margin-top:4px">OANDA has closed this trade. The bot collects its '
                'fills when its next bar closes and will book it then, so it is already left out of open P&amp;L. '
                'Nothing to do.</div>')
    return (f'<div style="margin-top:8px">{T.badge(P, "warning", "Closed at OANDA, not recorded")}</div>'
            '<div class="ql-note" style="margin-top:4px">OANDA has closed this trade, but the bot isn\'t running '
            'to book it, so its record still says open (left out of open P&amp;L). To book it: '
            '<code>python sync_broker_closes.py --db ' + escape(db_name) + ' --apply</code></div>')


def sum_open(ts: list) -> dict:
    vals = [t["pnl"] for t in ts if t["pnl"] is not None]
    return {"pnl": sum(vals) if vals else None, "estimated": any(t["estimated"] for t in ts),
            "n": sum(t.get("n", 0) for t in ts)}


# ================================================================ sidebar
with st.sidebar:
    html('<div class="ql-eyebrow">Quant Lab</div><div class="ql-title">Bot dashboard</div>'
         f'<div class="ql-sub">{escape(str(WORKDIR))}</div>')
    st.divider()
    dbs = D.find_state_dbs(WORKDIR)
    db_names = [p.name for p in dbs] or ["forex_state.db"]
    db_name = st.selectbox("State database", db_names,
                           help="forex_state.db = OANDA practice, forex_paper.db / forex_synthetic.db = "
                                "paper, futures_state.db = IB")
    VIEWS = {D.VIEW_BROKER: "Broker", D.VIEW_PAPER: "Paper", D.VIEW_ALL: "All"}
    VIEW = st.segmented_control("Results", list(VIEWS), format_func=VIEWS.get, default=D.VIEW_BROKER,
                                help="Every order and trade is tagged with where it ran. Paper and "
                                     "synthetic replays are hidden by default so they can't distort "
                                     "broker results.") or D.VIEW_BROKER
    TZ = st.selectbox("Times in", ["Europe/London", "UTC", "America/New_York", "America/Chicago"])
    REFRESH = st.select_slider("Auto-refresh", options=[0, 5, 10, 30, 60], value=10,
                               format_func=lambda s: "off" if s == 0 else f"{s}s")
    st.divider()
    if READ_ONLY:
        html('<div class="ql-note">Phone view, read-only: nothing here can start, stop or change a bot '
             'or its files. Use the dashboard on the PC for that.</div>')
    else:
        html('<div class="ql-note">Read-only: the dashboard never writes a bot\'s database, except the '
             'paper clean-up and the fill repair, which back it up first.</div>')
DB = WORKDIR / db_name

if READ_ONLY:
    tab_over, tab_mon, tab_search, tab_rep = st.tabs(["Overview", "Monitor", "Strategy search", "Reports"])
    tab_ctl = None
else:
    tab_over, tab_mon, tab_search, tab_ctl, tab_rep = st.tabs(
        ["Overview", "Monitor", "Strategy search", "Control", "Reports"])


# ================================================================ monitor
def bot_card(bot: str, s: dict, m: dict, opens: pd.DataFrame, open_t: dict) -> None:
    """The badge shows what the bot holds (from its orders), never only the
    bot's own state flag; if the two disagree the card says so."""
    kv = s["kv"]
    label, colour = s["where"]
    pos = D.position_label(opens)
    state = T.STATE_BADGE.get(s["state"], ("", s["state"].replace("_", " ").capitalize()))[1]
    with st.container(key=f"card_bot_{bot}"):
        html(f'<div class="ql-row"><span class="ql-bot">{escape(bot)}</span>{T.badge(P, pos["style"], pos["text"])}</div>'
             f'<div class="ql-meta" style="margin-top:4px">{T.dot(colour)}{label} · bot state {escape(state.lower())}'
             f' · last event {ago(s["last"])}</div>'
             '<div class="ql-grid">'
             + T.kpi("Net P&L", money(m["net_pnl"], True), cls=T.signed_class(m["net_pnl"]), small=True)
             + T.kpi("Today", money(m["today_pnl"], True), cls=T.signed_class(m["today_pnl"]), small=True)
             + T.kpi("Closed trades", f"{m['trades']}", "win rate " + ("–" if m["win_rate"] is None else f"{m['win_rate']:.0%}"), small=True)
             + T.kpi("Open trades", f"{pos['n']}", f"last bar {local(kv.get('last_bar_ts'), TZ)[:12]}", small=True)
             + (open_pnl_kpi(open_t, small=True) if pos["n"] else "")
             + "</div>")
        if open_t.get("closed_at_broker"):
            html(closed_badge(s, db_name))
        why = D.state_mismatch(s["state"], opens)
        if why:
            html(f'<div style="margin-top:10px">{T.badge(P, "warning", "State out of sync")}</div>'
                 f'<div class="ql-note" style="margin-top:4px">{escape(why)}</div>')
        if kv.get("lock_reason"):
            html(f'<div style="margin-top:10px">{T.badge(P, "warning", "Entries locked: " + str(kv["lock_reason"]))}</div>')
        if s["state"] == "halted":
            html(f'<div style="margin-top:10px">{T.badge(P, "danger", "Halted: needs a human, see Problems")}</div>')


def equity_chart(eq: pd.DataFrame):
    last = float(eq["equity"].iloc[-1])
    colour = P["up"] if last >= 0 else P["down"]
    x_top = alt.X("closed:T", title=None, axis=alt.Axis(labels=False, grid=True))
    x_bot = alt.X("closed:T", title=None, axis=alt.Axis(format="%d %b", labelAngle=0, tickCount="day"))
    # points too: with one closed trade a line has nothing to join and drew nothing
    area = alt.Chart(eq).mark_line(color=colour, strokeWidth=2, interpolate="step-after",
                                   point=alt.OverlayMarkDef(color=colour, size=40)).encode(
        x=x_top,
        y=alt.Y("equity:Q", title=None, axis=alt.Axis(format=",.0f")),
        tooltip=[alt.Tooltip("closed:T", title="Closed", format="%d %b %H:%M"),
                 alt.Tooltip("equity:Q", title="Cumulative P&L", format=",.2f")])
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=P["muted"], strokeDash=[3, 3], opacity=.6).encode(y="y:Q")
    dd = alt.Chart(eq).mark_area(color=P["down"], opacity=0.3, interpolate="step-after").encode(
        x=x_bot,
        y=alt.Y("drawdown:Q", title=None, axis=alt.Axis(format=",.0f", tickCount=3)),
        tooltip=[alt.Tooltip("drawdown:Q", title="Drawdown", format=",.2f")])
    return T.chart_config(alt.vconcat((zero + area).properties(height=215), dd.properties(height=60),
                                      spacing=4).resolve_scale(x="shared"), P)


def price_format(b: pd.DataFrame) -> str:
    """Decimals that suit the instrument: 5 for EUR/USD, 3 for USD/JPY, 1 for indices."""
    px = float(b["close"].astype(float).abs().median())
    return ",.5f" if px < 20 else ",.3f" if px < 1000 else ",.1f"


def price_chart(b: pd.DataFrame, f: pd.DataFrame):
    """Close line plus the bot's real executions (from its fills), at the
    price they filled. Strategy signals are not drawn: a strategy repeats
    "exit" on every bar until it is flat, which piled up as a cluster of
    squares even when nothing traded. Signals are listed in the Bars tab."""
    fmt = price_format(b)
    x = alt.X("bar_ts:T", title=None, axis=alt.Axis(format="%H:%M", labelAngle=0))
    line = alt.Chart(b).mark_line(color=P["primary"], strokeWidth=1.6).encode(
        x=x, y=alt.Y("close:Q", title=None, scale=alt.Scale(zero=False), axis=alt.Axis(format=fmt)),
        tooltip=[alt.Tooltip("bar_ts:T", title="Bar", format="%d %b %H:%M"),
                 alt.Tooltip("close:Q", title="Close", format=fmt), "signal:N", "state:N"])
    f = f[f["ts"] >= b["bar_ts"].min()] if not f.empty else f
    if f.empty:
        return T.chart_config(line.properties(height=318), P)
    entry = f["kind"] == "entry"
    side = f["order_side"].map({1: "long", -1: "short"})
    f = f.assign(mark=("entry_" + side).where(entry, "exit"),
                 what=(side + " entry").where(entry, "exit (" + f["kind"] + ")"))
    domain = ["entry_long", "entry_short", "exit"]
    marks = alt.Chart(f).mark_point(size=150, filled=True, opacity=1, stroke=P["card"], strokeWidth=1.5).encode(
        x=alt.X("ts:T"), y="price:Q",
        color=alt.Color("mark:N", legend=None, scale=alt.Scale(domain=domain, range=[P["up"], P["down"], P["muted"]])),
        shape=alt.Shape("mark:N", legend=None, scale=alt.Scale(
            domain=domain, range=["triangle-up", "triangle-down", "square"])),
        tooltip=[alt.Tooltip("ts:T", title="Filled", format="%d %b %H:%M"), alt.Tooltip("what:N", title="Fill"),
                 alt.Tooltip("price:Q", title="Price", format=fmt), alt.Tooltip("qty:Q", title="Size")])
    return T.chart_config((line + marks).properties(height=318), P)


def blocked_panel(bot: str) -> None:
    bl = D.blocked_entries(DB, bot)
    if bl.empty:
        st.caption("No blocked signals. When a strategy wants to trade and a session window, breaker or "
                   "macro filter says no, it is listed here with the reason.")
        return
    counts = bl.groupby("family").size().reset_index(name="n").sort_values("n", ascending=False)
    counts = counts.rename(columns={"family": "reason"})
    chart = alt.Chart(counts).mark_bar(color=P["warn"], cornerRadiusEnd=3, size=16).encode(
        x=alt.X("n:Q", title=None, axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("reason:N", title=None, sort="-x", axis=alt.Axis(labelLimit=320, labelOverlap=False)),
        tooltip=[alt.Tooltip("reason:N", title="Reason"), alt.Tooltip("n:Q", title="Blocked")])
    left, right = st.columns([5, 7], gap="large")
    with left:
        html(f'<div class="ql-eyebrow">Why signals were blocked · {len(bl)} total</div>')
        st.altair_chart(T.chart_config(chart.properties(height=max(90, 30 * len(counts))), P), width="stretch")
    with right:
        html('<div class="ql-eyebrow">Most recent</div>')
        table(bl, ["ts", "family", "reason", "signal", "tag"], height=260)


@st.fragment(run_every=REFRESH or None)
def monitor() -> None:
    bots = D.list_bots(DB)
    if not bots:
        st.info(f"No bot has written to `{db_name}` yet. Start one from the **Control** tab "
                "(or `python run_forex_bot.py` in a terminal) and it will appear here.")
        return
    runs = manager().runs()
    statuses, trades, opens = {}, {}, {}
    pnl_open, open_tot = {}, {}
    for bot in bots:
        statuses[bot] = bot_status(DB, bot, runs)
        trades[bot] = D.in_view(D.trades(DB, bot), VIEW)
        opens[bot] = D.in_view(D.open_positions(DB, bot), VIEW)
        pnl_open[bot] = with_open_pnl(DB, bot, opens[bot])
        open_tot[bot] = U.total(pnl_open[bot])

    # ---- header + portfolio strip: one dominant number
    all_t = pd.concat([t for t in trades.values() if not t.empty]) if any(not t.empty for t in trades.values()) else trades[bots[0]]
    first = statuses[bots[0]]["kv"]
    day = pd.Timestamp(first["trading_day"], tz="UTC") if first.get("trading_day") else None
    tot = D.summary(all_t.sort_values("closed") if not all_t.empty else all_t, day)
    n_open = sum(len(D.held(o)) for o in opens.values())
    html(f'<div class="ql-eyebrow">{escape(db_name)} · {VIEWS[VIEW].lower()} results</div>'
         f'<div class="ql-row"><div class="ql-title">Monitor</div>'
         f'<div class="ql-meta">Updated {datetime.now().strftime("%H:%M:%S")}</div></div>')
    with st.container(key="card_portfolio"):
        c = st.columns([3, 2, 2, 2, 2, 2])
        c[0].html(T.kpi("Net P&L, all bots", money(tot["net_pnl"], True), f"after {money(tot['fees'])} fees",
                        T.signed_class(tot["net_pnl"]), hero=True))
        c[1].html(T.kpi("Today", money(tot["today_pnl"], True), "since the trading day began",
                        T.signed_class(tot["today_pnl"])))
        c[2].html(T.kpi("Closed trades", f"{tot['trades']}", "win rate " +
                        ("–" if tot["win_rate"] is None else f"{tot['win_rate']:.0%}")))
        c[3].html(T.kpi("Profit factor", "–" if tot["profit_factor"] is None else f"{tot['profit_factor']:.2f}",
                        "wins ÷ losses, >1 makes money"))
        c[4].html(T.kpi("Open positions", f"{n_open}", f"across {len(bots)} bot{'s' if len(bots) != 1 else ''}"))
        c[5].html(open_pnl_kpi(sum_open(list(open_tot.values()))))

    # ---- one card per bot
    st.write("")
    per_row = min(len(bots), 3)
    cols = st.columns(per_row)
    for i, bot in enumerate(bots):
        kv = statuses[bot]["kv"]
        ds = pd.Timestamp(kv["trading_day"], tz="UTC") if kv.get("trading_day") else None
        with cols[i % per_row]:
            bot_card(bot, statuses[bot], D.summary(trades[bot], ds), opens[bot], open_tot[bot])

    # ---- detail for one bot
    st.write("")
    bot = st.segmented_control("Bot", bots, default=bots[0], key="mon_bot") or bots[0]
    s, t, kv = statuses[bot], trades[bot], statuses[bot]["kv"]
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="card_equity"):
        section("Equity", "cumulative net P&L of closed trades, drawdown below")
        eq = D.equity_curve(t)
        if eq.empty:
            st.caption("No closed trades yet.")
        else:
            st.altair_chart(equity_chart(eq), width="stretch")
    with right, st.container(key="card_price"):
        section("Price and trades", "▲ long entry · ▼ short entry · ■ exit, at the fill price")
        b = D.bars(DB, bot)
        if b.empty:
            st.caption("No per-bar log yet. Live runs write one line per closed bar; synthetic replays don't.")
        else:
            st.altair_chart(price_chart(b.tail(200), D.fills(DB, bot)), width="stretch")

    with st.container(key="card_tables"):
        pos, o = opens[bot], D.in_view(D.orders(DB, bot), VIEW)
        bl_n = len(D.blocked_entries(DB, bot))
        p = hide_other_view(D.problems(DB, bot))
        tabs = st.tabs([f"Positions ({len(D.held(pos))} open"
                        + (f", {len(pos) - len(D.held(pos))} pending)" if len(pos) > len(D.held(pos)) else ")"), f"Blocked signals ({bl_n})", f"Orders ({len(o)})",
                        f"Trades ({len(t)})", f"Problems ({len(p)})", "Bars", "Event log"])
        with tabs[0]:
            if pos.empty:
                st.caption("Flat: nothing open.")
            else:
                pos = pos.merge(pnl_open[bot][["client_id", "open_pnl", "pnl_source"]], on="client_id", how="left")
                table(pos, ["side", "status", "fill", "open_pnl", "pnl_source", "stop", "targets", "open_qty", "risk",
                            "tag", "created", "source", "client_id"])
        with tabs[1]:
            blocked_panel(bot)
        with tabs[2]:
            if o.empty:
                st.caption("No orders sent yet.")
            else:
                table(o, ["created", "side", "status", "type", "fill", "stop", "targets", "qty", "risk", "tag", "source", "client_id"])
        with tabs[3]:
            if t.empty:
                st.caption("No closed trades yet.")
            else:
                table(t.iloc[::-1], ["closed", "side", "qty", "entry_price", "exit_price", "net_pnl", "fees",
                                     "exit_reason", "tag", "source"])
        with tabs[4]:
            if p.empty:
                st.caption("Nothing recorded.")
            else:
                table(p, ["ts", "level", "kind", "details"])
        with tabs[5]:
            b = D.bars(DB, bot)
            if b.empty:
                st.caption("No per-bar log yet.")
            else:
                table(b.iloc[::-1].head(200), ["bar_ts", "close", "signal", "regime", "state", "entries_blocked"])
        with tabs[6]:
            kinds = st.multiselect("Only these events", sorted(set(D.events(DB, bot, limit=2000)["kind"])),
                                   key="ev_kinds")
            ev = hide_other_view(D.events(DB, bot, kinds=kinds or None, limit=500))
            table(ev, ["ts", "level", "kind", "details"])

    extra = []
    if kv.get("day_start_equity"):
        extra.append(f"Trading day {kv.get('trading_day')} began at equity {money(kv['day_start_equity'])}")
    paper = D.paper_accounts(WORKDIR, DB).get(bot)
    if paper:
        extra.append(f"paper balance {money(paper['balance'])}")
    extra.append(f"loss streak {kv.get('loss_streak', 0)}, {kv.get('bars_seen', 0)} bars seen")
    st.caption(" · ".join(extra))

    if st.session_state.get("cleared"):
        st.success(st.session_state["cleared"])
    paper_ids = [] if READ_ONLY else D.paper_results(DB, bot)
    if paper_ids:
        cleanup(bot, len(paper_ids))


def hide_other_view(ev: pd.DataFrame) -> pd.DataFrame:
    """Drop events about orders outside the chosen view (events with no
    order id, such as state transitions, are kept)."""
    if VIEW == D.VIEW_ALL or ev.empty:
        return ev
    src = D.classify(DB)
    def keep(data) -> bool:
        cid = data.get("client_id") if isinstance(data, dict) else None
        if not cid:
            return True
        g = D.source_group(src.get(cid))
        return g == D.VIEW_PAPER if VIEW == D.VIEW_PAPER else g != D.VIEW_PAPER
    return ev[[keep(d) for d in ev["data"]]]


def cleanup(bot: str, n: int) -> None:
    with st.expander(f"Clear old paper and synthetic results ({n} finished orders)", icon=":material/delete_sweep:"):
        st.write(f"Deletes {bot}'s **finished** paper and synthetic-replay orders from `{db_name}`, "
                 "with their fills, trades and events. Broker (OANDA / IB) results, open orders and "
                 "anything of unknown origin are never touched. A full backup of the file is saved "
                 "next to it first (`*.bak`; rename it back to undo).")
        confirm = st.text_input("Type CLEAR to confirm", key=f"clear_{bot}")
        if st.button("Clear paper results", disabled=confirm != "CLEAR", key=f"clear_btn_{bot}"):
            res = D.clear_paper_results(DB, bot)
            st.session_state["cleared"] = (
                f"Removed {res['orders']} paper orders, {res['trades']} trades, {res['fills']} fills and "
                f"{res['events']} events from {bot}. Backup: `{Path(res['backup']).name}`")
            st.rerun()


with tab_mon:
    monitor()


# ================================================================ overview (phone first)
DB_LABELS = {"forex_state.db": "EUR/USD hybrid", "forex_donchian.db": "Donchian trend",
             "forex_orb.db": "ORB Nasdaq + S&P", "forex_gold.db": "Gold breakout",
             "forex_ibs.db": "IBS Nasdaq + S&P",
             "futures_state.db": "Futures"}


def overview_rows() -> list:
    """Every bot in every state file, broker results only (paper replays
    can't make a live bot look better or worse here)."""
    rows = []
    runs = manager().runs()
    for db in D.find_state_dbs(WORKDIR):
        for bot in D.list_bots(db):
            s = bot_status(db, bot, runs)
            t = D.in_view(D.trades(db, bot), D.VIEW_BROKER)
            o = D.in_view(D.open_positions(db, bot), D.VIEW_BROKER)
            ds = pd.Timestamp(s["kv"]["trading_day"], tz="UTC") if s["kv"].get("trading_day") else None
            rows.append({"db": db.name, "bot": bot, "status": s, "m": D.summary(t, ds),
                         "open": U.total(with_open_pnl(db, bot, o)),
                         "pos": D.position_label(o), "halted": s["state"] == "halted",
                         "locked": s["kv"].get("lock_reason")})
    return rows


def collector_card() -> None:
    db = MC.default_db(WORKDIR)
    c = MC.status(db)
    style, label = MC.STATUS[c["status"]]
    with st.container(key="card_memecoin"):
        st.html(f'<div class="ql-row"><span class="ql-bot">Memecoin collector</span>{T.badge(P, style, label)}</div>')
        if c["status"] == "missing":
            st.html(f'<div class="ql-note" style="margin-top:6px">Looked for <code>{escape(str(db))}</code>. '
                 'Set <code>QL_MEMECOIN_DB</code> in .env if it lives somewhere else.</div>')
            return
        beat = "never" if c["last_beat"] is None else ago(c["last_beat"])
        started = "" if c["started"] is None else f" · started {local(c['started'], TZ)[:12]}"
        st.html(f'<div class="ql-meta" style="margin-top:4px">last heartbeat {beat}{started}</div>'
             '<div class="ql-grid">'
             + T.kpi("New coins, 1 h", f"{c['coins_1h']:,}", f"{c['coins_24h']:,} in 24 h", small=True)
             + T.kpi("Graduated, 24 h", f"{c['grads_24h']:,}", "moved to the DEX", small=True)
             + T.kpi("Coins recorded", f"{c['coins']:,}", f"{c['size_mb'] / 1000:.1f} GB database", small=True)
             + T.kpi("Last price snapshot", "–" if c["last_snapshot"] is None else ago(c["last_snapshot"]),
                     f"{c['snapshots']:,} in total", small=True)
             + "</div>")
        if c["warnings_24h"]:
            t, kind = c["last_warning"]
            st.html(f'<div class="ql-note" style="margin-top:8px">{c["warnings_24h"]} warning'
                    f'{"s" if c["warnings_24h"] != 1 else ""} in 24 h, '
                 f'latest {escape(kind)} {ago(t)}</div>')


@st.fragment(run_every=REFRESH or None)
def overview() -> None:
    rows = overview_rows()
    total = sum(r["m"]["net_pnl"] or 0 for r in rows)
    today = sum(r["m"]["today_pnl"] or 0 for r in rows)
    n_open = sum(r["open"]["n"] for r in rows)
    open_all = sum_open([r["open"] for r in rows])
    html(f'<div class="ql-row"><div class="ql-title">Overview</div>'
         f'<div class="ql-meta">Updated {datetime.now().strftime("%H:%M:%S")}</div></div>'
         '<div class="ql-note">Broker results only (OANDA practice). Money in each account\'s currency. '
         'Open P&L is live from OANDA, or an estimate from the last bar when OANDA can\'t be reached.</div>')
    with st.container(key="card_over_total"):
        st.html('<div class="ql-grid ql-grid-3">'
             + T.kpi("Net P&L, all bots", money(total, True), "closed trades", T.signed_class(total))
             + T.kpi("Today", money(today, True), "since each bot's day began", T.signed_class(today))
             + T.kpi("Open trades", f"{n_open}", f"{len(rows)} bot{'s' if len(rows) != 1 else ''}")
             + "</div>"
             + ('<div class="ql-grid" style="margin-top:10px">' + open_pnl_kpi(open_all, "Open P&L, all bots")
                + "</div>" if n_open else ""))
    top = st.columns([3, 2])
    with top[0]:
        collector_card()
    if not rows:
        st.info("No bot has written a state database in this folder yet.")
        return
    groups: dict = {}
    for r in rows:
        groups.setdefault(r["db"], []).append(r)
    for db_name_, group in groups.items():
        st.html(f'<div class="ql-eyebrow" style="margin-top:14px">{escape(DB_LABELS.get(db_name_, db_name_))}'
             f' · {escape(db_name_)}</div>')
        cols = st.columns(3)       # side by side on a PC; a phone stacks them
        for i, r in enumerate(group):
            style, text = health(r["status"], db_name_)
            m, pos = r["m"], r["pos"]
            with cols[i % 3], st.container(key=f"card_over_{db_name_}_{r['bot']}".replace(".", "_")):
                st.html(f'<div class="ql-row"><span class="ql-bot">{escape(r["bot"])}</span>'
                     f'<span>{T.badge(P, pos["style"], pos["text"])} {T.badge(P, style, text)}</span></div>'
                     f'<div class="ql-meta" style="margin-top:4px">last event {ago(r["status"]["last"])}'
                     f' · {m["trades"]} closed trades</div>'
                     '<div class="ql-grid">'
                     + T.kpi("Net P&L", money(m["net_pnl"], True), cls=T.signed_class(m["net_pnl"]), small=True)
                     + T.kpi("Today", money(m["today_pnl"], True), cls=T.signed_class(m["today_pnl"]), small=True)
                     + (open_pnl_kpi(r["open"], small=True) if pos["n"] else "")
                     + "</div>")
                if r["open"].get("closed_at_broker"):
                    st.html(closed_badge(r["status"], db_name_))
                if r["locked"]:
                    st.html(f'<div style="margin-top:8px">{T.badge(P, "warning", "Entries locked: " + str(r["locked"]))}</div>')


with tab_over:
    overview()


# ================================================================ control
def start_ui(cmd_fn, key: str) -> None:
    """Shared Start button: preview the command, check for clashes, start."""
    try:
        cmd = cmd_fn()
    except CommandError as e:
        st.error(str(e))
        return
    st.code(cmd.display(), language="bash", wrap_lines=True)
    busy = manager().running_symbols(cmd.db)
    elsewhere = [sym for sym in cmd.symbols if sym not in busy
                 and D.kv(WORKDIR / cmd.db, sym).get("fsm_state") in D.ACTIVE_STATES]
    ok = True
    if elsewhere:
        st.warning(f"{', '.join(elsewhere)} last reported an active state in {cmd.db}, so it may be "
                   "running in a terminal. Two copies would trade twice. If it crashed or you "
                   "closed that terminal, tick the box; the bot will reconcile with the broker on start.")
        ok = st.checkbox("It is not running anywhere else", key=f"{key}_force")
    if st.button("Start", key=f"{key}_start", type="primary", disabled=not ok, icon=":material/play_arrow:"):
        try:
            run = manager().start(cmd)
            st.toast(f"Started {run.label} (pid {run.pid})")
        except CommandError as e:
            st.error(str(e))


@st.fragment(run_every=REFRESH or None)
def runs_panel() -> None:
    mgr = manager()
    runs = mgr.runs()
    section("Bots started from here")
    if not runs:
        st.caption("None yet.")
        return
    for r in runs:
        with st.container(key=f"card_run_{r.id}"):
            a, b, c = st.columns([6, 1.4, 1.6], vertical_alignment="center")
            status = T.badge(P, "success", "Running") if r.running else T.badge(
                P, "neutral" if not r.exit_code else "danger",
                "Stopped" if not r.exit_code else f"Exited ({r.exit_code})")
            a.html(f'<div class="ql-row" style="justify-content:flex-start;gap:10px">'
                   f'<span class="ql-bot">{escape(r.label)}</span>{status}</div>'
                   f'<div class="ql-meta" style="margin-top:4px">started {local(r.started, TZ)}'
                   + (f" · stopped {local(r.stopped, TZ)}" if r.stopped else "") + f" · pid {r.pid}</div>"
                   f'<div class="ql-meta"><code>{escape(r.command)}</code></div>')
            if r.running and b.button("Stop", key=f"stop_{r.id}", icon=":material/stop:"):
                with st.spinner("Stopping (like Ctrl+C)..."):
                    mgr.stop(r.id)
                st.rerun()
            show = c.toggle("Log", key=f"log_{r.id}", value=r.running and r is runs[0])
            if show:
                raw = c.checkbox("raw JSON", key=f"raw_{r.id}")
                text = mgr.log_tail(r, 80)
                st.code((text if raw else pretty_log(text)) or "(empty)", language="text", wrap_lines=True)
    if any(not r.running for r in runs) and st.button("Clear stopped runs"):
        mgr.forget_stopped()
        st.rerun()


def repair_panel() -> None:
    """Button form of ``repair_shared_account.py``: shows what it would change,
    writes only after REPAIR is typed, and never while a bot on that file runs here."""
    names = [p.name for p in D.find_state_dbs(WORKDIR)]
    with st.expander("Repair copied fills (bots sharing one OANDA account, before the 4 Dec fix)",
                     icon=":material/build:"):
        if not names:
            st.caption("No state databases in this folder.")
            return
        st.write("Until 4 Dec 2026 bots on one account (ORB, Donchian) recorded each other's fills: "
                 "copied fill rows, P&L counted twice, wrong bot states. This removes the copies and "
                 "recomputes the affected trades from OANDA's realised P&L. A backup (`*.bak`) is saved "
                 "first. Bot states are not edited: restart the bot afterwards and it re-checks with OANDA.")
        default = names.index("forex_orb.db") if "forex_orb.db" in names else 0
        rdb = st.selectbox("Database", names, index=default, key="rep_db")
        plan = repair_db(WORKDIR / rdb)
        st.markdown("\n".join(f"- {line}" for line in describe_repair(plan)))
        if not (plan["duplicate_fills"] or plan["stray_events"] or plan["trades"]):
            st.success("Nothing to repair in this file." + (" Restart the bot(s) listed above."
                                                             if plan["out_of_sync"] else ""))
            return
        busy = manager().running_symbols(rdb)
        if busy:
            st.warning(f"Stop {', '.join(sorted(busy))} first (they write to {rdb}), then repair, then start again.")
        else:
            st.caption("Make sure no bot on this file is running in a terminal either.")
        confirm = st.text_input("Type REPAIR to confirm", key=f"rep_confirm_{rdb}")
        if st.button("Repair", disabled=confirm != "REPAIR" or bool(busy), type="primary", key=f"rep_btn_{rdb}"):
            done = repair_db(WORKDIR / rdb, apply=True)
            st.success(f"Repaired {rdb}. Backup: `{Path(done['backup']).name}`. "
                       "Now start the bot(s) again so they re-check their positions with OANDA.")


if not READ_ONLY:   # the phone view never starts, stops or changes anything
    with tab_ctl:
        html('<div class="ql-eyebrow">Start and stop</div><div class="ql-title">Control</div>'
             '<div class="ql-sub">Runs the same scripts you use in a terminal, in this folder, so they read '
             '<code>.env</code> themselves. Stop works like Ctrl+C: open positions keep their stop orders at '
             'the broker. The real-money server (<code>--live</code>) is not available here.</div>')
        st.write("")
        fx, fu = st.columns(2, gap="medium")
        with fx, st.container(key="card_fx"):
            section("Forex bot", "OANDA")
            f1, f2 = st.columns(2)
            fx_strat = f1.selectbox("Strategy", FOREX_STRATEGIES, index=FOREX_STRATEGIES.index("hybrid"),
                                    key="fx_strat", help="donchian = the H4 trend bot with macro filters; "
                                                         "orb = the 5-minute opening range breakout paper test "
                                                         "on Nasdaq + S&P; gold = the hourly gold session "
                                                         "breakout for the prop copy alerts. Each on its own "
                                                         "OANDA sub-account and database")
            fx_mode = f2.selectbox("Mode", ["paper, synthetic data", "paper, live OANDA prices",
                                            "OANDA practice account"], key="fx_mode")
            # widget keys include the strategy so its defaults (basket, H4, own database) load on switch
            pairs = st.text_input("Pairs (comma separated)",
                                  STRATEGY_PAIRS.get(fx_strat, "EUR_USD"), key=f"fx_pairs_{fx_strat}")
            f3, f4, f5 = st.columns(3)
            g_def = STRATEGY_GRANULARITY.get(fx_strat, "M15")
            gran = f3.selectbox("Bar size", GRANULARITIES, index=GRANULARITIES.index(g_def), key=f"fx_gran_{fx_strat}")
            fx_days = f4.number_input("Synthetic days", 1, 3650, 30, key="fx_days",
                                      disabled=fx_mode != "paper, synthetic data")
            fx_bal = f5.number_input("Paper balance", 1000.0, 1e8, 100_000.0, step=1000.0, format="%.0f", key="fx_bal",
                                     disabled=fx_mode == "OANDA practice account")
            broker = "oanda" if fx_mode == "OANDA practice account" else "paper"
            data = "synthetic" if fx_mode == "paper, synthetic data" else "oanda"
            fx_db = st.text_input("Database", forex_default_db(fx_strat, broker, data),
                                  key=f"fx_db_{fx_strat}_{broker}_{data}",
                                  help="each bot and mode has its own file so results never mix")
            if broker == "oanda" and fx_strat == "donchian":
                st.info("Sends real orders to your OANDA **practice** sub-account `OANDA_DONCHIAN_ACCOUNT_ID` "
                        "(set it in .env). Macro filters carry, DXY, COT and events are on.")
            elif broker == "oanda" and fx_strat == "orb":
                st.info("Sends real orders to your OANDA **practice** sub-account `OANDA_ORB_ACCOUNT_ID` "
                        "(set it in .env). One trade a day per index at most, between 09:45 and 12:00 "
                        "New York, always flat by 16:00. Leave it running all day: it can't trade a "
                        "session it was off for.")
            elif broker == "oanda" and fx_strat == "gold":
                st.info("Sends real orders to your OANDA **practice** sub-account `OANDA_GOLD_ACCOUNT_ID` "
                        "(set it in .env). At most one trade a day, entered 03:00-08:00 New York, always "
                        "flat by 16:00. No proven edge: it exists to send copyable alerts.")
            elif broker == "oanda" and fx_strat == "ibs":
                st.info("Sends real orders to your OANDA **practice** account `OANDA_ACCOUNT_ID` (the old "
                        "EUR/USD hybrid bot's; stop that bot first). Decides at 15:55 New York and trades in "
                        "the last 5 minutes; holds up to 3 nights. Leave it running over 15:55-16:00.")
            elif fx_strat in ("orb", "gold", "ibs") and data == "synthetic":
                st.caption("Synthetic data is FX-shaped, so prices look odd for an index; it only checks "
                           "the plumbing. Use live OANDA prices for a real paper run.")
            elif broker == "oanda":
                st.info("Sends real orders to your OANDA **practice** account.")
            start_ui(lambda: forex_command(pairs, fx_strat, broker, data, gran, fx_days, fx_bal, fx_db), "fx")
        with fu, st.container(key="card_fu"):
            section("Futures bot", "CME micros")
            g1, g2, g3 = st.columns(3)
            fu_sym = g1.selectbox("Symbol", FUTURES_SYMBOLS, key="fu_sym")
            fu_strat = g2.selectbox("Strategy", FUTURES_STRATEGIES, key="fu_strat")
            fu_broker = g3.selectbox("Broker", FUTURES_BROKERS, key="fu_broker",
                                     help="paper = synthetic replay; ib = IB Gateway (start it first)")
            g4, g5, g6 = st.columns(3)
            mins = g4.number_input("Bar minutes", 1, 60, 5, key="fu_min")
            fu_days = g5.number_input("Synthetic days", 1, 3650, 20, key="fu_days", disabled=fu_broker != "paper")
            fu_bal = g6.number_input("Paper balance", 1000.0, 1e8, 100_000.0, step=1000.0, format="%.0f", key="fu_bal",
                                     disabled=fu_broker != "paper")
            g7, g8 = st.columns(2)
            fu_db = g7.text_input("Database", FUTURES_DBS[fu_broker], key=f"fu_db_{fu_broker}")
            port = g8.number_input("IB API port", 1, 65535, 4002, key="fu_port", disabled=fu_broker != "ib")
            if fu_broker == "ib":
                st.info("Needs IB Gateway running and `pip install ib_async`. Port 4002 is Gateway's paper port.")
            start_ui(lambda: futures_command(fu_sym, fu_strat, fu_broker, fu_days, mins, fu_bal, fu_db, port), "fu")

        runs_panel()

        st.write("")
        repair_panel()

        st.write("")
        with st.expander("Kill switch: flatten, cancel and halt", icon=":material/emergency_home:"):
            st.write("Stops the bot if it was started here, then runs the script with `--kill`: it "
                     "closes every position the bot holds at the broker, cancels its orders and puts it "
                     "in `halted`. Use it when something is wrong, not to end a normal session.")
            k1, k2 = st.columns(2)
            kind = k1.radio("Bot", ["forex (OANDA practice)", "forex Donchian (OANDA practice)",
                                    "forex ORB (OANDA practice)", "forex gold (OANDA practice)",
                                    "forex IBS (OANDA practice)",
                                    "futures (IB Gateway)"], key="k_kind")
            k_strat = ("donchian" if "Donchian" in kind else "orb" if "ORB" in kind
                       else "gold" if "gold" in kind else "ibs" if "IBS" in kind else "hybrid")
            k_def = STRATEGY_PAIRS.get(k_strat, "EUR_USD") if kind.startswith("forex") else "MES"
            target = k2.text_input("Pairs / symbol", k_def, key=f"k_sym_{kind}")
            confirm = st.text_input("Type KILL to confirm", key="k_confirm")
            if st.button("Run kill switch", disabled=confirm != "KILL", type="primary"):
                try:
                    cmd = (forex_command(target, k_strat, broker="oanda", kill=True) if kind.startswith("forex")
                           else futures_command(target.upper(), broker="ib", kill=True))
                except CommandError as e:
                    st.error(str(e))
                else:
                    mgr = manager()
                    for r in mgr.runs():
                        if r.running and r.db == cmd.db and set(r.symbols) & set(cmd.symbols):
                            mgr.stop(r.id)
                    with st.spinner(cmd.display()):
                        res = mgr.run_once(cmd)
                    (st.success if res.returncode == 0 else st.error)(f"exit code {res.returncode}")
                    st.code((res.stdout + res.stderr)[-4000:] or "(no output)")


# ================================================================ reports
with tab_rep:
    html('<div class="ql-eyebrow">Backtests</div><div class="ql-title">Reports</div>')
    st.write("")
    reports = D.list_reports(WORKDIR)
    if not reports:
        st.info("No reports yet. Make one with "
                "`python backtest_report.py --pair EUR_USD --timeframes M15,M5`; "
                "it is saved in `reports/`.")
    else:
        name = st.selectbox("Report", [p.name for p in reports],
                            format_func=lambda n: f"{n}  ({local(datetime.fromtimestamp((WORKDIR / 'reports' / n).stat().st_mtime, timezone.utc), TZ)})")
        path = WORKDIR / "reports" / name
        report_html = path.read_text(encoding="utf-8", errors="replace")
        st.download_button("Download to open in its own tab", report_html, file_name=name, mime="text/html")
        # Reports are files this project generated itself, so embedding them is safe.
        if hasattr(st, "iframe"):
            st.iframe(path, height=1100)
        else:                                   # Streamlit older than 1.5x
            import streamlit.components.v1 as components
            components.html(report_html, height=1100, scrolling=True)


# ================================================================ strategy search
GITHUB = "https://github.com/paize-k/quant-lab"
SEARCH_FILE = SL.default_path(WORKDIR)


def search_badge(status: str) -> str:
    return T.badge(P, T.SEARCH_BADGE[status], SL.LABELS[status])


def fmt(x, spec: str) -> str:
    return "–" if x is None else format(x, spec)


def sharpe_chart(df: pd.DataFrame):
    """One bar per tested idea, coloured by grade, with the grade lines drawn in.
    The axis stops at -1.5 so one terrible result doesn't squash the rest; the
    printed number is always the real one."""
    order = list(df.sort_values("wf_sharpe", ascending=False)["name"])
    statuses = [s for s in SL.VERDICTS if s in set(df["status"])]
    lo = -1.5
    scale = alt.Scale(domain=[lo, max(1.0, float(df["wf_sharpe"].max()) + 0.2)], clamp=True)
    x = alt.X("wf_sharpe:Q", title="walk-forward Sharpe after costs", scale=scale, axis=alt.Axis(format="+.1f"))
    y = alt.Y("name:N", title=None, sort=order, axis=alt.Axis(labelLimit=320, labelOverlap=False))
    base = alt.Chart(df).encode(y=y)
    bars = base.mark_bar(cornerRadiusEnd=3, size=16).encode(
        x=x,
        color=alt.Color("grade:N", scale=alt.Scale(domain=[SL.LABELS[s] for s in statuses],
                                                   range=[P[T.SEARCH_COLOUR[s]] for s in statuses])),
        tooltip=[alt.Tooltip("name:N", title="Strategy"), alt.Tooltip("grade:N", title="Grade"),
                 alt.Tooltip("wf_sharpe:Q", title="WF Sharpe", format="+.2f"),
                 alt.Tooltip("deflated_sharpe:Q", title="Deflated Sharpe", format=".2f"),
                 alt.Tooltip("pbo:Q", title="PBO", format=".2f"), alt.Tooltip("tested:N", title="Tested")])
    lab = df.assign(at=df["wf_sharpe"].clip(lower=lo), txt=df["wf_sharpe"].map("{:+.2f}".format),
                    pos=df["wf_sharpe"] >= 0, clipped=df["wf_sharpe"] < lo)
    vals = alt.Chart(lab).mark_text(fontSize=10, color=P["muted"], dx=5, align="left").encode(
        y=y, x=alt.X("at:Q", scale=scale), text="txt:N").transform_filter("datum.pos")
    vals_neg = alt.Chart(lab).mark_text(fontSize=10, color=P["muted"], dx=-5, align="right").encode(
        y=y, x=alt.X("at:Q", scale=scale), text="txt:N").transform_filter("!datum.pos && !datum.clipped")
    # off the scale: print the real value inside the bar's clipped end
    vals_clip = alt.Chart(lab).mark_text(fontSize=10, color=P["card"], dx=6, align="left", fontWeight=600).encode(
        y=y, x=alt.X("at:Q", scale=scale), text="txt:N").transform_filter("datum.clipped")
    lines = pd.DataFrame({"x": [0.0, 0.3, 0.5]})
    rules = alt.Chart(lines).mark_rule(color=P["muted"], strokeDash=[3, 3], opacity=.7).encode(x=alt.X("x:Q", scale=scale))
    layered = alt.layer(rules, bars, vals, vals_neg, vals_clip).properties(height=alt.Step(26))
    return T.chart_config(layered, P)


def _dur(sec: float) -> str:
    sec = int(max(sec, 0))
    return f"{sec // 3600}h {sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m {sec % 60:02d}s" if sec >= 60 else f"{sec}s"


def progress_bar(s: dict, prog: dict | None) -> str:
    """Progress of the backtest for an idea marked testing, from the lab's
    progress file (``~/.quant_lab/lab_progress.json``) on this computer."""
    if not prog or prog.get("idea") != s["id"]:
        return ('<div class="ql-meta" style="margin-top:4px">no backtest running on this computer '
                '(it may be running elsewhere or not started yet)</div>')
    pct = prog["pct"] * 100
    if prog.get("state") == "done":
        tail = "finished, results arrive with the next PR"
    elif prog.get("state") == "failed":
        tail = "stopped with an error"
    elif prog["stale"]:
        tail = f"no update for {_dur(prog['silent_s'])}: probably stopped"
    else:
        eta = f" · about {_dur(prog['eta_s'])} left" if prog.get("eta_s") is not None else ""
        tail = f"{escape(prog.get('stage') or '')}{eta}"
    return (f'<div class="ql-bar" role="progressbar" aria-valuenow="{pct:.0f}" aria-valuemin="0" aria-valuemax="100">'
            f'<span style="width:{pct:.1f}%"></span></div>'
            f'<div class="ql-meta" style="margin-top:3px">{prog["done"]} of {prog["total"]} backtest runs '
            f'({pct:.0f}%) · {tail}</div>')


def idea_row(s: dict, prog: dict | None = None) -> str:
    live = T.dot(P["primary"]).replace("ql-dot", "ql-dot ql-live") if s["status"] == SL.TESTING else ""
    rank = f'<span class="ql-meta">#{s["rank"]}</span> ' if s.get("rank") else ""
    sub = " · ".join(escape(x) for x in (s.get("source"), s.get("data")) if x)
    why = s.get("note") or s.get("why") or ""
    return (f'<div class="ql-idea"><div class="ql-row"><span>{live}{rank}<b>{escape(s["name"])}</b></span>'
            f'{search_badge(s["status"])}</div>'
            + (f'<div class="ql-meta" style="margin-top:2px">{sub}</div>' if sub else "")
            + (f'<div class="ql-note" style="margin-top:2px">{escape(why)}</div>' if why else "")
            + (progress_bar(s, prog) if s["status"] == SL.TESTING else "") + "</div>")


def paper_row(s: dict) -> str:
    """A paper forward test that is running: the frozen setting, where, since when."""
    p = s["paper"]
    days = (pd.Timestamp.now().normalize() - pd.Timestamp(p["since"])).days
    sub = " · ".join(escape(x) for x in (p.get("setting"), p.get("instruments")) if x)
    dot = T.dot(P["primary"]).replace("ql-dot", "ql-dot ql-live")
    return (f'<div class="ql-idea"><div class="ql-row"><span>{dot}<b>{escape(s["name"])}</b></span>'
            f'{T.badge(P, "primary", "Paper")}</div>'
            f'<div class="ql-meta" style="margin-top:2px">{sub}</div>'
            f'<div class="ql-note" style="margin-top:2px">since {escape(p["since"])} ({days} days); '
            f'backtest grade {escape(SL.LABELS[s["status"]].lower())}</div></div>')


def search_table(tested: list) -> pd.DataFrame:
    rows = []
    for s in tested:
        m = s.get("metrics") or {}
        rows.append({"tested": s["tested"], "name": s["name"], "status": s["status"], "grade": SL.LABELS[s["status"]],
                     **{k: m.get(k) for k in SL.METRICS}, "source": s.get("source") or "",
                     "paper": (f"since {s['paper']['since']}" if not s["paper"].get("until")
                               else f"{s['paper']['since']} to {s['paper']['until']}") if s.get("paper") else "",
                     "note": s.get("note") or "", "pr": f"{GITHUB}/pull/{s['pr']}" if s.get("pr") else None})
    return pd.DataFrame(rows)


SEARCH_COLS = {
    "tested": st.column_config.TextColumn("Tested"), "name": st.column_config.TextColumn("Strategy", width="medium"),
    "grade": st.column_config.TextColumn("Grade"),
    **{k: st.column_config.NumberColumn(label, help=hlp, format="%.2f") for k, (label, hlp) in SL.METRICS.items()},
    "source": st.column_config.TextColumn("Source"),
    "paper": st.column_config.TextColumn("Paper test", help="live forward test of one frozen setting on a practice account"),
    "note": st.column_config.TextColumn("Note", width="large"),
    "pr": st.column_config.LinkColumn("PR", display_text=r"/pull/(\d+)$"),
}


@st.fragment(run_every=REFRESH or None)
def strategy_search() -> None:
    if not SEARCH_FILE.exists():
        st.info(f"No search log at `{SEARCH_FILE}` yet. `git pull` to get it, or start one with "
                "`python log_strategy.py queue <id> \"<name>\"`.")
        return
    try:
        log = SL.load(SEARCH_FILE)
    except (SL.SearchLogError, ValueError) as e:
        st.error(f"Can't read `{SEARCH_FILE.name}`: {e}. Run `python log_strategy.py check`.")
        return
    c, tested, queue = log.counts(), log.tested(), log.queue()
    testing = [s for s in queue if s["status"] == SL.TESTING]
    last = log.last_activity()
    last_ts = pd.Timestamp(last).to_pydatetime() if last else None
    good = c[SL.CREDIBLE]

    html(f'<div class="ql-eyebrow">Research · {escape(SEARCH_FILE.name)}</div>'
         f'<div class="ql-row"><div class="ql-title">Strategy search</div>'
         f'<div class="ql-meta">last change {ago(last_ts)} · {local(last_ts, TZ) if last_ts else "-"}</div></div>'
         '<div class="ql-sub">Every idea goes through the same test: real spreads and swaps, walk-forward on '
         'unseen years, deflated Sharpe for the number of settings tried, PBO, and a random baseline. '
         'New results arrive with each research PR; <code>git pull</code> and this page updates by itself.</div>')
    st.write("")
    with st.container(key="card_search_kpis"):
        k = st.columns([3, 2, 2, 2, 2])
        k[0].html(T.kpi("Credible edges found", f"{good}", "WF Sharpe > 0.5, deflated Sharpe > 0.9, PBO < 0.3",
                        "ql-up" if good else "", hero=True))
        k[1].html(T.kpi("Ideas tested", f"{len(tested)}", f"{c[SL.NO_EDGE]} no edge · {c[SL.WEAK]} weak"))
        k[2].html(T.kpi("Promising", f"{c[SL.PROMISING]}", "worth a closer look, not yet trusted"))
        run = LP.read()
        live = run if run and run.get("state") == "running" and not run["stale"] else None
        k[3].html(T.kpi("Now testing", f"{run['pct'] * 100:.0f}%" if live else f"{len(testing)}",
                        (testing[0]["name"] if testing else "nothing running")
                        + (f" · {live['done']}/{live['total']} runs" if live else "")))
        k[4].html(T.kpi("In the queue", f"{c[SL.QUEUED]}", f"+ {c[SL.BLOCKED]} blocked"))
        steps = [(SL.QUEUED, c[SL.QUEUED]), (SL.TESTING, c[SL.TESTING]), (SL.BLOCKED, c[SL.BLOCKED])]
        verdicts = [(s, c[s]) for s in SL.VERDICTS]
        def step(s, n):
            return (f'<div class="ql-step"><div class="ql-eyebrow">{search_badge(s)}</div>'
                    f'<div class="v">{n}</div></div>')
        html('<div class="ql-eyebrow" style="margin-top:14px">Pipeline</div><div class="ql-flow">'
             + "".join(step(s, n) for s, n in steps) + '<div class="ql-arrow">→</div>'
             + "".join(step(s, n) for s, n in verdicts) + "</div>")

    st.write("")
    left, right = st.columns([7, 5], gap="medium")
    with left, st.container(key="card_search_chart"):
        section("Where each idea landed", "dashed lines: 0, promising (0.3), credible (0.5)")
        df = search_table(tested)
        plot = df[df["wf_sharpe"].notna()] if not df.empty else df
        if plot.empty:
            st.caption("Nothing tested yet.")
        else:
            st.altair_chart(sharpe_chart(plot), width="stretch")
            missing = [s["name"] for s in tested if (s.get("metrics") or {}).get("wf_sharpe") is None]
            if missing:
                st.caption("Tested without a walk-forward Sharpe: " + ", ".join(missing) + ".")
    with right, st.container(key="card_search_queue"):
        on_paper = log.on_paper()
        if on_paper:
            section("On paper now", "forward tests on a practice account")
            html("".join(paper_row(s) for s in on_paper))
            st.write("")
        section("Up next", "testing first, then by rank")
        if not queue:
            st.caption("The queue is empty. Send the strategy thread an idea.")
        else:
            prog = LP.read()
            html("".join(idea_row(s, prog) for s in queue))

    st.write("")
    a, b = st.columns([8, 4], gap="medium")
    with a, st.container(key="card_search_table"):
        section("Scoreboard", "newest first; hover a column name for what it means")
        if tested:
            st.dataframe(df, hide_index=True, width="stretch", column_config=SEARCH_COLS,
                         column_order=list(SEARCH_COLS))
    with b, st.container(key="card_search_feed"):
        section("Activity")
        names = {s["id"]: s["name"] for s in log.strategies}
        feed = sorted(log.activity, key=lambda x: x["ts"], reverse=True)[:10]
        html("".join(f'<div class="ql-feed"><span class="ql-meta">{local(pd.Timestamp(e["ts"]), TZ)[:12]}'
                     + (f' · {escape(names[e["id"]])}' if names.get(e.get("id")) and names[e["id"]] not in e["text"] else "")
                     + f'</span><br>{escape(e["text"])}</div>' for e in feed))


with tab_search:
    strategy_search()
