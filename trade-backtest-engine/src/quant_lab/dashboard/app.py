"""Quant Lab bot dashboard (Streamlit).

Start it with ``python run_dashboard.py`` (from ``trade-backtest-engine/``);
it opens http://localhost:8501 in your browser. Three tabs:

* **Monitor**  state, positions, P&L, bars and signals, orders, rejections and
  the event log of every bot in a state database. Refreshes itself.
* **Control**  start a forex or futures bot, stop it, read its log, and the
  kill switch.
* **Reports**  the HTML backtest reports in ``reports/``.

Streamlit re-runs this file top to bottom on every click; functions marked
``@st.fragment(run_every=...)`` re-run on their own timer, which is how the
monitor stays live without reloading the page.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from quant_lab.dashboard import data as D
from quant_lab.dashboard.processes import (
    FOREX_DBS, FOREX_STRATEGIES, FUTURES_BROKERS, FUTURES_DBS, FUTURES_STRATEGIES, FUTURES_SYMBOLS, GRANULARITIES,
    BotManager, CommandError, forex_command, futures_command, pretty_log,
)

WORKDIR = Path(os.environ.get("QL_DASHBOARD_DIR") or Path(__file__).resolve().parents[3]).resolve()
STATE_ICON = {"flat": "🟢", "in_position": "🔵", "entry_pending": "🟡", "exiting": "🟠",
              "starting": "⚪", "reconciling": "⚪", "halted": "🔴", "stopped": "⚫"}

st.set_page_config(page_title="Quant Lab bots", page_icon="📈", layout="wide")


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


def money(x) -> str:
    return "-" if x is None else f"{x:,.2f}"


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
        where = "running (started here)"
    elif state in D.ACTIVE_STATES:
        where = "active elsewhere, or crashed"
    else:
        where = "not running"
    return {"kv": kv, "state": state, "last": last, "where": where, "here": here}


# ================================================================ sidebar
st.sidebar.title("📈 Quant Lab bots")
st.sidebar.caption(f"Folder: `{WORKDIR}`")
dbs = D.find_state_dbs(WORKDIR)
db_names = [p.name for p in dbs] or ["forex_state.db"]
db_name = st.sidebar.selectbox("State database", db_names,
                               help="forex_state.db for the forex bot, futures_state.db for futures")
DB = WORKDIR / db_name
TZ = st.sidebar.selectbox("Show times in", ["Europe/London", "UTC", "America/New_York", "America/Chicago"])
REFRESH = st.sidebar.select_slider("Auto-refresh", options=[0, 5, 10, 30, 60], value=10,
                                   format_func=lambda s: "off" if s == 0 else f"every {s}s")
VIEWS = {D.VIEW_BROKER: "Broker only (OANDA / IB)", D.VIEW_PAPER: "Paper and synthetic only", D.VIEW_ALL: "Everything"}
VIEW = st.sidebar.radio("Results to show", list(VIEWS), format_func=VIEWS.get,
                        help="Every order and trade is tagged with where it ran. Paper and synthetic "
                             "replays are hidden by default so they can't distort broker results.")
st.sidebar.caption("The dashboard only *reads* the database (except the clean-up button, which "
                   "backs it up first), so it is safe to leave open while bots run.")

tab_mon, tab_ctl, tab_rep = st.tabs(["Monitor", "Control", "Reports"])


# ================================================================ monitor
@st.fragment(run_every=REFRESH or None)
def monitor() -> None:
    bots = D.list_bots(DB)
    if not bots:
        st.info(f"No bot has written to `{db_name}` yet. Start one from the **Control** tab "
                "(or `python run_forex_bot.py` in a terminal) and it will appear here.")
        return
    runs = manager().runs()
    st.caption(f"Updated {datetime.now().strftime('%H:%M:%S')} · showing {VIEWS[VIEW].lower()}")

    # ---- one card per bot
    cols = st.columns(min(len(bots), 4))
    statuses = {}
    for i, bot in enumerate(bots):
        s = statuses[bot] = bot_status(DB, bot, runs)
        t = D.in_view(D.trades(DB, bot), VIEW)
        day_start = pd.Timestamp(s["kv"]["trading_day"], tz="UTC") if s["kv"].get("trading_day") else None
        m = D.summary(t, day_start)
        with cols[i % len(cols)].container(border=True):
            st.markdown(f"**{bot}** {STATE_ICON.get(s['state'], '❔')} `{s['state']}`")
            st.caption(f"{s['where']} · last event {ago(s['last'])}")
            a, b = st.columns(2)
            a.metric("Net P&L", money(m["net_pnl"]))
            b.metric("Trades", m["trades"],
                     help="closed trades recorded in the database")
            if s["kv"].get("lock_reason"):
                st.error(f"Entries locked: {s['kv']['lock_reason']}")
            if s["state"] == "halted":
                st.error("Halted: needs a human. Read Problems below.")

    bot = st.selectbox("Bot details", bots, key="mon_bot")
    s = statuses[bot]
    kv = s["kv"]
    t = D.in_view(D.trades(DB, bot), VIEW)
    day_start = pd.Timestamp(kv["trading_day"], tz="UTC") if kv.get("trading_day") else None
    m = D.summary(t, day_start)

    c = st.columns(6)
    c[0].metric("Today's P&L", money(m["today_pnl"]), help="closed trades since the trading day began")
    c[1].metric("Net P&L", money(m["net_pnl"]), help="sum of net_pnl over closed trades (after fees)")
    c[2].metric("Win rate", "-" if m["win_rate"] is None else f"{m['win_rate']:.0%}")
    c[3].metric("Profit factor", "-" if m["profit_factor"] is None else f"{m['profit_factor']:.2f}",
                help="gross wins / gross losses; above 1 makes money")
    c[4].metric("Loss streak", kv.get("loss_streak", 0))
    c[5].metric("Bars seen", kv.get("bars_seen", 0), help=f"last bar {local(kv.get('last_bar_ts'), TZ)}")
    extra = []
    if kv.get("day_start_equity"):
        extra.append(f"trading day {kv.get('trading_day')} started at equity {money(kv['day_start_equity'])}")
    paper = D.paper_accounts(WORKDIR, DB).get(bot)
    if paper:
        extra.append(f"paper balance {money(paper['balance'])}, last close {paper['last_close']}")
    if extra:
        st.caption(" · ".join(extra))

    st.subheader("Open positions and working orders")
    pos = D.in_view(D.open_positions(DB, bot), VIEW)
    if pos.empty:
        st.write("Flat: nothing open.")
    else:
        st.dataframe(with_local_times(pos.drop(columns=["bot"]), TZ), hide_index=True,
                     width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Equity curve (closed trades)")
        eq = D.equity_curve(t)
        if eq.empty:
            st.write("No closed trades yet.")
        else:
            base = alt.Chart(eq).encode(x=alt.X("closed:T", title=None))
            line = base.mark_line(point=True).encode(
                y=alt.Y("equity:Q", title="cumulative net P&L"),
                tooltip=["closed:T", alt.Tooltip("equity:Q", format=",.2f")])
            dd = base.mark_area(opacity=0.25, color="#d62728").encode(
                y=alt.Y("drawdown:Q", title="drawdown"),
                tooltip=[alt.Tooltip("drawdown:Q", format=",.2f")])
            st.altair_chart(line, width="stretch")
            st.altair_chart(dd.properties(height=120), width="stretch")
    with right:
        st.subheader("Recent bars and signals")
        b = D.bars(DB, bot)
        if b.empty:
            st.write("No per-bar log yet. Live runs log one line per closed bar "
                     "(after PR #9); replays on synthetic data do not.")
        else:
            price = alt.Chart(b).mark_line().encode(
                x=alt.X("bar_ts:T", title=None), y=alt.Y("close:Q", scale=alt.Scale(zero=False)),
                tooltip=["bar_ts:T", "close:Q", "signal:N", "state:N"])
            sig = b[b["signal"].fillna("hold") != "hold"]
            marks = alt.Chart(sig).mark_point(size=90, filled=True).encode(
                x="bar_ts:T", y="close:Q", color=alt.Color("signal:N"),
                tooltip=["bar_ts:T", "close:Q", "signal:N"])
            st.altair_chart(price + marks, width="stretch")
            st.dataframe(with_local_times(b.iloc[::-1].head(50), TZ), hide_index=True,
                         width="stretch", height=220)

    st.subheader("Orders")
    o = D.in_view(D.orders(DB, bot), VIEW)
    if o.empty:
        st.write("No orders sent yet.")
    else:
        st.dataframe(with_local_times(o.drop(columns=["bot"]), TZ), hide_index=True, width="stretch")

    st.subheader("Problems: rejections, blocks and warnings")
    p = hide_other_view(D.problems(DB, bot))
    if p.empty:
        st.success("None recorded.")
    else:
        st.dataframe(with_local_times(p[["ts", "level", "kind", "details"]], TZ), hide_index=True,
                     width="stretch")

    mb = D.macro_blocks(DB, bot)
    if not mb.empty:
        st.subheader("Trades skipped by macro filters")
        st.caption("Entry signals a macro filter vetoed (carry, dollar trend, COT crowding, news), with the reason.")
        st.dataframe(with_local_times(mb, TZ), hide_index=True, width="stretch")

    st.subheader("Closed trades")
    if t.empty:
        st.write("None yet.")
    else:
        st.dataframe(with_local_times(t.iloc[::-1].drop(columns=["bot"]), TZ), hide_index=True,
                     width="stretch")

    if st.session_state.get("cleared"):
        st.success(st.session_state["cleared"])
    paper_ids = D.paper_results(DB, bot)
    if paper_ids:
        cleanup(bot, len(paper_ids))

    with st.expander("Full event log"):
        kinds = st.multiselect("Only these events", sorted(
            set(D.events(DB, bot, limit=2000)["kind"])), key="ev_kinds")
        ev = hide_other_view(D.events(DB, bot, kinds=kinds or None, limit=500))
        st.dataframe(with_local_times(ev[["ts", "level", "kind", "details"]], TZ), hide_index=True,
                     width="stretch")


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
    with st.expander(f"🧹 Clear old paper and synthetic results ({n} finished orders)"):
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
    if st.button("▶ Start", key=f"{key}_start", type="primary", disabled=not ok):
        try:
            run = manager().start(cmd)
            st.toast(f"Started {run.label} (pid {run.pid})")
        except CommandError as e:
            st.error(str(e))


@st.fragment(run_every=REFRESH or None)
def runs_panel() -> None:
    mgr = manager()
    runs = mgr.runs()
    st.subheader("Bots started from here")
    if not runs:
        st.write("None yet.")
        return
    for r in runs:
        with st.container(border=True):
            a, b, c = st.columns([5, 2, 2])
            a.markdown(f"{'🟢 running' if r.running else '⚫ stopped'} · **{r.label}** · pid {r.pid}")
            a.caption(f"`{r.command}` · started {local(r.started, TZ)}"
                      + (f" · stopped {local(r.stopped, TZ)}" if r.stopped else "")
                      + (f" · exit code {r.exit_code}" if r.exit_code is not None else ""))
            if r.running and b.button("■ Stop", key=f"stop_{r.id}"):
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


with tab_ctl:
    st.caption("Starts the same scripts you run in a terminal, in this folder, so they read "
               "`.env` themselves. Stop works like Ctrl+C: open positions keep their stop orders "
               "at the broker. The real-money server (`--live`) is deliberately not available here.")
    fx, fu = st.columns(2)
    with fx.container(border=True):
        st.subheader("Forex bot")
        pairs = st.text_input("Pairs (comma separated)", "EUR_USD", key="fx_pairs")
        f1, f2 = st.columns(2)
        fx_strat = f1.selectbox("Strategy", FOREX_STRATEGIES, index=FOREX_STRATEGIES.index("hybrid"),
                                key="fx_strat")
        fx_mode = f2.selectbox("Mode", ["paper, synthetic data", "paper, live OANDA prices",
                                        "OANDA practice account"], key="fx_mode")
        f3, f4, f5 = st.columns(3)
        gran = f3.selectbox("Bar size", GRANULARITIES, index=GRANULARITIES.index("M15"), key="fx_gran")
        fx_days = f4.number_input("Synthetic days", 1, 3650, 30, key="fx_days",
                                  disabled=fx_mode != "paper, synthetic data")
        fx_bal = f5.number_input("Paper balance", 1000.0, 1e8, 100_000.0, step=1000.0, format="%.0f", key="fx_bal",
                                 disabled=fx_mode == "OANDA practice account")
        broker = "oanda" if fx_mode == "OANDA practice account" else "paper"
        data = "synthetic" if fx_mode == "paper, synthetic data" else "oanda"
        fx_db = st.text_input("Database", FOREX_DBS[(broker, data)], key=f"fx_db_{broker}_{data}",
                              help="each mode has its own file so paper results never mix with OANDA's")
        if broker == "oanda":
            st.info("Sends real orders to your OANDA **practice** account.")
        start_ui(lambda: forex_command(pairs, fx_strat, broker, data, gran, fx_days, fx_bal, fx_db), "fx")
    with fu.container(border=True):
        st.subheader("Futures bot")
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

    with st.expander("🛑 Kill switch: flatten, cancel and halt"):
        st.write("Stops the bot if it was started here, then runs the script with `--kill`: it "
                 "closes every position the bot holds at the broker, cancels its orders and puts it "
                 "in `halted`. Use it when something is wrong, not to end a normal session.")
        k1, k2 = st.columns(2)
        kind = k1.radio("Bot", ["forex (OANDA practice)", "futures (IB Gateway)"], key="k_kind")
        target = k2.text_input("Pair / symbol", "EUR_USD" if kind.startswith("forex") else "MES", key="k_sym")
        confirm = st.text_input("Type KILL to confirm", key="k_confirm")
        if st.button("Run kill switch", disabled=confirm != "KILL", type="primary"):
            try:
                cmd = (forex_command(target, broker="oanda", kill=True) if kind.startswith("forex")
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
    reports = D.list_reports(WORKDIR)
    if not reports:
        st.info("No reports yet. Make one with "
                "`python backtest_report.py --pair EUR_USD --timeframes M15,M5`; "
                "it is saved in `reports/`.")
    else:
        name = st.selectbox("Report", [p.name for p in reports],
                            format_func=lambda n: f"{n}  ({local(datetime.fromtimestamp((WORKDIR / 'reports' / n).stat().st_mtime, timezone.utc), TZ)})")
        path = WORKDIR / "reports" / name
        html = path.read_text(encoding="utf-8", errors="replace")
        st.download_button("Download to open in its own tab", html, file_name=name, mime="text/html")
        # Reports are files this project generated itself, so embedding them is safe.
        if hasattr(st, "iframe"):
            st.iframe(path, height=1100)
        else:                                   # Streamlit older than 1.5x
            import streamlit.components.v1 as components
            components.html(html, height=1100, scrolling=True)
