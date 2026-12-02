"""Local web dashboard for the live bots (Milestone 4.5).

Launch it with ``python run_dashboard.py`` from ``trade-backtest-engine/``.

* ``data``      read-only queries of a bot's SQLite state file
* ``processes`` start and stop bot scripts as child processes
* ``launch``    tiny wrapper that lets the dashboard stop a bot cleanly
* ``app``       the Streamlit page itself

The dashboard never writes to a bot's database: it opens SQLite read-only,
so it cannot corrupt state or race the bot. It never reads ``.env``; the bot
scripts it starts load their own credentials, exactly as from the terminal.
"""
