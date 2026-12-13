import numpy as np

from quant_lab.research import trade_memory as M


def test_memory_only_uses_closed_trades_and_finds_neighbours():
    # trades alternate between two clusters; cluster A always wins, cluster B always loses
    n = 300
    X = np.where((np.arange(n) % 2 == 0)[:, None], 1.0, -1.0) + np.random.default_rng(0).normal(0, 0.01, (n, 2))
    r = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    entry = np.arange(n) * 10
    exit_ = entry + 5
    s = M.knn_scores(X, r, entry, exit_, k=10, warmup=50)
    assert np.isnan(s[:50]).all()
    assert (s[50:][r[50:] > 0] == 1.0).all() and (s[50:][r[50:] < 0] == -1.0).all()


def test_open_trades_are_not_in_memory():
    r = np.ones(60)
    entry = np.arange(60)
    exit_ = np.full(60, 1_000)          # nothing closes until the very end
    s = M.knn_scores(np.zeros((60, 1)), r, entry, exit_, k=5, warmup=10)
    assert np.isnan(s).all()


def test_shuffled_memory_breaks_the_link():
    n = 400
    X = np.where((np.arange(n) % 2 == 0)[:, None], 1.0, -1.0)
    r = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    entry = np.arange(n) * 10
    s = M.knn_scores(X, r, entry, entry + 5, k=20, warmup=50, rng=np.random.default_rng(1))
    ok = np.isfinite(s)
    assert abs(np.corrcoef(s[ok], r[ok])[0, 1]) < 0.3


def test_recent_scores():
    r = np.r_[np.full(50, -1.0), np.full(50, 1.0)]
    entry = np.arange(100) * 10
    s = M.recent_scores(r, entry, entry + 5, k=5, warmup=20)
    assert s[60] == 1.0 and s[30] == -1.0 and np.isnan(s[10])


def test_trade_stopped_on_its_entry_bar_does_not_see_itself():
    # close-labelled bars: a stop hit inside the entry bar gives exit == entry
    n = 120
    r = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    entry = np.arange(n) * 10
    exit_ = entry.copy()
    s = M.knn_scores(np.zeros((n, 1)), r, entry, exit_, k=1, warmup=1)
    assert np.isnan(s[0])
    rec = M.recent_scores(r, entry, exit_, k=1, warmup=1)
    assert (rec[1:] == r[:-1]).all()      # the previous trade, never the trade itself
