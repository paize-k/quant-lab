import numpy as np
import pandas as pd

from quant_lab.core.overfit import deflated_sharpe, expected_max_sharpe, pbo, probabilistic_sharpe


def test_expected_max_sharpe_grows_with_trials():
    assert expected_max_sharpe(1, 0.01) == 0.0
    assert 0 < expected_max_sharpe(10, 0.01) < expected_max_sharpe(1000, 0.01)


def test_psr_high_for_real_edge_low_for_noise():
    rng = np.random.default_rng(0)
    assert probabilistic_sharpe(rng.normal(0.002, 0.01, 2000)) > 0.99
    assert probabilistic_sharpe(rng.normal(-0.002, 0.01, 2000)) < 0.01


def test_deflated_sharpe_punishes_picking_the_luckiest_of_many():
    rng = np.random.default_rng(1)
    trials = rng.normal(0, 0.01, (500, 200))            # 200 settings, no edge at all
    srs = trials.mean(0) / trials.std(0, ddof=1)
    best = trials[:, int(np.argmax(srs))]
    assert probabilistic_sharpe(best) > 0.9                 # naive: looks great
    assert deflated_sharpe(best, srs).probability < 0.5     # deflated: luck


def test_pbo_noise_vs_real_edge():
    rng = np.random.default_rng(2)
    noise = pd.DataFrame(rng.normal(0, 0.01, (1000, 20)))
    assert 0.3 < pbo(noise) < 0.7
    edge = noise.copy()
    edge[0] += 0.003                                        # one setting genuinely better
    assert pbo(edge) < 0.1
