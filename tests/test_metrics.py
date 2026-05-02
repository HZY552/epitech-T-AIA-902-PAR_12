import numpy as np

from src.benchmarking.metrics import compute_metrics, smooth_curve, cumulative_mean


def test_compute_metrics_success_rate_uses_positive_reward():
    rewards = [10, -5, 8, -200, 3]
    steps = [13, 200, 14, 200, 15]
    times = [0.001, 0.05, 0.001, 0.05, 0.001]
    m = compute_metrics("test", rewards, steps, times, max_steps=500)
    assert m.n_episodes == 5
    assert m.success_rate == 0.6  # rewards > 0: indices 0, 2, 4
    assert m.mean_reward == np.mean(rewards)
    assert m.mean_steps == np.mean(steps)


def test_compute_metrics_full_failure():
    m = compute_metrics("test", [-100, -50, -200], [200, 200, 200], [0.01] * 3, max_steps=500)
    assert m.success_rate == 0.0


def test_smooth_curve_window():
    x = list(range(100))
    smoothed = smooth_curve(x, window=10)
    assert len(smoothed) == 91
    # first smoothed value = average of x[0..9] = 4.5
    np.testing.assert_allclose(smoothed[0], 4.5)


def test_smooth_curve_short_input():
    smoothed = smooth_curve([1, 2, 3], window=10)
    # window auto-shrinks; output is non-empty
    assert len(smoothed) >= 1


def test_cumulative_mean():
    cm = cumulative_mean([2, 4, 6])
    np.testing.assert_allclose(cm, [2.0, 3.0, 4.0])
