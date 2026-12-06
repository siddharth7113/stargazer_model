"""Unit tests for stargazer.timing: transit mid-times, the linear ephemeris and its forecast."""

import numpy as np
import pytest

from stargazer.inject import inject, make_truth
from stargazer.timing import LinearEphemeris, TransitTime, TransitTimer

STAR = {"teff": 5500.0, "logg": 4.45, "radius_rsun": 0.95, "tmag": 10.0, "mass_msun": 0.95}
CADENCE = 2.0 / 1440.0


def _light_curve(seed, noise=1e-3, days=27.0):
    """A 2-minute light curve with a 3000 ppm transit every 3 days and white noise."""
    truth = make_truth(period=3.0, t0=1.3, depth=0.003, b=0.3, star=STAR)
    time = np.arange(0.0, days, CADENCE)
    rng = np.random.default_rng(seed)
    return time, inject(time, 1.0 + noise * rng.standard_normal(len(time)), truth), truth


def test_measured_errors_match_the_scatter_of_the_mid_times():
    """A forecast is only as honest as its errors: over 20 noise draws the deviations of the measured
    mid-times from the truth, each divided by its reported error, must have a standard deviation near one.
    """
    pulls = []
    for seed in range(20):
        time, flux, truth = _light_curve(seed)
        for entry in TransitTimer().measure(time, flux, 3.001, 1.31, 0.12):
            pulls.append((entry.time - (truth.t0 + entry.epoch * truth.period)) / entry.error)
    assert len(pulls) == 180
    assert 0.8 < np.std(pulls) < 1.25 and abs(np.mean(pulls)) < 0.25


def test_a_transit_cut_by_a_gap_is_left_out():
    """A transit with data on one side of its centre only gives a biased mid-time, so it must not be
    measured; the other transits are.
    """
    time, flux, truth = _light_curve(0)
    centre = truth.t0 + 2 * truth.period
    keep = ~((time > centre - 0.01) & (time < centre + 0.5))
    epochs = [entry.epoch for entry in TransitTimer().measure(time[keep], flux[keep], 3.0, 1.3, 0.12)]
    assert 2 not in epochs and len(epochs) == 8


def test_epochs_count_from_the_given_transit():
    """Epoch 0 is the transit at the given t0, so a t0 in the middle of the data gives negative epochs
    before it.
    """
    time, flux, _ = _light_curve(0)
    epochs = [entry.epoch for entry in TransitTimer().measure(time, flux, 3.0, 13.3, 0.12)]
    assert epochs == list(range(-4, 5))


def test_ephemeris_recovers_the_line_through_exact_times():
    """Mid-times on an exact line give that line back, with a chi-square of zero."""
    times = [TransitTime(epoch, 1.3 + 3.0 * epoch, 1e-3, 50) for epoch in range(5)]
    ephemeris = LinearEphemeris.fit(times)
    assert ephemeris.t0 == pytest.approx(1.3) and ephemeris.period == pytest.approx(3.0)
    assert ephemeris.chi2 == pytest.approx(0.0, abs=1e-12)


def test_two_times_give_the_textbook_period_error():
    """With two mid-times n epochs apart the period error is sqrt(2) sigma / n, the error of a difference."""
    times = [TransitTime(0, 1.0, 0.002, 50), TransitTime(10, 31.0, 0.002, 50)]
    ephemeris = LinearEphemeris.fit(times)
    assert ephemeris.period_error == pytest.approx(np.sqrt(2.0) * 0.002 / 10.0)


def test_scatter_above_the_errors_widens_the_ephemeris():
    """If the mid-times scatter more than their errors say, the covariance grows by the reduced chi-square,
    so the forecast does not claim a precision the data do not have.
    """
    offsets = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0]) * 0.01
    exact = [TransitTime(epoch, 3.0 * epoch, 0.001, 50) for epoch in range(6)]
    noisy = [TransitTime(epoch, 3.0 * epoch + offsets[epoch], 0.001, 50) for epoch in range(6)]
    assert LinearEphemeris.fit(noisy).period_error > 5 * LinearEphemeris.fit(exact).period_error


def test_forecast_error_grows_with_the_epoch():
    """Far from the data the forecast error grows by the period error for each orbit, so a transit a year
    later has a much wider window than one in the observed sector.
    """
    times = [TransitTime(epoch, 1.0 + 3.0 * epoch, 0.002, 50) for epoch in range(9)]
    ephemeris = LinearEphemeris.fit(times)
    near, far = ephemeris.predict(4)[1], ephemeris.predict(120)[1]
    assert far > 20 * near
    assert far == pytest.approx(116 * ephemeris.period_error, rel=0.05)


def test_forecast_lists_the_transits_inside_the_window():
    """A forecast for a window returns each transit whose predicted mid-time lies in it, in order."""
    ephemeris = LinearEphemeris(1.0, 3.0, 0.001, 0.0001, 0.0, 0.0, 9)
    windows = ephemeris.forecast(100.0, 110.0)
    assert [window["epoch"] for window in windows] == [33, 34, 35, 36]
    assert windows[0]["time"] == pytest.approx(100.0)


def test_one_epoch_is_refused():
    """A line through one point has no period, so the fit must refuse it instead of returning nonsense."""
    with pytest.raises(ValueError):
        LinearEphemeris.fit([TransitTime(0, 1.0, 0.001, 50), TransitTime(0, 1.001, 0.001, 50)])
