r"""Measure the time of each transit and fit a linear ephemeris for forecasts.

A transit candidate has a period and an epoch from the period search. To forecast its
transits in a later sector, the period needs an uncertainty, and the search does not
give one. This module measures the mid-time of each transit in the light curve, fits a
straight line through the mid-times against the transit number, and propagates the
covariance of that fit to any later transit. The forecast window is what a follow-up
observation must cover, and a preregistered forecast is the test of a candidate.

:class:`TransitTimer` measures the mid-times. :class:`LinearEphemeris` fits the line,
gives the observed-minus-calculated (O-C) residuals of the mid-times, and forecasts.
All times are in the time base of the light curve that the caller passes: days from
the first point for an episode, or the Barycentric TESS Julian Date (BTJD) for a light
curve with absolute times. A forecast for a later sector needs the absolute times.

References
----------
.. [1] Carter, J. A., Yee, J. C., Eastman, J., Gaudi, B. S., & Winn, J. N. (2008).
   Analytic approximations for transit light-curve observables, uncertainties, and
   covariances. The Astrophysical Journal, 689, 499.
   https://doi.org/10.1086/592321
.. [2] Holman, M. J., & Murray, N. W. (2005). The use of transit timing to detect
   terrestrial-mass extrasolar planets. Science, 307, 1288.
   https://doi.org/10.1126/science.1107822
.. [3] Ivshina, E. S., & Winn, J. N. (2022). TESS transit timing of hundreds of hot
   Jupiters. The Astrophysical Journal Supplement Series, 259, 62. arXiv:2202.03401
.. [4] Kreidberg, L. (2015). batman: BAsic Transit Model cAlculatioN in Python.
   Publications of the Astronomical Society of the Pacific, 127, 1161.
   https://doi.org/10.1086/683602
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from stargazer.baseline import detrend

ROBUST_SIGMA = 1.4826
"""The ratio of the standard deviation to the median absolute deviation for a normal
distribution. It converts a median absolute deviation into a noise estimate."""


@dataclass(frozen=True)
class TransitTime:
    """The measured mid-time of one transit.

    Parameters
    ----------
    epoch : int
        The transit number. Epoch 0 is the transit at the reference epoch that the
        caller gives to :meth:`TransitTimer.measure`; earlier transits have negative
        numbers.
    time : float
        Mid-time, days, in the time base of the light curve.
    error : float
        One-sigma uncertainty of the mid-time, days.
    n_points : int
        Number of data points inside the transit.
    """

    epoch: int
    time: float
    error: float
    n_points: int

    def to_dict(self) -> dict:
        """Return a plain dictionary."""
        return asdict(self)


class TransitTimer:
    r"""Measure the mid-time of each transit of a candidate in a light curve.

    Parameters
    ----------
    detrend_window_days : float
        Savitzky-Golay window, days, see :func:`stargazer.baseline.detrend`. Use the
        window of the search that found the candidate.
    window_durations : float
        Half-width of the data window around each predicted mid-time, in transit
        durations.
    min_points_per_side : int
        In-transit points needed on each side of the predicted mid-time. A transit
        with fewer points on one side, for example one cut by a data gap, has a
        biased mid-time and is left out.
    grid_steps : int
        Number of trial offsets in the coarse search that starts each fit.

    Notes
    -----
    The transit shape comes from one fit of the folded light curve,
    :func:`stargazer.tools.fit_transit`: the radius ratio :math:`k`, the scaled
    semi-major axis :math:`a / R_\star`, the impact parameter :math:`b` and the
    duration :math:`T` (days). For each transit :math:`n` whose window holds data,
    the model is the batman light curve [4]_ of that shape centred on a free
    mid-time :math:`t_n`, times a free level :math:`c` for the local baseline,

    .. math::
       f(t) = c \, m(t - t_n; k, a/R_\star, b)

    fitted by least squares to the detrended flux within ``window_durations``
    durations of the predicted mid-time :math:`t_0 + n P`. Every point has the same
    error, the robust noise of the detrended flux out of transit,
    :math:`\sigma = 1.4826 \times \mathrm{MAD}`. A coarse search over offsets within
    half a duration starts the fit, so an ingress far from the prediction does not
    trap it. The mid-time error is the square root of the first diagonal element of
    :math:`(J^T J)^{-1}` at the solution, scaled by the reduced chi-square when it
    is above one, so red noise widens the error.

    The analytic estimate of Carter et al. [1]_ for a trapezoid in white noise,

    .. math::
       \sigma_{t_c} = \frac{T}{Q} \sqrt{\frac{\tau}{2 T}}, \qquad
       Q = \sqrt{N_T} \, \frac{\delta}{\sigma}

    where :math:`\tau` is the ingress duration (days), :math:`\delta` the depth,
    :math:`N_T` the number of points in transit and :math:`\sigma` the noise of one
    point, is a lower limit for this fit: limb darkening rounds the ingress, and the
    free level and the detrending take part of the information. On 30 synthetic light
    curves of a 3000 ppm, 2.6-hour transit at 1000 ppm noise and 2-minute cadence, the
    reported errors are 1.7 minutes, twice the analytic 1.0, and the scatter of the
    measured mid-times about the truth is 1.8 minutes; the errors divided into the
    deviations have a standard deviation of 1.02.
    """

    def __init__(
        self,
        detrend_window_days: float = 0.75,
        window_durations: float = 1.5,
        min_points_per_side: int = 3,
        grid_steps: int = 41,
    ):
        self._detrend_window_days = detrend_window_days
        self._window_durations = window_durations
        self._min_points_per_side = min_points_per_side
        self._grid_steps = grid_steps

    def measure(
        self, time: np.ndarray, flux: np.ndarray, period: float, t0: float, duration: float
    ) -> list[TransitTime]:
        """Return the mid-time of each transit with enough data, in order of epoch.

        Parameters
        ----------
        time, flux : ndarray
            The light curve, days and normalised flux.
        period : float
            Period of the candidate, days.
        t0 : float
            Epoch of one transit centre, days. It defines epoch 0.
        duration : float
            First guess of the total transit duration, days.

        Returns
        -------
        list of TransitTime
            Empty if no transit has enough points on both sides of its centre.
        """
        from scipy.optimize import least_squares

        from stargazer.inject import TransitTruth, limb_darkening_for_teff, transit_model
        from stargazer.tools import FIT_LIMB_DARKENING_TEFF, fit_transit

        shape = fit_transit(time, flux, period, t0, duration, self._detrend_window_days)
        fit_duration = shape["duration_hours"] / 24.0
        rp_rs, a_rs, b = shape["rp_rs"], shape["a_rs"], shape["impact_parameter"]
        inc_deg = math.degrees(math.acos(min(b / a_rs, 1.0)))
        u1, u2 = limb_darkening_for_teff(FIT_LIMB_DARKENING_TEFF)
        reference = shape["t0"]

        work_time, work_flux = detrend(time, flux, self._detrend_window_days)
        phase = ((work_time - reference + 0.5 * period) % period) - 0.5 * period
        outside = np.abs(phase) > fit_duration
        noise = ROBUST_SIGMA * float(np.median(np.abs(work_flux[outside] - np.median(work_flux[outside]))))
        noise = noise if noise > 0 else float(np.std(work_flux))

        def model(times: np.ndarray, centre: float, level: float) -> np.ndarray:
            truth = TransitTruth(period, centre, rp_rs, a_rs, inc_deg, b, u1, u2, fit_duration, rp_rs**2)
            return level * transit_model(times, truth)

        first = math.ceil((work_time.min() - reference) / period - 0.5)
        last = math.floor((work_time.max() - reference) / period + 0.5)
        offsets = np.linspace(-0.5 * fit_duration, 0.5 * fit_duration, self._grid_steps)
        measured = []
        for epoch in range(first, last + 1):
            predicted = reference + epoch * period
            near = np.abs(work_time - predicted) < self._window_durations * fit_duration
            inside = np.abs(work_time - predicted) < 0.5 * fit_duration
            before = int(np.sum(inside & (work_time < predicted)))
            after = int(np.sum(inside & (work_time > predicted)))
            if min(before, after) < self._min_points_per_side:
                continue
            window_time, window_flux = work_time[near], work_flux[near]

            def residuals(params: np.ndarray, window_time=window_time, window_flux=window_flux) -> np.ndarray:
                return (window_flux - model(window_time, params[0], params[1])) / noise

            chi2_grid = [np.sum(residuals(np.array([predicted + offset, 1.0])) ** 2) for offset in offsets]
            start = np.array([predicted + offsets[int(np.argmin(chi2_grid))], 1.0])
            lower = np.array([predicted - 0.5 * fit_duration, 0.9])
            upper = np.array([predicted + 0.5 * fit_duration, 1.1])
            solution = least_squares(residuals, np.clip(start, lower, upper), bounds=(lower, upper))
            dof = max(len(window_time) - 2, 1)
            scale = max(float(np.sum(solution.fun**2)) / dof, 1.0)
            try:
                covariance = np.linalg.inv(solution.jac.T @ solution.jac) * scale
            except np.linalg.LinAlgError:
                continue
            error = float(np.sqrt(max(covariance[0, 0], 0.0)))
            if not np.isfinite(error) or error <= 0:
                continue
            measured.append(TransitTime(epoch, float(solution.x[0]), error, before + after))
        return measured


@dataclass(frozen=True)
class LinearEphemeris:
    r"""A straight-line ephemeris fitted to measured transit times.

    Parameters
    ----------
    t0 : float
        Mid-time of epoch 0, days.
    period : float
        Period, days.
    t0_error, period_error : float
        One-sigma uncertainties, days.
    covariance : float
        Covariance of ``t0`` and ``period``, days squared.
    chi2 : float
        Chi-square of the mid-times about the line.
    n_transits : int
        Number of mid-times in the fit.

    Notes
    -----
    The mid-time of transit :math:`n` is :math:`T_n = T_0 + n P` for a planet on a
    fixed orbit. With the measured mid-times :math:`T_i`, their errors
    :math:`\sigma_i`, the design matrix :math:`A` with rows :math:`(1, n_i)` and the
    weights :math:`W = \mathrm{diag}(1 / \sigma_i^2)`, the weighted least-squares
    solution and its covariance are

    .. math::
       (T_0, P)^T = (A^T W A)^{-1} A^T W \, T, \qquad C = (A^T W A)^{-1}

    and :math:`C` is multiplied by the reduced chi-square
    :math:`\chi^2 / (N - 2)` when it is above one, so a scatter larger than the
    errors widens the forecast. The forecast of transit :math:`n` has the variance

    .. math::
       \sigma^2(T_n) = \sigma_{T_0}^2 + n^2 \sigma_P^2 + 2 n \, C_{T_0 P}

    and grows linearly with :math:`n` far from the data, which is why a forecast for
    a sector a year later needs the period error [3]_. The O-C residual
    :math:`T_i - (T_0 + n_i P)` is the observed time minus the calculated time; a
    second planet that perturbs the orbit shows as a pattern in the residuals [2]_.
    """

    t0: float
    period: float
    t0_error: float
    period_error: float
    covariance: float
    chi2: float
    n_transits: int

    @classmethod
    def fit(cls, times: Sequence[TransitTime]) -> LinearEphemeris:
        """Fit the ephemeris to two or more transit times.

        Parameters
        ----------
        times : sequence of TransitTime

        Returns
        -------
        LinearEphemeris

        Raises
        ------
        ValueError
            If fewer than two distinct epochs are given.
        """
        epochs = np.array([entry.epoch for entry in times], dtype=float)
        if len(set(epochs.tolist())) < 2:
            raise ValueError("a linear ephemeris needs transit times at two or more epochs")
        mid_times = np.array([entry.time for entry in times])
        weights = 1.0 / np.array([entry.error for entry in times]) ** 2
        design = np.column_stack([np.ones_like(epochs), epochs])
        normal = design.T @ (design * weights[:, None])
        covariance = np.linalg.inv(normal)
        params = covariance @ (design.T @ (weights * mid_times))
        chi2 = float(np.sum(weights * (mid_times - design @ params) ** 2))
        dof = len(times) - 2
        if dof > 0:
            covariance = covariance * max(chi2 / dof, 1.0)
        return cls(
            t0=float(params[0]),
            period=float(params[1]),
            t0_error=float(np.sqrt(covariance[0, 0])),
            period_error=float(np.sqrt(covariance[1, 1])),
            covariance=float(covariance[0, 1]),
            chi2=chi2,
            n_transits=len(times),
        )

    def predict(self, epoch: int) -> tuple[float, float]:
        """Return the mid-time of a transit and its one-sigma error, days."""
        variance = self.t0_error**2 + epoch**2 * self.period_error**2 + 2.0 * epoch * self.covariance
        return self.t0 + epoch * self.period, float(np.sqrt(max(variance, 0.0)))

    def residuals(self, times: Sequence[TransitTime]) -> np.ndarray:
        """Return the O-C residual of each transit time, days."""
        return np.array([entry.time - self.predict(entry.epoch)[0] for entry in times])

    def forecast(self, start: float, end: float) -> list[dict]:
        """Return every transit between two times with its mid-time and error.

        Parameters
        ----------
        start, end : float
            The window to forecast, days, in the time base of the fit.

        Returns
        -------
        list of dict
            ``epoch``, ``time`` and ``error`` (days) of each transit whose predicted
            mid-time lies in the window, in order.
        """
        first = math.ceil((start - self.t0) / self.period)
        last = math.floor((end - self.t0) / self.period)
        windows = []
        for epoch in range(first, last + 1):
            mid_time, error = self.predict(epoch)
            windows.append({"epoch": epoch, "time": mid_time, "error": error})
        return windows

    def to_dict(self) -> dict:
        """Return a plain dictionary."""
        return asdict(self)
