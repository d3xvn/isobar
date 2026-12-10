"""WeatherBench 2 deterministic scores on the 64x32 grid.

Forecasts and targets are (init, lead, lat, lon, channel). RMSE averages the area-weighted
squared error over space and init times before the square root, as WeatherBench 2 does.
Init times where a forecast is missing (NaN) are left out of the average.
"""

import numpy as np

from isobar.data import LAT

W = np.cos(np.deg2rad(LAT))[:, None, None]
W = W / W.mean()


def rmse(fc: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """(lead, channel)"""
    mse = (W * (fc - truth) ** 2).mean(axis=(2, 3))
    return np.sqrt(nanmean(mse))


def acc(fc: np.ndarray, truth: np.ndarray, clim: np.ndarray) -> np.ndarray:
    """Anomaly correlation against climatology, averaged over init times. (lead, channel)"""
    a, b = fc - clim, truth - clim
    num = (W * a * b).sum(axis=(2, 3))
    den = np.sqrt((W * a * a).sum(axis=(2, 3)) * (W * b * b).sum(axis=(2, 3)))
    with np.errstate(invalid="ignore", divide="ignore"):
        return nanmean(num / den)


def nanmean(x: np.ndarray) -> np.ndarray:
    """Mean over init times, ignoring missing forecasts; NaN where none exist."""
    n = np.isfinite(x).sum(axis=0)
    with np.errstate(invalid="ignore"):
        return np.where(n > 0, np.nansum(x, axis=0) / np.maximum(n, 1), np.nan)
