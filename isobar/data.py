"""ERA5 at 5.625° (64x32) from WeatherBench 2: channel layout and local storage.

Fields are stored as float32 (time, lat, lon, channel), latitude ascending from -87.19°,
longitude from 0° eastward, 6-hourly from START.
"""

import json
import os

import numpy as np
import xarray as xr

ERA5 = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr"
CLIMATOLOGY = (
    "gs://weatherbench2/datasets/era5-hourly-climatology/1990-2019_6h_64x32_equiangular_conservative.zarr"
)
GCS = {"token": "anon"}

LEVELS = [50, 250, 500, 600, 700, 850, 925]
ATMOS = {
    "z": "geopotential",
    "t": "temperature",
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
    "q": "specific_humidity",
}
SURFACE = {
    "t2m": "2m_temperature",
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
    "msl": "mean_sea_level_pressure",
}
CONSTANTS = {"lsm": "land_sea_mask", "orog": "geopotential_at_surface"}

CHANNELS = [f"{k}{lev}" for k in ATMOS for lev in LEVELS] + list(SURFACE)
HEADLINE = ["z500", "t850", "t2m", "u10"]

LAT = np.linspace(-87.1875, 87.1875, 32)
LON = np.arange(64) * 5.625

STEP = np.timedelta64(6, "h")
START = np.datetime64("1979-01-01T00")
END = np.datetime64("2021-01-10T18")  # 2020 test forecasts verify up to 10 days past year end
TRAIN_END = np.datetime64("2018-01-01T00")
VAL_END = np.datetime64("2020-01-01T00")

DATA = "data"


def source(ch: str) -> tuple[str, int | None]:
    """WeatherBench 2 variable name and pressure level (None for surface) of a channel."""
    if ch in SURFACE:
        return SURFACE[ch], None
    for k, name in ATMOS.items():
        if ch.startswith(k) and ch[len(k) :].isdigit():
            return name, int(ch[len(k) :])
    raise KeyError(ch)


def open_zarr(path: str) -> xr.Dataset:
    return xr.open_zarr(path, storage_options=GCS, chunks=None)


def load(ds: xr.Dataset, chs: list[str], **sel) -> np.ndarray:
    """Channels as float32 (..., lat, lon, channel), reading each WB2 variable once.

    Leading dims follow the dataset (e.g. time, or time x prediction_timedelta).
    """
    by_var: dict[str, list[int | None]] = {}
    for c in chs:
        name, lev = source(c)
        by_var.setdefault(name, []).append(lev)
    planes = {}
    for name, levs in by_var.items():
        da = ds[name].sel(**sel)
        if levs[0] is not None:
            da = da.sel(level=levs).transpose(..., "level", "latitude", "longitude")
        else:
            da = da.transpose(..., "latitude", "longitude")
        a = da.values.astype(np.float32)
        for i, lev in enumerate(levs):
            planes[(name, lev)] = a if lev is None else a[..., i, :, :]
    return np.stack([planes[source(c)] for c in chs], -1)


def times() -> np.ndarray:
    return np.arange(START, END + STEP, STEP)


def index(t) -> np.ndarray:
    return ((np.asarray(t, "datetime64[h]") - START) // STEP).astype(np.int64)


def open_fields(mode: str = "r") -> np.ndarray:
    return np.load(os.path.join(DATA, "era5_64x32.npy"), mmap_mode=mode)


def stats() -> dict:
    """Per-channel mean/std of fields and std of 6-hour differences, from the training years."""
    with open(os.path.join(DATA, "stats.json")) as f:
        return json.load(f)
