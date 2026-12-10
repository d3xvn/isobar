"""Score reference forecasts on the 2020 test year at 64x32, the protocol isobar is judged by.

    uv run prep.py --years 2020 2021 && uv run baselines.py

Every forecast is initialised at 00/12 UTC through 2020 and verified against ERA5. IFS HRES is
scored against ERA5 too (WeatherBench 2's website scores it against its own analysis), so all
rows here are like-for-like. Pangu-Weather and GraphCast were trained at 0.25° and are
regridded to 64x32 by WeatherBench 2: they're reference points, not same-resolution rivals.
"""

import json
import os

import numpy as np

from isobar.data import CHANNELS, CLIMATOLOGY, HEADLINE, index, load, open_fields, open_zarr, source
from isobar.metrics import acc, rmse

INITS = np.arange(np.datetime64("2020-01-01T00"), np.datetime64("2021-01-01T00"), np.timedelta64(12, "h"))
LEADS_H = [24, 72, 120, 168, 240]
LEADS = np.array(LEADS_H, "timedelta64[h]")

WB2 = "gs://weatherbench2/datasets/"
MODELS = {
    "IFS HRES": "hres/2016-2022-0012-64x32_equiangular_conservative.zarr",
    "Pangu-Weather": "pangu/2018-2022_0012_64x32_equiangular_conservative.zarr",
    "GraphCast": "graphcast/2020/date_range_2019-11-16_2021-02-01_12_hours-64x32_equiangular_conservative.zarr",
    "Keisler (2022)": "keisler/2020-64x32_equiangular_conservative.zarr",
    "FuXi": "fuxi/2020-64x32_equiangular_conservative.zarr",
}


def valid_times():
    return INITS[:, None] + LEADS[None, :]


def climatology_at(t: np.ndarray) -> np.ndarray:
    ds = open_zarr(CLIMATOLOGY)
    clim = load(ds, HEADLINE)  # (hour, dayofyear, lat, lon, ch)
    hour_ax = list(ds[source(HEADLINE[0])[0]].dims).index("hour")
    if hour_ax != 0:
        clim = np.swapaxes(clim, 0, 1)
    tt = t.astype("datetime64[h]")
    doy = (tt.astype("datetime64[D]") - tt.astype("datetime64[Y]")).astype(int)
    hour = (tt - tt.astype("datetime64[D]")).astype(int) // 6
    return clim[hour, doy]


def lead_hours(ds) -> np.ndarray:
    """Some WB2 stores decode prediction_timedelta as timedeltas, others as plain hours."""
    v = ds.prediction_timedelta.values
    return v / np.timedelta64(1, "h") if np.issubdtype(v.dtype, np.timedelta64) else v


def model_forecast(path: str) -> np.ndarray:
    cache = os.path.join("data", "baselines", path.split("/")[0] + ".npy")
    if os.path.exists(cache):
        return np.load(cache)
    fc = fetch_forecast(path)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.save(cache, fc)
    return fc


def fetch_forecast(path: str) -> np.ndarray:
    ds = open_zarr(WB2 + path)
    ds = ds.isel(prediction_timedelta=[list(lead_hours(ds)).index(h) for h in LEADS_H])
    have = np.isin(INITS.astype("datetime64[ns]"), ds.time.values)
    fc = np.full(valid_times().shape + (32, 64, len(HEADLINE)), np.nan, np.float32)
    for k, ch in enumerate(HEADLINE):
        name, lev = source(ch)
        if name not in ds or (lev is not None and lev not in ds.level.values):
            continue
        a = load(ds, [ch], time=INITS[have].astype("datetime64[ns]"))[..., 0]
        dims = [d for d in ds[name].dims if d not in ("level",)]
        if dims.index("time") > dims.index("prediction_timedelta"):
            a = np.swapaxes(a, 0, 1)
        fc[have, ..., k] = a
    return fc


def main():
    fields = open_fields()
    cols = [CHANNELS.index(c) for c in HEADLINE]
    truth = fields[index(valid_times())][..., cols]
    assert np.isfinite(truth).all() and np.abs(truth).sum((2, 3, 4)).min() > 0, (
        "ERA5 truth for 2020-2021 is missing; run `uv run prep.py --years 2020 2021`"
    )
    clim = climatology_at(valid_times())

    forecasts = {
        "Persistence": np.broadcast_to(fields[index(INITS)][:, None][..., cols], truth.shape),
        "Climatology": clim,
    }
    for name, path in MODELS.items():
        print(f"loading {name}", flush=True)
        forecasts[name] = model_forecast(path)

    results = {}
    for name, fc in forecasts.items():
        r, a = rmse(fc, truth), acc(fc, truth, clim)
        results[name] = {
            ch: {"rmse": dict(zip(LEADS_H, r[:, k].tolist())), "acc": dict(zip(LEADS_H, a[:, k].tolist()))}
            for k, ch in enumerate(HEADLINE)
        }

    os.makedirs("results", exist_ok=True)
    with open("results/baselines.json", "w") as f:
        json.dump(results, f, indent=1)

    units = {"z500": "m²/s²", "t850": "K", "t2m": "K", "u10": "m/s"}
    lines = [
        "# Baselines: 2020, 64x32, verified against ERA5",
        "",
        f"{len(INITS)} forecasts initialised at 00/12 UTC. Latitude-weighted RMSE (lower is better),",
        "anomaly correlation in brackets (higher is better). Days are lead times.",
    ]
    for k, ch in enumerate(HEADLINE):
        lines += ["", f"## {ch.upper()} ({units[ch]})", ""]
        lines += ["| Model | " + " | ".join(f"Day {h // 24}" for h in LEADS_H) + " |"]
        lines += ["|---|" + "---|" * len(LEADS_H)]
        for name in forecasts:
            cells = []
            for h in LEADS_H:
                rv, av = results[name][ch]["rmse"][h], results[name][ch]["acc"][h]
                score = "—" if np.isnan(rv) else f"{rv:.{0 if ch == 'z500' else 2}f}"
                cells.append(score if np.isnan(av) else f"{score} ({av:.3f})")
            label = name
            missing = int(np.isnan(forecasts[name][:, :, 0, 0, k]).any(axis=1).sum())
            if 0 < missing < len(INITS):
                label += f" ({len(INITS) - missing} of {len(INITS)} forecasts available)"
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    with open("results/baselines.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
