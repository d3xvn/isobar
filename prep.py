"""Download ERA5 64x32 from WeatherBench 2 into data/era5_64x32.npy (float32 memmap, ~19GB).

    uv run prep.py                      # every year, then training statistics
    uv run prep.py --years 2019 2020 2021   # just the test period, enough to score the weights

Resumable: finished years are recorded in data/prep.json and skipped on rerun.
"""

import argparse
import json
import os
import shutil
import time

import numpy as np

from isobar.data import (
    CHANNELS,
    CONSTANTS,
    DATA,
    END,
    ERA5,
    START,
    TRAIN_END,
    index,
    load,
    open_zarr,
    times,
)

FIELDS = os.path.join(DATA, "era5_64x32.npy")
DONE = os.path.join(DATA, "prep.json")


def open_out():
    shape = (len(times()), 32, 64, len(CHANNELS))
    if os.path.exists(FIELDS):
        out = np.load(FIELDS, mmap_mode="r+")
        assert out.shape == shape, f"{FIELDS} has shape {out.shape}, expected {shape}"
        return out
    return np.lib.format.open_memmap(FIELDS, mode="w+", dtype=np.float32, shape=shape)


def write_stats(out):
    """Mean/std of each channel and std of its 6-hour change, over the training years only."""
    n = int(index(TRAIN_END))
    s, ss, ds, dss, nd = (np.zeros(len(CHANNELS)) for _ in range(5))
    for i in range(0, n, 2000):
        x = np.asarray(out[i : min(i + 2001, n)], np.float64)
        body = x[: min(2000, n - i)]
        s += body.sum((0, 1, 2))
        ss += (body**2).sum((0, 1, 2))
        d = np.diff(x, axis=0)
        ds += d.sum((0, 1, 2))
        dss += (d**2).sum((0, 1, 2))
        nd += d.shape[0]
    cells = 32 * 64
    mean = s / (n * cells)
    dmean = ds / (nd * cells)
    st = {
        "channels": CHANNELS,
        "mean": mean.tolist(),
        "std": np.sqrt(ss / (n * cells) - mean**2).tolist(),
        "diff_std": np.sqrt(dss / (nd * cells) - dmean**2).tolist(),
    }
    with open(os.path.join(DATA, "stats.json"), "w") as f:
        json.dump(st, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="*")
    args = ap.parse_args()
    years = args.years or list(range(START.astype(object).year, END.astype(object).year + 1))

    os.makedirs(DATA, exist_ok=True)
    ds = open_zarr(ERA5)
    out = open_out()
    done = set(json.load(open(DONE))) if os.path.exists(DONE) else set()

    const = os.path.join(DATA, "constants.npy")
    if not os.path.exists(const):
        c = np.stack([ds[v].transpose("latitude", "longitude").values for v in CONSTANTS.values()], -1)
        np.save(const, c.astype(np.float32))

    for y in years:
        if y in done:
            continue
        t0 = time.time()
        lo = max(np.datetime64(f"{y}-01-01T00"), START)
        hi = min(np.datetime64(f"{y}-12-31T18"), END)
        x = load(ds, CHANNELS, time=slice(lo, hi))
        i, j = index(lo), index(hi) + 1
        assert x.shape[0] == j - i, f"{y}: got {x.shape[0]} steps, expected {j - i}"
        assert np.isfinite(x).all(), f"{y}: non-finite values"
        out[i:j] = x
        out.flush()
        done.add(y)
        with open(DONE, "w") as f:
            json.dump(sorted(done), f)
        print(f"{y}: {j - i} steps in {time.time() - t0:.0f}s", flush=True)

    train_years = range(START.astype(object).year, TRAIN_END.astype(object).year)
    if all(y in done for y in train_years):
        write_stats(out)
        print("wrote data/stats.json")
    elif not os.path.exists(os.path.join(DATA, "stats.json")):
        shutil.copy("weights/stats.json", os.path.join(DATA, "stats.json"))
        print("training years not downloaded: copied the released weights/stats.json")


if __name__ == "__main__":
    main()
