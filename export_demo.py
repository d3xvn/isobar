"""Export sea-level pressure and 2m temperature forecasts for the browser demo.

    uv run export_demo.py checkpoints/d192_r12

Writes demo/data/meta.json and one int16 file per source (ERA5 truth, isobar, and the WB2
reference models), each shaped (case, lead, field, lat, lon) with lead 0 the initial state.
"""

import argparse
import json
import os

import numpy as np

from baselines import MODELS, WB2, lead_hours
from isobar.data import CHANNELS, DATA, LAT, LON, index, load, open_fields, open_zarr, source, stats
from isobar.forecast import rollout
from isobar.model import Stepper, count_params, load as load_model

CASES = [(f"2020-{m:02d}-01T00", f"1 {name} 2020") for m, name in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)]
CASES += [
    ("2020-02-07T00", "Storm Ciara, North Atlantic"),
    ("2020-06-15T00", "Siberian heat wave"),
]
CASES.sort()
LEADS_H = list(range(0, 241, 12))
FIELDS = ["msl", "t2m"]
# int16 encoding: stored = SI * SCALE - OFFSET; decoded value = (stored + ADD) * MUL, in hPa for msl
# and °C for t2m
ENCODE = {"msl": (0.1, 10000, 10000, 0.1), "t2m": (100.0, 27315, 0, 0.01)}  # (SCALE, OFFSET, ADD, MUL)
OPPONENTS = ["GraphCast", "Pangu-Weather", "FuXi", "IFS HRES"]
OUT = "demo/data"


def pack(a: np.ndarray) -> np.ndarray:
    """(case, lead, lat, lon, field) physical -> int16 (case, lead, field, lat, lon); NaN -> -32768"""
    a = np.moveaxis(a, -1, 2).copy()
    for k, f in enumerate(FIELDS):
        scale, offset, _, _ = ENCODE[f]
        a[:, :, k] = a[:, :, k] * scale - offset
    return np.where(np.isfinite(a), np.round(a), -32768).astype(np.int16)


def fetch(name: str, inits: np.ndarray, truth0: np.ndarray) -> np.ndarray:
    ds = open_zarr(WB2 + MODELS[name])
    hours = list(lead_hours(ds))
    ds = ds.isel(prediction_timedelta=[hours.index(h) for h in LEADS_H[1:]])
    a = load(ds, FIELDS, time=inits.astype("datetime64[ns]"))
    dims = list(ds[source("msl")[0]].dims)
    if dims.index("time") > dims.index("prediction_timedelta"):
        a = np.swapaxes(a, 0, 1)
    return np.concatenate([truth0[:, None], a], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    inits = np.array([c[0] for c in CASES], "datetime64[h]")
    fields = open_fields()
    cols = [CHANNELS.index(f) for f in FIELDS]
    valid = inits[:, None] + np.array(LEADS_H, "timedelta64[h]")
    truth = fields[index(valid)][..., cols]
    sources = {"ERA5": truth}

    model = load_model(args.checkpoint)
    stepper = Stepper(stats(), np.load(os.path.join(DATA, "constants.npy")))
    fc = rollout(model, stepper, fields, index(inits), [h // 6 for h in LEADS_H[1:]], FIELDS)
    sources["Isobar"] = np.concatenate([truth[:, :1], fc], axis=1)

    for name in OPPONENTS:
        print(f"fetching {name}", flush=True)
        sources[name] = fetch(name, inits, truth[:, 0])

    params = {"Isobar": count_params(model), "GraphCast": 36.7e6}
    meta = {
        "cases": [{"init": c[0], "label": c[1]} for c in CASES],
        "leads": LEADS_H,
        "fields": FIELDS,
        "decode": {f: {"add": ENCODE[f][2], "mul": ENCODE[f][3]} for f in FIELDS},
        "lat": LAT.tolist(),
        "lon": LON.tolist(),
        "sources": {},
    }
    for name, a in sources.items():
        fname = name.lower().replace(" ", "_").replace("-", "_") + ".bin"
        pack(a).tofile(os.path.join(OUT, fname))
        missing = int(np.isnan(a[:, 1:, 0, 0, 0]).any(axis=1).sum())
        meta["sources"][name] = {"file": fname, "params": params.get(name), "missing_cases": missing}
        print(f"{name}: {a.shape} missing cases {missing}")
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    main()
