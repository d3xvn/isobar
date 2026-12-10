"""Score a trained checkpoint on the 2020 test year, alongside results/baselines.json.

    uv run evaluate.py checkpoints/gab
"""

import argparse
import json
import os

import numpy as np

from baselines import INITS, LEADS_H, climatology_at, valid_times
from isobar.data import CHANNELS, DATA, HEADLINE, index, open_fields, stats
from isobar.forecast import rollout
from isobar.metrics import acc, rmse
from isobar.model import Stepper, count_params, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    args = ap.parse_args()

    fields = open_fields()
    cols = [CHANNELS.index(c) for c in HEADLINE]
    truth = fields[index(valid_times())][..., cols]
    clim = climatology_at(valid_times())
    stepper = Stepper(stats(), np.load(os.path.join(DATA, "constants.npy")))
    with open("results/baselines.json") as f:
        table = json.load(f)

    for path in args.checkpoints:
        model = load(path)
        fc = rollout(model, stepper, fields, index(INITS), [h // 6 for h in LEADS_H], HEADLINE)
        r, a = rmse(fc, truth), acc(fc, truth, clim)
        name = f"isobar {os.path.basename(path)} ({count_params(model) / 1e6:.2f}M)"
        table[name] = {
            ch: {"rmse": dict(zip(map(str, LEADS_H), r[:, k].tolist())), "acc": dict(zip(map(str, LEADS_H), a[:, k].tolist()))}
            for k, ch in enumerate(HEADLINE)
        }
        os.makedirs("results", exist_ok=True)
        with open(f"results/eval_{os.path.basename(path)}.json", "w") as f:
            json.dump(table[name], f, indent=1)

    for ch in HEADLINE:
        print(f"\n{ch.upper()} RMSE (ACC)")
        print(f"{'':34s}" + "".join(f"{'day ' + str(h // 24):>16s}" for h in LEADS_H))
        for name, res in table.items():
            cells = []
            for h in map(str, LEADS_H):
                rv, av = res[ch]["rmse"][h], res[ch]["acc"][h]
                score = "—" if np.isnan(rv) else f"{rv:.{0 if ch == 'z500' else 2}f}"
                cells.append(score if np.isnan(av) else f"{score} ({av:.3f})")
            print(f"{name[:34]:34s}" + "".join(f"{c:>16s}" for c in cells))


if __name__ == "__main__":
    main()
