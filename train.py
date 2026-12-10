"""Train Isobar on ERA5 1979-2017; validate on 2018-2019.

    uv run train.py --name gab --samples 2000000
    uv run train.py --name gab_r4 --init checkpoints/gab --rollout 4 --samples 200000 --batch 16 \
      --muon-lr 0.005 --adam-lr 7.5e-4 --warmup 100

The loss is the latitude-weighted MSE of the predicted states, in units of each channel's
6-hour-change standard deviation, averaged over the rollout steps. With --loss-weights graphcast,
channels are weighted as in GraphCast: pressure levels in proportion to pressure, 2m temperature
at 1 and the other surface fields at 0.1.
"""

import argparse
import json
import os
import queue
import threading
import time
from dataclasses import asdict
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map, tree_map_with_path

from isobar.data import CHANNELS, DATA, HEADLINE, LAT, LEVELS, TRAIN_END, source, VAL_END, index, open_fields, stats, times
from isobar.forecast import rollout
from isobar.metrics import rmse
from isobar.model import Config, Isobar, Stepper, count_params, load, save

VAL_LEADS = [4, 12, 20]  # 1, 3 and 5 days


def channel_weights(kind: str) -> np.ndarray:
    if kind == "equal":
        return np.ones(len(CHANNELS), np.float32)
    w = []
    for c in CHANNELS:
        _, lev = source(c)
        w.append(lev / np.mean(LEVELS) if lev is not None else 1.0 if c == "t2m" else 0.1)
    w = np.array(w, np.float32)
    return w / w.mean()


def windows(fields, t, idx, rollout_steps):
    """States from idx-1 to idx+rollout_steps, and the forcing for each step."""
    offs = np.arange(-1, rollout_steps + 1)
    win = fields[idx[:, None] + offs]
    forcing = Stepper.forcing(t[idx[:, None] + np.arange(rollout_steps)])
    return win, forcing


def prefetch(fn, depth=4):
    q = queue.Queue(depth)

    def work():
        while True:
            q.put(fn())

    threading.Thread(target=work, daemon=True).start()
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="isobar")
    ap.add_argument("--samples", type=int, default=2_000_000, help="training windows seen")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--rollout", type=int, default=1)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--adam-lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--loss-weights", choices=["equal", "graphcast"], default="equal")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--decay-frac", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--bias", choices=["none", "static", "gab", "gab_local"], default="gab")
    ap.add_argument("--seed", type=int, help="seeds weight init and data order (unset: random init, data seed 0)")
    ap.add_argument("--init", help="start from a saved checkpoint (path without extension)")
    args = ap.parse_args()
    R = args.rollout
    if args.seed is not None:
        mx.random.seed(args.seed)

    if args.init:
        if os.path.abspath(args.init) == os.path.abspath(f"checkpoints/{args.name}"):
            raise SystemExit("--name must differ from --init, or the starting checkpoint gets overwritten")
        model = load(args.init)
        model.train()
        model.update(tree_map(lambda x: x.astype(mx.float32), model.parameters()))
        cfg = model.cfg
    else:
        cfg = Config(dim=args.dim, layers=args.layers, heads=args.heads, bias=args.bias)
        model = Isobar(cfg)
    print(f"{args.name}: {count_params(model):,} params {asdict(cfg)} init={args.init}", flush=True)

    fields = open_fields()
    t = times()
    n_train = int(index(TRAIN_END))
    v0, v1 = int(index(TRAIN_END)), int(index(VAL_END))
    stepper = Stepper(stats(), np.load(os.path.join(DATA, "constants.npy")))
    dstd = stepper.dstd
    w = np.cos(np.deg2rad(LAT))
    w = mx.array((w / w.mean())[:, None, None].astype(np.float32) * channel_weights(args.loss_weights))

    steps = args.samples // args.batch
    decay_start = int(steps * (1 - args.decay_frac))

    def schedule(base):
        warm = optim.linear_schedule(0.0, base, args.warmup)
        const = optim.linear_schedule(base, base, decay_start - args.warmup)
        decay = optim.linear_schedule(base, 0.0, steps - decay_start)
        return optim.join_schedules([warm, const, decay], [args.warmup, decay_start])

    wd = args.weight_decay
    opt = optim.MultiOptimizer(
        [optim.Muon(schedule(args.muon_lr), weight_decay=wd), optim.AdamW(schedule(args.adam_lr), weight_decay=wd)],
        [lambda path, x: path.startswith("blocks") and x.ndim == 2],
    )

    master = model.parameters()

    def compute_dtype(params):
        low = lambda path, x: x.astype(mx.bfloat16) if path.startswith(("blocks", "templates")) else x
        return tree_map_with_path(low, params)

    model.update(compute_dtype(master))

    def loss_fn(model, win, forcing, n_steps):
        prev, cur = win[:, 0], win[:, 1]
        tot = 0.0
        for r in range(n_steps):
            nxt = stepper(model, prev, cur, forcing[:, r])
            tot = tot + (w * ((nxt - win[:, r + 2]) / dstd) ** 2).mean()
            prev, cur = cur, nxt
        return tot / n_steps

    grad_fn = nn.value_and_grad(model, partial(loss_fn, n_steps=R))

    class State:
        pass

    st = State()
    st.master = master
    state = [model.state, opt.state, st.__dict__]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(win, forcing):
        loss, g = grad_fn(model, win, forcing)
        g = tree_map(lambda x: x.astype(mx.float32), g)
        st.master = opt.apply_gradients(g, st.master)
        model.update(compute_dtype(st.master))
        return loss

    eval_loss = mx.compile(partial(loss_fn, model, n_steps=1), inputs=[model.state])
    rng_val = np.random.default_rng(1)
    val_idx = np.sort(rng_val.choice(np.arange(v0 + 1, v1 - 1), 512, replace=False))
    val_inits = np.arange(v0 + 2, v1 - max(VAL_LEADS) - 1, 2)  # 00/12 UTC
    val_inits = val_inits[np.linspace(0, len(val_inits) - 1, 64).astype(int)]
    val_truth = fields[val_inits[:, None] + np.array(VAL_LEADS)][..., [CHANNELS.index(c) for c in HEADLINE]]

    def evaluate():
        tot = 0.0
        for i in range(0, len(val_idx), 64):
            win, forcing = windows(fields, t, val_idx[i : i + 64], 1)
            tot += float(eval_loss(mx.array(win), mx.array(forcing))) * len(win)
        fc = rollout(model, stepper, fields, val_inits, VAL_LEADS, HEADLINE)
        r = rmse(fc, val_truth)
        scores = {f"{c}_d{n // 4}": float(r[k, j]) for k, n in enumerate(VAL_LEADS) for j, c in enumerate(HEADLINE)}
        return tot / len(val_idx), scores

    rng = np.random.default_rng(args.seed or 0)

    def next_batch():
        idx = np.sort(rng.integers(1, n_train - R, args.batch))
        return windows(fields, t, idx, R)

    batches = prefetch(next_batch)

    os.makedirs("checkpoints", exist_ok=True)
    log = open(f"checkpoints/{args.name}.log.jsonl", "a")
    t0 = time.time()
    run, last, best = 0.0, float("nan"), float("inf")
    for it in range(1, steps + 1):
        win, forcing = batches.get()
        loss = step(mx.array(win), mx.array(forcing))
        mx.eval(loss, st.master)
        run += float(loss)
        if it % 200 == 0:
            el = time.time() - t0
            print(
                f"step {it}/{steps} loss {run / 200:.4f} {it * args.batch / el:.0f} samples/s "
                f"eta {(steps - it) * el / it / 60:.0f}m",
                flush=True,
            )
            last, run = run / 200, 0.0
        if it % args.eval_every == 0 or it == steps:
            model.eval()
            vl, scores = evaluate()
            model.train()
            rec = {"step": it, "seen": it * args.batch, "train": last, "val": vl, **scores}
            if vl < best:
                best = vl
                save(model, f"checkpoints/{args.name}_best")
            save(model, f"checkpoints/{args.name}")
            print("EVAL", json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    save(model, f"checkpoints/{args.name}")


if __name__ == "__main__":
    main()
