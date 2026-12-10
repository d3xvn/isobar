"""Autoregressive rollouts from ERA5 initial conditions."""

import mlx.core as mx
import numpy as np

from isobar.data import CHANNELS, times
from isobar.model import Isobar, Stepper


def rollout(
    model: Isobar,
    stepper: Stepper,
    fields: np.ndarray,
    init_idx: np.ndarray,
    lead_steps: list[int],
    chs: list[str],
    batch: int = 64,
) -> np.ndarray:
    """Forecasts (init, lead, 32, 64, len(chs)) from the states at init_idx-1 and init_idx."""
    cols = [CHANNELS.index(c) for c in chs]
    t = times()
    step = mx.compile(lambda prev, cur, f: stepper(model, prev, cur, f), inputs=[model.state])
    out = np.empty((len(init_idx), len(lead_steps), 32, 64, len(cols)), np.float32)
    for s in range(0, len(init_idx), batch):
        idx = init_idx[s : s + batch]
        prev, cur = mx.array(fields[idx - 1]), mx.array(fields[idx])
        for n in range(1, max(lead_steps) + 1):
            nxt = step(prev, cur, mx.array(Stepper.forcing(t[idx + n - 1])))
            prev, cur = cur, nxt
            mx.eval(cur)
            if n in lead_steps:
                out[s : s + len(idx), lead_steps.index(n)] = np.array(cur[..., cols])
    return out
