# Isobar

A **3.4M-parameter** transformer that forecasts the global weather up to 10 days ahead, one
6-hour step at a time. On the 5.625° WeatherBench grid its 3-day forecast of 500 hPa
geopotential scores an error of **211**, lower than the published results of
[ClimaX](https://arxiv.org/abs/2301.10343) (about 100M parameters, 244) and the
[Rasp & Thuerey ResNet](https://arxiv.org/abs/2008.08626) (about 6M, 314). The test years differ;
see [How it compares](#how-it-compares).

**[Weights on Hugging Face](https://huggingface.co/d3xvn/isobar)**, also included here in [`weights/`](weights).

It was trained from scratch on a single MacBook (M4 Pro) in about 4 hours on ERA5 reanalysis
from [WeatherBench 2](https://sites.research.google/weatherbench/). It's a follow-up to
[Pawn](https://github.com/d3xvn/pawn), and uses the same transformer recipe and Geometric
Attention Bias.

![Isobar forecasting Storm Ciara five days ahead](assets/ciara.gif)

*Storm Ciara, February 2020. Top: what happened (ERA5) and Isobar's forecast from 7 February,
with sea-level pressure lines every 4 hPa and 2 m temperature shading. Bottom: Isobar's
pressure error, and its error over the map against assuming the weather doesn't change.*

## Results

Every forecast starts at 00 and 12 UTC through 2020 (732 forecasts), runs from ERA5 initial
conditions and is checked against ERA5. Scores are latitude-weighted RMSE, lower is better, with
anomaly correlation in brackets, higher is better.

| Isobar 3.4M | Day 1 | Day 3 | Day 5 | Day 7 | Day 10 |
|---|---|---|---|---|---|
| Z500 (m²/s²) | 70 (0.996) | 211 (0.964) | 396 (0.870) | 578 (0.716) | 780 (0.464) |
| T850 (K) | 0.71 (0.975) | 1.22 (0.925) | 1.90 (0.812) | 2.60 (0.643) | 3.38 (0.388) |
| T2m (K) | 0.76 (0.947) | 1.17 (0.874) | 1.61 (0.759) | 2.07 (0.601) | 2.63 (0.381) |
| U10 (m/s) | 0.81 (0.971) | 1.56 (0.890) | 2.37 (0.736) | 3.06 (0.544) | 3.73 (0.310) |

Z500 is the height of the 500 hPa pressure surface (as geopotential), which traces the
large-scale weather pattern. T850 is the temperature at about 1.5 km, T2m the temperature at
2 m, and U10 the east-west wind at 10 m. All four are standard WeatherBench headline variables.

A 1.0M-parameter version, trained the same way at width 96, is also released:

| Isobar 1.0M | Day 1 | Day 3 | Day 5 | Day 7 | Day 10 |
|---|---|---|---|---|---|
| Z500 (m²/s²) | 90 (0.994) | 250 (0.950) | 446 (0.835) | 627 (0.663) | 806 (0.421) |
| T850 (K) | 0.96 (0.954) | 1.51 (0.884) | 2.18 (0.753) | 2.83 (0.576) | 3.51 (0.343) |
| T2m (K) | 0.96 (0.916) | 1.47 (0.804) | 1.94 (0.666) | 2.40 (0.510) | 2.95 (0.318) |
| U10 (m/s) | 1.06 (0.950) | 1.85 (0.843) | 2.64 (0.667) | 3.28 (0.471) | 3.84 (0.264) |

### How it compares

Published models trained and scored on the same 5.625° grid. Only Isobar's row uses the 2020
test year; the others report on 2017–18, so read this as placement rather than a like-for-like
race.

| Model | Params | Z500 day 3 | Z500 day 5 | Test years |
|---|---|---|---|---|
| **Isobar** | **3.4M** | **211** | **396** | 2020 |
| Isobar | 1.0M | 250 | 446 | 2020 |
| [ClimaX](https://arxiv.org/abs/2301.10343), pretrained on climate simulations | ~100M | 244 | 440 | 2017–18 |
| [Rasp & Thuerey ResNet](https://arxiv.org/abs/2008.08626), ERA5 only | ~6M | 314 | 561 | 2017–18 |

ClimaX also trains a separate model for each lead time and pretrains on CMIP6 climate
simulations. Isobar is one 6-hour model, rolled forward, trained on ERA5 alone.

![3-day forecast error: ResNet 314, ClimaX 244, Isobar 211](assets/scoreboard.png)

### Against full-resolution models

Modern forecasters run at 0.25° (about 28 km) or finer; Keisler's is 1°. WeatherBench 2 regrids their forecasts to
5.625°, so they can be scored with exactly the same protocol as Isobar. They're far ahead,
and this table is here to show by how much.

| Model | Z500 day 1 | Day 3 | Day 5 | Day 7 | Day 10 |
|---|---|---|---|---|---|
| Persistence (no change) | 579 | 929 | 1022 | 1067 | 1100 |
| Climatology | 800 | 801 | 802 | 802 | 803 |
| **Isobar 3.4M** | **70** | **211** | **396** | **578** | **780** |
| [Keisler (2022)](https://arxiv.org/abs/2202.07575), 1° | 57 | 161 | 328 | 522 | 761 |
| IFS HRES (ECMWF physics model) | 42 | 125 | 287 | 500 | 777 |
| [Pangu-Weather](https://arxiv.org/abs/2211.02556) | 39 | 122 | 277 | 480 | 753 |
| [GraphCast](https://arxiv.org/abs/2212.12794) | 35 | 113 | 259 | 448 | 709 |
| [FuXi](https://arxiv.org/abs/2306.12873) | 35 | 114 | 261 | 416 | 612 |

The full tables for all four variables are in [`results/baselines.md`](results/baselines.md).
Keisler and FuXi are missing a few 2020 forecasts in WeatherBench 2 and are scored on the ones
available.

### Storm Ciara

The forecast in the animation starts on 7 February 2020, two days before Ciara reached
Britain. Isobar's lowest pressure against ERA5's, and the error over the map (North Atlantic
and Europe):

| Lead | ERA5 minimum | Isobar minimum | Isobar error | GraphCast error | No change |
|---|---|---|---|---|---|
| Day 1 | 944 hPa | 948 hPa | 1.3 hPa | 0.5 hPa | 9.7 hPa |
| Day 2 | 955 hPa | 953 hPa | 2.4 hPa | 1.1 hPa | 14.1 hPa |
| Day 3 | 948 hPa | 954 hPa | 3.7 hPa | 1.5 hPa | 20.7 hPa |
| Day 4 | 946 hPa | 954 hPa | 4.7 hPa | 2.1 hPa | 20.4 hPa |
| Day 5 | 961 hPa | 965 hPa | 5.1 hPa | 3.0 hPa | 16.3 hPa |

It tracks the storm and keeps it deep, but by days 3–4 it's 6–8 hPa too shallow. By day 7 it
misses Storm Dennis, which followed Ciara: 976 hPa against an actual 943 hPa.

### Caveats

- **The grid is coarse.** One 5.625° cell is about 600 km across, so storms are only a few
  cells wide and their centres are smoothed out. This is a benchmark setting, not a usable
  local forecast.
- **The long range is weak.** By day 10, T850, T2m and U10 errors are higher than simply
  forecasting the long-term average for that date (climatology). Deterministic models blur
  as uncertainty grows, and Isobar blurs sooner than the big models do.
- **GAB isn't proven to matter at 3.4M.** At 1M parameters any attention bias helped by about
  12%, but the state-dependent GAB was only 1–2% better than a fixed learned bias (see
  [Ablations](#ablations)). The final models use GAB, but a fixed bias at 3.4M hasn't been
  tested.
- **Forecasts start from ERA5.** Like every number above, Isobar starts from reanalysis, which
  is produced after the fact. It isn't a live forecasting system.

## Architecture

An encoder-only transformer over the 64×32 grid, which predicts the next 6 hours from the
current state and the one before.

- **Input:** 39 channels per grid point: geopotential, temperature, wind (u, v) and specific
  humidity at 7 pressure levels (50, 250, 500, 600, 700, 850 and 925 hPa), plus 2 m
  temperature, 10 m wind and sea-level pressure. Each channel is normalised, and the change
  since the last step is given alongside, along with the land-sea mask, orography and the solar
  zenith angle at the target time.
- **Tokens:** 2×2 patches, so 512 tokens per step.
- **Body:** 8 pre-norm blocks, width 192, 4 heads, QK-norm and a SwiGLU MLP.
- **Geometric Attention Bias (GAB),** adapted from [Chessformer](https://arxiv.org/abs/2605.19091):
  a bank of 16 learned attention-bias templates, shared across layers. Each token picks its own
  mix of templates from its features, so attention can follow the flow differently in
  different places. Templates are indexed by query latitude, key latitude and longitude offset,
  so the bias is the same everywhere along a latitude band and wraps around the date line.
- **Output:** the 6-hour change of every channel, in units of that channel's typical 6-hour
  change. The head starts at zero, so an untrained model forecasts no change.

### Ablations

Trained on 300K samples each at width 96 and scored on the 2018–19 validation years (Z500
RMSE). Where there are two numbers, the second is a repeat run with a different seed.

| Attention bias | Day 3 | Day 5 |
|---|---|---|
| None | 390 | 647 |
| Fixed learned bias | 342 / 344 | 590 / 603 |
| GAB, one mix for the whole map | 336 / 339 | 590 / 590 |
| GAB, a mix per token (final) | 332 / 339 | 575 / 591 |

| Width | Params | Day 3 | Day 5 |
|---|---|---|---|
| 64 | 0.56M | 403 | 679 |
| 96 | 1.0M | 332 | 575 |
| 144 | 2.0M | 289 | 520 |

Capacity mattered more than anything else tried, which is why the released model is the 3.4M
one. Weighting the loss by pressure level as GraphCast does improved temperatures but made Z500
and wind worse (Z500 357 / 616), so the loss weights every channel equally.

## Training

- **Data:** ERA5 at 5.625° and 6-hour steps from WeatherBench 2. Training uses 1979–2017,
  validation 2018–19, and the test is 2020.
- **Loss:** latitude-weighted mean squared error, with every channel in units of its typical
  6-hour change.
- **Optimizers:** [Muon](https://kellerjordan.github.io/posts/muon/) (lr 0.02) for the
  transformer's weight matrices; AdamW (lr 3e-3) for embeddings, norms, templates and heads.
- **Schedule:** batch size 32, 1.5M samples, 500 warmup steps, constant learning rate, then a
  linear decay over the final 25%.
- **Rollout fine-tuning:** three more stages, which backpropagate through 4, 8 and then 12
  forecast steps (1, 2 and 3 days), starting at a quarter of the pretraining learning rate and
  halving it each stage. This trains the
  model on its own forecasts and is the largest single improvement in the project. On the 2020
  test it took the 3.4M model's Z500 from 249 to 211 at day 3, and from 914 to 780 at day 10.
- **Precision:** transformer blocks and templates run in bfloat16, with float32 master weights,
  embeddings and heads.
- **Hardware:** a MacBook Pro (M4 Pro, 48GB) with [MLX](https://github.com/ml-explore/mlx).
  The 3.4M model took 4 hours 4 minutes in total; the 1.0M model took 2 hours 52 minutes.

## Usage

Requires macOS on Apple silicon (MLX) and [uv](https://docs.astral.sh/uv/). Data comes from
WeatherBench 2's public Google Cloud bucket, with no account needed.

**Score the released weights on 2020:**

```bash
uv run prep.py --years 2019 2020 2021   # ~1.5GB of ERA5; uses weights/stats.json for normalisation
uv run baselines.py                     # optional: score the reference models into results/
uv run evaluate.py weights/isobar-3m weights/isobar-1m
```

The first 2020 forecast starts from the last state of 2019, so 2019 is needed too.

**Make a forecast:**

```python
import numpy as np
from isobar.data import index, open_fields, stats
from isobar.forecast import rollout
from isobar.model import Stepper, load

model = load("weights/isobar-3m")
stepper = Stepper(stats(), np.load("data/constants.npy"))
init = index(np.array(["2020-02-07T00"], "datetime64[h]"))
fc = rollout(model, stepper, open_fields(), init, [4, 12, 20], ["msl", "t2m", "z500"])
print(fc.shape)  # (1 forecast, 3 leads: days 1/3/5, 32 lat, 64 lon, 3 channels), in SI units
```

**Reproduce training:**

```bash
uv run prep.py   # all of 1979–2021, ~18GB, about 40 minutes
uv run train.py --name d192 --bias gab_local --dim 192 --samples 1500000 --eval-every 5000
uv run train.py --name d192_r4 --init checkpoints/d192 --rollout 4 --batch 16 --samples 100000 \
  --muon-lr 0.005 --adam-lr 7.5e-4 --warmup 100 --eval-every 1000
uv run train.py --name d192_r8 --init checkpoints/d192_r4 --rollout 8 --batch 8 --samples 48000 \
  --muon-lr 0.0025 --adam-lr 3.75e-4 --warmup 100 --eval-every 1000
uv run train.py --name d192_r12 --init checkpoints/d192_r8 --rollout 12 --batch 8 --samples 24000 \
  --muon-lr 0.00125 --adam-lr 1.9e-4 --warmup 100 --eval-every 1000
uv run evaluate.py checkpoints/d192_r12
```

For the 1.0M model, drop `--dim 192` (the default width is 96).

## Repository layout

| Path | Contents |
|---|---|
| `isobar/data.py` | Channels, grid, splits and WeatherBench 2 loading |
| `isobar/model.py` | The model, the attention-bias variants, and the 6-hour stepper |
| `isobar/forecast.py` | Batched autoregressive forecasts |
| `isobar/metrics.py` | Latitude-weighted RMSE and anomaly correlation |
| `prep.py` | Downloads ERA5 and computes normalisation statistics |
| `train.py` | Training loop with rollout fine-tuning and validation forecasts |
| `baselines.py` | Scores persistence, climatology and the WeatherBench 2 models on 2020 |
| `evaluate.py` | Scores Isobar checkpoints on 2020 |
| `export_demo.py` | Exports forecast fields for the animation |
| `weights/` | Final 3.4M and 1.0M models (7MB and 2MB) and their normalisation statistics |
| `results/` | Baseline and evaluation scores, and every training log including the ablations. `d192_r12` is the 3.4M model and `main_r12` the 1.0M |

## Acknowledgements

Data and reference forecasts come from [WeatherBench 2](https://arxiv.org/abs/2308.15560)
(Rasp et al.), which hosts regridded [ERA5](https://doi.org/10.1002/qj.3803) (Hersbach et al.,
Copernicus Climate Change Service / ECMWF) and forecasts from ECMWF, Huawei, Google DeepMind,
Fudan University and Ryan Keisler. The attention bias comes from
[Chessformer](https://arxiv.org/abs/2605.19091), and the published 5.625° comparisons from
[ClimaX](https://arxiv.org/abs/2301.10343) (Nguyen et al.) and
[Rasp & Thuerey](https://arxiv.org/abs/2008.08626).

## License

MIT
