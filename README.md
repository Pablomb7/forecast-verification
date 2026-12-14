# fcverif — weather forecast verification toolkit

[![CI](https://github.com/Pablomb7/forecast-verification/actions/workflows/ci.yml/badge.svg)](https://github.com/Pablomb7/forecast-verification/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A tested Python package to measure how good a forecast is against observations, and
whether it is worth using at all. It grew out of the forecast-verification training I did
during my data analysis internship at **AEMET** (Spanish State Meteorological Agency, 2026),
where, verifying ECMWF forecasts against real SYNOP observations, I found a systematic warm
bias in airport temperature forecasts.

## Why it matters

A forecast is only valuable if it beats a cheap alternative. Before trusting a model to
plan energy demand, issue a rainfall warning or price weather risk, you need to answer:

1. **How large and how systematic are its errors?** (bias, MAE, RMSE)
2. **Does it catch the events that matter, without crying wolf?** (POD, FAR, CSI, TSS)
3. **Is it better than doing nothing clever?** (skill against persistence and climatology)

`fcverif` answers the three in one command and states the answer as an improvement over a
baseline, which is what a decision-maker needs.

## Example report

```bash
fcverif-report data/sample/verif_08002_ifs.csv --units mm --out reports
```

Run on the sample precipitation series (1,461 daily pairs, synthetic; see *Data* below):

| | Bias | MAE | RMSE | r | MSE skill vs persistence | MSE skill vs climatology |
|---|---|---|---|---|---|---|
| **model** | −0.005 | **0.472** | **1.605** | **0.889** | **0.873** | **0.775** |
| persistence | 0.001 | 1.889 | 4.507 | 0.114 | | |
| climatology | 0.001 | 1.886 | 3.385 | 0.000 | | |

**Reading it:** the model cuts the mean absolute error by 75 % against both references
(0.47 vs 1.89 mm) and removes 87 % of persistence's squared error, so it adds real value.
At the 20 mm threshold, though, half of its heavy-rain warnings are false alarms (FAR 0.50,
frequency bias 1.67): useful information for whoever sets warning thresholds.

![Model vs reference forecasts](reports/figures/model_vs_baselines.png)
![Categorical scores by threshold](reports/figures/categorical_by_threshold.png)
![Bias over time](reports/figures/bias_over_time.png)

The full output is in [`reports/report.md`](reports/report.md).

## What is inside

| Module | Contents |
|---|---|
| `continuous.py` | bias, MAE, MSE, RMSE, normalised MAE, Pearson r, generic skill score |
| `categorical.py` | `ContingencyTable` with POD, FAR, POFD, CSI, FBI, PC, TSS, HSS, odds ratio; ROC points |
| `probabilistic.py` | Brier score, Brier skill score, reliability curve |
| `baselines.py` | persistence and climatology reference forecasts |
| `plots.py` | scatter, rolling bias, model-vs-baseline bars, scores by threshold, ROC |
| `report.py` | command-line report: tables in Markdown plus figures |

Metric definitions are in [`docs/metrics.md`](docs/metrics.md).

## From exercises to a package

The [`exercises/`](exercises) folder keeps the nine original training exercises. Each one
carried its own copy of the same scoring classes. Turning them into this package meant:

- **one implementation** of every score instead of nine copies, with input validation and NaN handling;
- **a bug fix**: the course module computed `b / (b + d)` (false alarm *rate*, POFD) under the name
  "FAR" (false alarm *ratio*, `b / (a + b)`). Both are now separate and tested;
- **baselines** (persistence, climatology) and skill scores, so results are stated as value added;
- **15 tests**, 92 % coverage, linting and CI on every push;
- figures written to files instead of interactive windows, so reports can run unattended.

## Data

During the course I worked with real ECMWF forecasts (GRIB) and SYNOP observations; those
files cannot be redistributed, so they are not in this repository. The sample file `data/sample/verif_08002_ifs.csv` is a **synthetic** precipitation series with
realistic properties (about 79 % dry days, occasional heavy rain) produced by the course's
standalone exercise code. It demonstrates the toolkit; it is not a result about the real IFS
model. To verify a real model, pass any CSV with date, forecast and observation columns.

## Quick start

```bash
git clone https://github.com/Pablomb7/forecast-verification.git
cd forecast-verification
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest --cov=fcverif
fcverif-report data/sample/verif_08002_ifs.csv --units mm
```

```python
from fcverif import ContingencyTable, rmse
from fcverif.baselines import persistence

rmse(forecast, observed)
ContingencyTable.from_threshold(forecast, observed, threshold=10, op=">=").scores()
```

## Project structure

```text
forecast-verification/
├── src/fcverif/        # the package
├── tests/              # pytest suite
├── exercises/          # original AEMET training exercises (synthetic data)
├── data/sample/        # sample series used by the report and tests
├── reports/            # generated report and figures
└── docs/metrics.md     # formulas and interpretation
```

## License

MIT. Author: [Pablo Micó Blesa](https://www.linkedin.com/in/pablo-mico-blesa/) ·
[portfolio](https://pablomb7.github.io).
