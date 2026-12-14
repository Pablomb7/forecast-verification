"""Command-line verification report for a station time series.

    python -m fcverif.report data/sample/verif_08002_ifs.csv --units mm --out reports

The CSV needs a date column and forecast and observation columns (``DATE``,
``Forecasts``, ``Observations`` by default). The report compares the model with two
reference forecasts, persistence and climatology, so the result says not only how
large the error is but whether the model is worth using.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .baselines import climatology, persistence
from .categorical import ContingencyTable, roc_points
from .continuous import bias, mae, mse, pearson_r, rmse, skill_score


def continuous_table(df: pd.DataFrame) -> pd.DataFrame:
    """Scores of the model and the two reference forecasts, over the same valid pairs."""
    obs = df["obs"].to_numpy()
    candidates = {
        "model": df["fcst"].to_numpy(),
        "persistence": persistence(obs),
        "climatology": climatology(obs),
    }
    valid = np.all([np.isfinite(v) for v in candidates.values()], axis=0) & np.isfinite(obs)
    rows = {}
    for name, f in candidates.items():
        rows[name] = {
            "Bias": bias(f[valid], obs[valid]),
            "MAE": mae(f[valid], obs[valid]),
            "RMSE": rmse(f[valid], obs[valid]),
            "r": pearson_r(f[valid], obs[valid]),
            "MSE": mse(f[valid], obs[valid]),
        }
    table = pd.DataFrame(rows).T
    for ref in ("persistence", "climatology"):
        table.loc["model", f"MSE skill vs {ref}"] = skill_score(
            table.loc["model", "MSE"], table.loc[ref, "MSE"]
        )
    return table


def categorical_table(df: pd.DataFrame, thresholds) -> pd.DataFrame:
    rows = {
        t: ContingencyTable.from_threshold(df["fcst"], df["obs"], t, ">=").scores()
        for t in thresholds
    }
    return pd.DataFrame(rows).T.rename_axis("threshold")


def load(path, date_col="DATE", fcst_col="Forecasts", obs_col="Observations") -> pd.DataFrame:
    raw = pd.read_csv(path)
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(raw[date_col]),
            "fcst": raw[fcst_col].astype(float),
            "obs": raw[obs_col].astype(float),
        }
    )
    return df.sort_values("date").reset_index(drop=True)


def run(path, out="reports", units="", thresholds=(0.1, 1, 5, 10, 20)) -> dict:
    out = Path(out)
    figs = out / "figures"
    df = load(path)
    cont = continuous_table(df)
    cat = categorical_table(df, thresholds)
    plots.scatter(df["fcst"], df["obs"], figs / "scatter.png", units)
    plots.rolling_error(df["date"], df["fcst"], df["obs"], figs / "bias_over_time.png", units=units)
    plots.score_comparison(cont[["MAE", "RMSE"]], figs / "model_vs_baselines.png")
    plots.categorical_by_threshold(cat, figs / "categorical_by_threshold.png")
    pofd, pod = roc_points(df["fcst"], df["obs"], thresholds[1], np.linspace(0, 30, 31))
    plots.roc(pofd, pod, figs / "roc.png")
    out.mkdir(parents=True, exist_ok=True)
    md = [
        f"# Verification report: {Path(path).name}",
        "",
        f"{len(df)} forecast-observation pairs, {df['date'].min():%Y-%m-%d} to "
        f"{df['date'].max():%Y-%m-%d}.",
        "",
        "## Model vs reference forecasts",
        "",
        cont.drop(columns="MSE").round(3).to_markdown(),
        "",
        "## Categorical scores (event: value >= threshold)",
        "",
        cat.round(3).to_markdown(),
        "",
    ]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    return {"continuous": cont, "categorical": cat}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Station forecast verification report")
    p.add_argument("csv")
    p.add_argument("--out", default="reports")
    p.add_argument("--units", default="")
    args = p.parse_args(argv)
    res = run(args.csv, args.out, args.units)
    print(res["continuous"].drop(columns="MSE").round(3).to_string())
    print()
    print(res["categorical"].round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
