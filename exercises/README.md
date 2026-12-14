# Verification exercises (AEMET training, 2026)

The original exercises I worked through during my internship at AEMET's Alicante
observatory, kept as written. Each folder has the exercise script, its supporting module and
the figures it produced.

During the course the exercises ran on real ECMWF GRIB forecasts and SYNOP observations,
which is where I found the warm bias in airport temperature forecasts. Those files cannot be
redistributed, so these standalone versions **generate synthetic data** with similar
properties to exercise each score; the numbers they print are not results about a real model.

The scoring code repeated in every module (the `Score`, `CategoricosBinarios` and `Grafico`
classes) was later consolidated, corrected and tested in the [`fcverif`](../src/fcverif)
package.

| Folder | Topic |
|---|---|
| `practica1` | Continuous scores on a small dataset: bias, MAE, RMSE, correlation |
| `practica2` | Model vs station over a year: time series of bias and RMSE, rolling means |
| `practica3` | Comparing stations and models with bar plots of MAD and bias |
| `practica4` | Scatter plots, box plots and scores for hourly and daily data |
| `practica5` | Skill against persistence as a reference forecast |
| `practica6` | Yes/no events: contingency table, POD, FAR, CSI, ROC curve |
| `practica7` | Categorical verification with several thresholds |
| `practica8` | Wind verification with categorical and continuous scores |
| `practica9` | Precipitation: continuous scores and multi-threshold categorical scores |
