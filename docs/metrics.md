# Metric definitions

Notation: forecast $f_i$, observation $o_i$, $n$ pairs. Contingency table cells: $a$ hits,
$b$ false alarms, $c$ misses, $d$ correct negatives.

| Score | Formula | Perfect | Meaning |
|---|---|---|---|
| Bias | $\frac1n\sum(f_i-o_i)$ | 0 | Systematic over- or under-forecasting |
| MAE | $\frac1n\sum\lvert f_i-o_i\rvert$ | 0 | Typical size of the error |
| RMSE | $\sqrt{\frac1n\sum(f_i-o_i)^2}$ | 0 | Like MAE but punishes large errors |
| Skill score | $\frac{S - S_{ref}}{S_{perf} - S_{ref}}$ | 1 | Improvement over a reference forecast |
| POD | $a/(a+c)$ | 1 | Share of observed events that were forecast |
| FAR (ratio) | $b/(a+b)$ | 0 | Share of forecast events that did not happen |
| POFD (rate) | $b/(b+d)$ | 0 | Share of non-events that were forecast |
| CSI | $a/(a+b+c)$ | 1 | Hits over all forecast or observed events |
| FBI | $(a+b)/(a+c)$ | 1 | Forecast frequency over observed frequency |
| TSS | POD − POFD | 1 | Discrimination, independent of event frequency |
| HSS | accuracy relative to random chance | 1 | Skill over a random forecast |
| Brier score | $\frac1n\sum(p_i-o_i)^2$ | 0 | Accuracy of probability forecasts |

FAR and POFD are often confused. The original course module labelled POFD as "FAR"; the
`fcverif` package keeps them separate and tests both.
