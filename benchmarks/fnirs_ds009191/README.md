# Breathing estimates from time-domain fNIRS and a pulse channel

Can you check a breathing estimate when no belt was recorded? In [OpenNeuro ds009191](https://openneuro.org/datasets/ds009191), the Kernel Flow2 headset recorded photon counts at 4.76 Hz and a separate pulse channel (`nirs-physio_counts`) at 9.52 Hz. Of 48 adults aged 20–80, 25 had enough variation in the pulse to estimate breathing. In those 25 recordings the two rates differed by a median of 0.47 breaths/min.

![Selected 60-second example and paired breathing rates](../../docs/figures/readme_fnirs_ds009191.png)

For participant `sub-2907392f` (age 79), the full traces correlated at *r* = 0.88. The figure shows the **highest-correlating 60-second window** (*r* = 0.94) among complete windows tested at 10-second steps, starting 30 seconds into the recording and leaving at least 15 seconds at the end.

## Who was included?

The script takes participants with recorded ages in `participants.tsv`, shuffles each age group using a random generator seeded with 20261223 and takes the first eight with a matching `task-restinscape_nirs.snirf` file. It searches the first 60 objects under each participant prefix, preferring session 5 or 6 and taking the first matching path in lexical order. Each person contributes one recording. The group boundaries extend beyond the observed ages.

| Age group (years) | Participants | Usable pulse estimates | Median optode pairs passing scalp coupling checks |
| --- | ---: | ---: | ---: |
| 18–29 | 8 | 4 | 171.5 |
| 30–39 | 8 | 4 | 112 |
| 40–49 | 8 | 5 | 180 |
| 50–59 | 8 | 3 | 215.5 |
| 60–69 | 8 | 5 | 587 |
| 70–87 | 8 | 4 | 566 |

## How closely did the estimates agree?

The fNIRS estimate used direct optical changes in 44 recordings and the scalp pulse in four. Three of those four had usable companion pulse estimates, so 22 of the 25 comparisons paired direct optical timing with pulse timing. Both channels can reflect the same cardiovascular changes. Without a belt or airflow reference, their agreement cannot establish accuracy or identify inspiration independently.

| Measure | Recordings | Result |
| --- | ---: | --- |
| Usable companion pulse estimates | 48 | 25 (52%) |
| Absolute rate difference | 25 | Median 0.47 breaths/min (IQR 0.12–2.23) |
| Within 1 breath/min | 25 | 15 (60%) |
| Within 2.5 breaths/min | 25 | 20 (80%) |
| Positive zero-lag correlation with both signs rated approximate | 22 | 20, including all 19 pairs within 2.5 breaths/min |
| Signed zero-lag correlation within 2.5 breaths/min | 20 | Median 0.54 |
| Best absolute correlation allowing ±3.5 s within 2.5 breaths/min | 20 | Median 0.63 (IQR 0.50–0.84) |
| Highest full-recording zero-lag correlation using direct optical timing | 22 | 0.886 |
| Median long-channel variance removed (HbO / HbR) | 48 | 78% / 74% |
| Median reduction in power within 0.05 Hz of estimated breathing frequency (HbO / HbR) | 48 | 40% / 12% |

A positive correlation means that the traces tended to move together. It can be weak even when positive. The lag search allows either sign, so it cannot establish polarity. The largest absolute correlation after shifting (0.955, `sub-98ffa89a`) involved scalp pulse timing. The variance reductions describe changes in the optical signals after denoising. They do not quantify how much of the removed signal was respiratory.

## Where did the rates differ?

Pulse timing gives one observation per beat. The PPG algorithm searches up to the lower of 30 breaths/min and 0.45 times the heart rate in beats/min. The table uses the recorded auxiliary heart rate to show how close each estimate came to that limit. All rates below are in breaths/min.

| Participant | Age | fNIRS | Pulse | 0.45 × heart rate |
| --- | ---: | ---: | ---: | ---: |
| sub-e6575729 | 28 | 10.78 | 14.06 | 38.03 |
| sub-da6157fd | 55 | 29.41 | 16.88 | 31.03 |
| sub-8b1e9d51 | 64 | 21.56 | 15.94 | 23.68 |
| sub-c76fe585 | 71 | 26.48 | 18.16 | 27.55 |
| sub-0be5e91b | 74 | 28.71 | 16.29 | 26.47 |

In the four older adults, three fNIRS estimates approached the heart-rate limit and one exceeded it. Sparse sampling of fast breathing is one possible explanation. The optical estimate could also have followed a different rhythm. The data cannot resolve the disagreement.

## How did the signals vary with age?

Across the 47 recordings with pulse measurements, respiratory variation in beat intervals (RSA) was smaller at older ages (Spearman ρ = −0.43, *p* = 0.0026). Median variation fell from 1.82% below age 50 to 1.04% at 50 and above. Pulse-amplitude variation also declined (ρ = −0.30, *p* = 0.043), while its signal-to-noise ratio showed little association with age (ρ = −0.01, *p* = 0.93).

More optode pairs passed the scalp coupling check at older ages (48 recordings, ρ = 0.63, *p* = 0.0000019). These exploratory comparisons use the available measurements in [summary.csv](summary.csv), including recordings where the pulse did not yield a breathing estimate. They compare different people at one time point.

## Reproduce the comparison

From the repository root, install the SNIRF dependencies and redraw the figure from [summary.csv](summary.csv) and [waveform.csv](waveform.csv).

```sh
python -m pip install -e ".[fnirs]"
python benchmarks/fnirs_ds009191/make_figure.py
```

To regenerate both CSV files, run the following commands. The first downloads recordings from the live OpenNeuro S3 bucket and overwrites the local results. Changes to the bucket can affect selection. The committed CSV records participant and session IDs.

```sh
python benchmarks/fnirs_ds009191/run_benchmark.py
python benchmarks/fnirs_ds009191/make_figure.py
```
