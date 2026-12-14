# Test data: expected files and format

The test data are **not distributed** with this repository. They are the uniaxial and biaxial tests of

> Wang J., Chen K., Yu C., Kan Q., Kang G. (2026). *Int. J. Plast.* 196, 104571.

Obtain or digitise them from that paper, put the six files below in one folder and pass the folder to the scripts with
`--data <folder>`. All files are comma-separated with a header row. Strains are in %, stresses in MPa and times in s.
Column names must match exactly. Columns marked "not used" may be empty, but they must be present.

Doses are labelled `193 klx.s`, `386 klx.s`, `579 klx.s` and `965 klx.s` in the `series` columns, and `193`, `386`,
`579` and `965` in the `dose_klxs` columns. In the paper, the tests are listed in Table 2 and the observations in
Table 4.

The example rows are **made up**: they only illustrate the format and are not data.

## `markers.csv`: uniaxial ratchetting and recovery

Columns: `figure, series, x, y, x_name, y_name, partly_hidden, condition, x_nominal`

| rows used (`figure`, `series`) | test | `x_nominal` | `y` |
|---|---|---|---|
| `Fig8a`, `<dose> klx.s` | 2 ± 2 MPa ratchetting at 0.5 MPa/s, every dose | cycle number N | ratchetting strain (ε_max + ε_valley)/2 |
| `Fig8b`, `<dose> klx.s` | recovery after the 100 cycles of that test | time after unloading | strain |
| `Fig9a`, `3+-1 MPa`, `3+-2 MPa`, `3+-3 MPa`, `4+-2 MPa` | further ratchetting tests of 386 klx.s | cycle number N | ratchetting strain |
| `Fig9b`, same series | their recovery | time after unloading | strain |

Not used: `x`, `x_name`, `y_name`, `partly_hidden` and `condition`, as well as rows of other figures.

```
figure,series,x,y,x_name,y_name,partly_hidden,condition,x_nominal
Fig8a,579 klx.s,10.03,1.23,cycle_N,ratchetting_strain_pct,False,"illustrative row",10
Fig8b,579 klx.s,600.2,0.91,recovery_time_s,residual_strain_pct,False,"illustrative row",600
```

## `creep_traces.csv`: creep curves

Columns: `figure, series, x, y, x_name, y_name, condition`

| rows used | test | `x` | `y` |
|---|---|---|---|
| `Fig5a`, `<dose> klx.s` | creep at 1 MPa, reached in 0.6 s, every dose (stage 1 and stage 2) | time | creep strain |
| `Fig5b`, `0.5 MPa`, `1.0 MPa`, `1.5 MPa`, `2.0 MPa` | creep of 386 klx.s at four stresses | time | creep strain |

Each curve is interpolated linearly. Stage 1 uses 60 times in 20–1800 s and stage 2 uses 30 times in 100–1800 s, so
the curves must cover these windows.

```
figure,series,x,y,x_name,y_name,condition
Fig5a,579 klx.s,20.0,0.41,time_s,creep_strain_pct,"illustrative row"
Fig5a,579 klx.s,1800.0,0.52,time_s,creep_strain_pct,"illustrative row"
```

## `tension_curves.csv`: monotonic tension

Columns: `dose_klxs, rate, strain_pct, stress_MPa`

`rate` is `2 %/min`, `6 %/min` or `10 %/min`. Each curve is resampled on a 0.02 % strain grid and smoothed, and then
used in stress-driven form (`protocols.tension_history`).

```
dose_klxs,rate,strain_pct,stress_MPa
579,2 %/min,0.10,0.30
579,2 %/min,0.12,0.36
```

## `biaxial_markers.csv`: biaxial ratchetting and recovery

Columns: `figure, series, x, y, x_name, y_name, x_nominal, partly_hidden, recovered_behind_other_series, condition`

| rows used | test | per-cycle rows: `x_nominal` = cycle N, `y` = strain | recovery rows: `x` = time after unloading, `y` = strain |
|---|---|---|---|
| `Fig11e`/`Fig11f`, `<dose> klx.s` | proportional path, every dose | x / y direction | |
| `Fig11g`/`Fig11h`, `<dose> klx.s` | its recovery | | x / y direction |
| `Fig13e`/`Fig13f`, `proportional`, `rhombic`, `inclined`, `circular` | the four paths at 579 klx.s | x / y direction | |
| `Fig13g`/`Fig13h`, same series | their recovery | | x / y direction |

The per-cycle values are averaged over rows with the same `x_nominal`, and cycles N ≥ 3 are used. For the
proportional path at 579 klx.s, the y data come from `Fig13f`/`Fig13h`, series `proportional`. The observation is the
mean (ε_x + ε_y)/2 of the two directions.

Not used: `x_name`, `y_name`, `partly_hidden`, `recovered_behind_other_series` and `condition`.

```
figure,series,x,y,x_name,y_name,x_nominal,partly_hidden,recovered_behind_other_series,condition
Fig13e,rhombic,9.98,1.40,cycle_N,x_ratchetting_strain_pct,10,False,False,"illustrative row"
Fig13g,rhombic,1200.0,0.95,recovery_time_s,x_residual_strain_pct,,False,False,"illustrative row"
```

## `multilevel_loop_tips.csv`: largest strain of each multi-level stage

Columns: `dose_klxs, stage, peak_MPa, tip_strain_pct, tip_stress_MPa, n_band_px`

Used: `dose_klxs`, `stage` (1–5) and `tip_strain_pct`. The peak stresses of the five stages are 2–6, 3–7, 4–8 and
5–9 MPa for the four doses.

```
dose_klxs,stage,peak_MPa,tip_strain_pct,tip_stress_MPa,n_band_px
579,1,4,1.10,3.90,100
579,2,5,1.50,4.90,100
```

## `multilevel_recovery_markers.csv`: recovery holds of the multi-level test

Columns: `figure, series, x, y, x_name, y_name, partly_hidden, recovered_behind_other_series, condition`

The figures used are `Fig4e`, `Fig4f`, `Fig4g` and `Fig4h`, for 193, 386, 579 and 965 klx.s. The series names must
contain `stage <k>` (k = 1–5), for example `579 klx.s, stage 1 (4 MPa)`. `x` is the time from the start of the
7200 s hold of stage k and `y` the strain. For 579 klx.s, only points with x ≥ 100 s are used.

```
figure,series,x,y,x_name,y_name,partly_hidden,recovered_behind_other_series,condition
Fig4g,"579 klx.s, stage 1 (4 MPa)",150.0,0.30,hold_time_s,strain_pct,False,False,"illustrative row"
Fig4g,"579 klx.s, stage 1 (4 MPa)",3000.0,0.12,hold_time_s,strain_pct,False,False,"illustrative row"
```
