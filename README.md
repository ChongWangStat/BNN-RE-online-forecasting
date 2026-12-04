# Bayesian neural network with random effects (BNN-RE) for ongoing interval forecasting

Code and result summaries accompanying "Bayesian neural network with random effects for ongoing interval forecasting of nursery mortality in commercial swine production" (Zhang, Magalhães, Linhares, Wang; Frontiers in Veterinary Science, submitted).

## Files

| File | Purpose |
|---|---|
| `prep_real.py` | Data preparation for the production records (requires the proprietary workbook, not included): unit correction, one record per nursery lot (health events aggregated over the lot's barns), winsorisation at the training percentiles, min–max scaling, one-hot encoding, evaluation blocks. Prints the counts quoted in the paper. |
| `bnnre_lib.py` | Model (BNN-RE, BNN, and the linear mixed model LMM-RE when `hid = 0`), mean-field variational fitting (Pyro `AutoDiagonalNormal`, Adam, optional JIT ELBO), posterior recycling for the updates, vectorised posterior predictive sampling, interval width and coverage. |
| `config.py` | Hyperparameters of the field study (10 hidden units, learning rate 0.005, 1,500 epochs: the cross-validated values), number of predictive draws, tempering block size, methods. |
| `cv_hyper.py` | Five-fold cross-validation of the BNN-RE hyperparameters on the training records (grid in the paper); `results_cv/cv_results.csv` holds its output. |
| `run_real.py`, `run_seeds.sh` | Field study, BNN, BNN-RE and LMM-RE: initial fit and four five-week updates, consecutive and cumulative schedules, one seed per process. |
| `run_real_tempered.py`, `run_temper_seeds.sh` | Field study, BNN-RE-T: the BNN-RE update with the tempered recycled prior for the residual scale (`n_0` = 60 is the second argument of the driver). |
| `run_field_all.sh` | Runs the two field drivers for seeds 567–616. |
| `conformal.py` | BNN-RE-C: conformal-style calibration of the interval half-width on the blocks already forecast, computed after the fact from the per-observation predictions (`calibrate_sequence(blocks, alpha)`; the paper uses `alpha = 0.04`). |
| `run_sim.py` | Simulation design (constants, predictor pool, mean functions) and a per-replicate Pyro implementation used to validate the batched code. |
| `sim_batched.py`, `run_sim_all.sh` | Simulation study: all replicates of one functional form fitted at once in PyTorch (same model, variational family and objective as the Pyro code); the driver runs the three forms for the 4-update design (BNN, BNN-RE, BNN-RE-T, LMM-RE), the reverse-drift scenario (`SE_TE=0.75`) and the 20-update horizon. |
| `make_table1.py` | Table 1 from the cleaned data. |
| `make_results.py` | Every results table, figure and reported number (`key_numbers.json`) from the saved outputs; works from the released summaries alone. |
| `make_schematic.py` | Figure 1 (schematic) with matplotlib. |
| `build_all.sh` | Rebuilds tables, figures, the manuscript and this release. |
| `results_real/summary_seed*.csv`, `results_real/calib_seed*.csv` | Per-seed field results (width, coverage, MSE, posterior means of sigma_e and sigma_u) for BNN, BNN-RE and LMM-RE, and the per-seed BNN-RE-C results. |
| `results_real_tempered/summary_seed*.csv` | Per-seed field results for BNN-RE-T. |
| `results_sim/`, `results_sim_rev/`, `results_sim_long/` | Per-replicate simulation results (`sim_<form>[_rev|_K21]_rep*.csv`) and the per-replicate BNN-RE-C results (`calib_*.csv`). |
| `results_cv/cv_results.csv` | Cross-validation results. |
| `key_numbers.json` | Every number quoted in the paper, as produced by `make_results.py`. |

## Method summary

* Model: `y_ij = NN_theta(x_ij) + u_i + e_ij`, one hidden tanh layer (LMM-RE: `x_ij' w + b` instead of the network); priors `theta ~ N(0, 1)`, `u_i | sigma_u ~ N(0, sigma_u)`, `sigma_u = s^2`, `s ~ U(0.4, 0.8)`, `sigma_e ~ Beta(3, 3)` (Normal distributions are written with their standard deviation).
* Inference: mean-field Gaussian variational family on the unconstrained scale, Adam (learning rate 0.005 for the field data, 0.01 for the simulation), full-batch SVI (1,500 epochs for the field data; 1,500 / 2,000 / 2,500 for the linear / nonlinear / NN simulation forms), 5,000 posterior predictive draws, 95% equal-tailed intervals.
* BNN-RE update: the variational posterior of (theta, u, sigma_e) becomes the prior; the population variance sigma_u is not re-estimated, while each source effect is carried forward by source identity and updated through its recycled marginal. Constrained parameters receive their Gaussian on the unconstrained scale (logit for `sigma_e`). Consecutive updating recycles the preceding posterior and refits on the newest block; cumulative updating recycles the initial posterior and refits on all blocks observed so far. Each update is a full variational fit on the block(s) used, not a single gradient pass.
* BNN-RE-T: as BNN-RE, but the recycled prior of `logit(sigma_e)` has its standard deviation multiplied by `sqrt(n_prev / n_0)` with `n_0` equal to the block size (60 in the field data and the 4-update simulation, 50 in the 20-update simulation): a power prior with discount `n_0 / n_prev` on `logit(sigma_e)` only.
* BNN-RE-C: standardised scores `|y - c| / h` (centre and half-width of the BNN-RE interval) from all blocks already forecast; the half-width for the next block is multiplied by the `ceil((n + 1)(1 - alpha))`-th smallest score with `alpha = 0.04`; the first block (and any block whose calibration set would hold fewer than 50 scores) keeps the BNN-RE interval. No finite-sample coverage guarantee is claimed; coverage is evaluated empirically.
* Note: Pyro keeps the guide parameters in a global store under a fixed name, so predictions are always made immediately after the corresponding fit; recycled priors are read from the fitted guide object.

## Requirements

Python 3.11+, `torch` (CPU), `pyro-ppl` 1.9, `numpy`, `pandas`, `scipy`, `openpyxl`, `matplotlib`, `pillow`.

## Reproducing the paper

From the released summaries (no data needed; regenerates Tables 2–5, Figures 2–5 and `key_numbers.json`):
```
python make_results.py results_real results_real_tempered results_sim results_sim_long tables figures_tiff results_sim_rev
python make_schematic.py Figure_1.png Figure_1.tif
```
From the production workbook (`data.xlsx`, available from the corresponding author with the permission of the production system):
```
python prep_real.py data.xlsx                     # cleaning counts
python cv_hyper.py data.xlsx results_cv/cv_results.csv
./run_field_all.sh                                # BNN, BNN-RE, LMM-RE (50 seeds) and BNN-RE-T -> out_real, out_real_t
./run_sim_all.sh data.xlsx 100                    # simulations -> out_sim, out_sim_rev, out_sim_long
./build_all.sh
```
Runs are independent over seeds and can be split across processes. One 1,500-epoch field fit takes about 5 s on one CPU core with the JIT ELBO; the batched simulation fits 100 replicates of one form in a few minutes per update sequence. The simulation uses the predictor rows of the production data; any matrix of 67 standardised inputs can replace the pool to run it without the proprietary file.

## December 2026 peer-review revision

The paper retains its original title **Bayesian neural network with random effects for ongoing interval forecasting of nursery mortality in commercial swine production**. The October code and original 50 Pyro fits and simulation summaries are retained. The additional production-data comparisons use 50 direct-PyTorch variational fits per predictor set (batch seed 567, independent variational random draws), with the same model specifications, priors, hyperparameters and 5,000 predictive draws per fit. The optimizer parameterization, initialization and random-number streams differ from Pyro; compare full and reduced predictor sets within the matched direct-PyTorch implementation. The full set has 43 fields (67 inputs); the reduced set excludes the four nursery-phase health-event fields and actual close-out week (38 fields, 55 inputs). Both sets use identical groups and close-out blocks and consecutive updating. This is a retrospective predictor-availability sensitivity analysis, not validation at a specified earlier prediction time. The unchanged initial BNN-RE is also evaluated. The 5,000 paired sow-source bootstrap resamples (seed 2026) quantify evaluation-sample variability conditional on the fits and observed updating path, not posterior sampling or refitting. The group precision analysis uses the full predictor set and includes an exploratory subgroup defined by the two recorded negative placement health statuses and lower historical mean log mortality (threshold: median across training sow-source levels). The original Pyro fits are not rerun here.

The independent calibration evaluation uses 100 independently generated datasets per functional form (seeds 1040–1139), with the original settings and fixed 96% calibration level. The frozen and tempered simulation comparisons use the first 20 datasets per form. These are independent simulated datasets, not repeated field model fits.

### Reproduce the reported revision aggregates (no confidential data required)

```sh
python reproduce_revision.py revision_reproduced
```

The script verifies the original 50-fit means, fresh simulation outputs, all 50-fit predictor-sensitivity aggregate comparisons and Table 6. The public summaries contain no individual predictions or source identifiers. Actual bootstrap resampling and model fitting require the authorized production workbook. The archived `verified_numbers.json` and `field_group_precision_50.json` include the current field summaries; earlier 20-fit field aggregates are superseded. The `all_254` summary includes the initial test block, whereas `updated_202` excludes it. Coverage is a proportion; interval widths and RMSE are on the log-mortality scale.

### Rerun the field analyses (authorized workbook required)

From the repository root, using paths outside the repository for private data and predictions:

```sh
for set in full no_events_week; do
  THREADS=2 python field_predictor_sensitivity.py /secure/path/data.xlsx /secure/private/$set 50 567 "$set"
done
python summarize_predictor_sensitivity.py /secure/path/data.xlsx /secure/private new_aggregates 567
python summarize_group_precision.py /secure/path/data.xlsx /secure/private/full/field_567.npz new_aggregates
```

The resulting aggregate CSVs and JSON can be compared directly with the published summaries. Do not commit the workbook, model checkpoints, private prediction NPZ files, or source identifiers. The legacy `field_torch.py` and `summarize_revision.py` are retained for provenance and the optional original-Pyro check, not for generating the current 50-fit predictor-sensitivity summaries.

### Rerun the independent simulations (authorized workbook required)

```sh
for form in linear nonlinear nn; do
  python sim_fresh_frozen.py /secure/path/data.xlsx /secure/private/fresh_$form $form 20
done
python summarize_revision.py /secure/path/data.xlsx /secure/private /secure/fresh_sim_aggregates
for start in 20 40 60 80; do
  for form in linear nonlinear nn; do
    python sim_calibration_extension.py /secure/path/data.xlsx /secure/private/cal_${form}_${start} $form $start 20
  done
done
python summarize_calibration_extension.py /secure/private /secure/fresh_sim_aggregates /secure/fresh_sim_aggregates/fresh_sim_replicates.csv
```

The legacy summarizer generates the first 20 independent simulation replicates and descriptive summaries. Do not replace the current 50-fit field summaries with its legacy field output. Only complete balanced batches enter the calibration extension. All private NPZ files remain outside the release.

### Optional independent verification in the original Pyro environment

`validate_field_pyro.py` implements the matched full-predictor comparison using the original Pyro functions and seeds 567–616, saving predictions before another fit resets the parameter store. It was syntax checked but not executed because Pyro was unavailable. If rerun, compare the resulting aggregates separately; do not overwrite the direct-PyTorch predictor-sensitivity results. The original `build_all.sh` is the historical full project build script; its private directories are not part of the release.

Environment for the additional analyses: Python 3.13, PyTorch 2.10 CPU, NumPy 2.3, pandas 2.2, SciPy 1.17 and openpyxl 3.1. The aggregate reconstruction and the matched 50-fit field summaries have been checked. This code and the accompanying aggregate results correspond to the December 2026 revised manuscript.
