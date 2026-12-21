# Data

The real-data experiment reads `<name>_original.csv` from this folder:

- `pbc_original.csv`: PBC (Therneau and Grambsch, 2000), 418 patients, 161 events, 17 covariates.
- `nacd_original.csv`: NACD (Haider et al., 2020), 2,395 patients, 1,522 events, 48 covariates.

Expected format: one row per patient, numeric and complete covariates (categorical variables
one-hot encoded), a `time` column (observed time) and an `event` column (1 = event, 0 = censored).
The single-covariate Weibull model uses the column named `age`
(change it with `--single-covariate pbc=<column>`).

The datasets are not included in this repository. Check their license before adding them.
