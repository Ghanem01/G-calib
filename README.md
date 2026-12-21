# G-Calib: Model Calibration Under Right-Censoring

Code accompanying the paper **"G-Calib: Model Calibration Under Right-Censoring"** (under review at AISTATS 2027).
The paper is in [`paper/G_Calib_Model_Calibration.pdf`](paper/G_Calib_Model_Calibration.pdf).

## Summary

Checking whether a survival model is **calibrated** (whether its predicted survival probabilities
match what actually happens) is hard when part of the data is right-censored.
D-calibration and A-calibration test calibration over the whole follow-up distribution using the
probability integral transform (PIT) and a Pearson chi-squared statistic. A-calibration handles
censoring by counting only observed events and adjusting the expected counts for censoring.

With small validation samples or heavy censoring, few events fall in each calibration interval,
and that is where Pearson's statistic is least reliable. **G-calibration** keeps the censoring-aware
counts of A-calibration and replaces the Pearson statistic with a likelihood-ratio (G²) type statistic.
Because the observed and expected totals of A-calibration do not coincide, the classical G² statistic
has to be corrected:

$$G_{A,n} = 2\sum_{k=1}^{K}\left[N_{nk}\log\frac{N_{nk}}{E_{nk}} - N_{nk} + E_{nk}\right]$$

where $N_{nk}$ is the number of observed events in interval $k$ and $E_{nk}$ the censoring-adjusted
expected count (the same counts as A-calibration).

**Theory.** Under the null hypothesis (well-calibrated model), $G_{A,n}$ differs from the
A-calibration statistic by $O_p(n^{-1/2})$, so it has the same asymptotic $\chi^2_K$ distribution.

## Main results

- **Type-I error (Table 1).** For n ≥ 500, both tests are close to the nominal 5% level, except
  G-calibration under 80% censoring (about 6.2–6.7%). In small samples both tests are somewhat
  liberal, and neither is uniformly more liberal: G-calibration rejects more often at 20–50%
  censoring and less often at 80% (2.8% vs. 8.8% at n = 50). So the power gains below are not
  explained by a larger false-rejection rate.
- **Controlled misspecification (Figure 1).** G-calibration is more powerful in small samples,
  mainly when λ < 1: at λ = 0.6 and n = 50 it rejects about 20–30 points more often.
  At n = 500 the two tests are almost identical.
- **Power vs. censoring (Figure 2).** The tests agree when many events are observed. G-calibration
  gains power as events per interval become scarce: with omitted covariates at n = 50 and 50%
  censoring, the power is 67% for G vs. 28% for A. The gain is 4–11 points for the fixed parametric
  misspecification, and up to 18 points for non-proportional hazards (33% vs. 15% at n = 500,
  80% censoring). At 90% censoring and above, both tests become unreliable and their ordering can reverse.
- **Real data (Table 2).** On PBC (about 48 test events), the two tests can disagree markedly,
  in a direction that depends on the model (Weibull, all covariates: 58.7% G vs. 35.6% A;
  RSF: 25.1% G vs. 37.2% A). On NACD (about 456 test events) they differ by less than 4 points.
- **Conclusion.** G-calibration is a finite-sample alternative to A-calibration, most useful with
  small validation samples or heavy censoring, not a uniform replacement for it.

## Installation

Python 3.9+.

```bash
git clone <this-repository>
cd g-calib
pip install -r requirements.txt
```

All scripts are in the repository root because they import each other
(`run_real_data_calibration.py` and `run_real_data_kappa.py` are shared modules).
Results are written to `outputs/` (not versioned). Use `--jobs` to set the number of CPU workers
(default 14–32 depending on the script).

## Running the experiments

### Type-I error: Table 1 (memoryless) and Table 4 (uniform)

```bash
python run_ag_type1_table_K10.py
python run_ag_type1_table_K10.py --mechanisms Uniform --output-dir outputs/ag_type1_table_K10_uniform
```
Output: `type1_table_memoryless.csv` (and `_uniform`), formatted as "A / G".

### Power across censoring rates: Figure 2 (memoryless) and Figure 4 (uniform)

```bash
python run_ag_omitted_covariates_power_vs_censoring_K10.py   # omitted covariates
python run_ag_fixed_lambda_power_vs_censoring_K10.py         # fixed lambda = 0.8
python run_nph_fixed_ph_power_vs_censoring.py                # non-proportional hazards (gamma = 3)

python plot_combined_power_figure.py \
  --omitted-summary-csv outputs/ag_omitted_covariates_power_vs_censoring_K10/omitted_covariates_power_summary.csv \
  --fixed-summary-csv   outputs/ag_fixed_lambda_power_vs_censoring_K10/fixed_lambda_power_summary.csv \
  --nph-summary-csv     outputs/nph_fixed_ph/nph_fixed_ph_power_summary.csv \
  --mechanism Memoryless --bands
```
Use `--mechanism Uniform` for Figure 4. Figures go to `outputs/combined_power_figures/` (PNG and PDF).

### Real data: Table 2 and Table 3

Place the datasets in `data/` (see [`data/README.md`](data/README.md)), then:

```bash
python run_real_data_case_study.py --datasets pbc nacd           # 1000 splits x 3 models
python make_paper_csv.py --runs-csv outputs/case_study/case_study_runs.csv --datasets pbc nacd
python table_rows.py     --runs-csv outputs/case_study/case_study_runs.csv --datasets pbc nacd
```
For a quick test, add `--max-runs 5` to the first command.

## Repository structure

```
g-calib/
├── README.md
├── requirements.txt
├── paper/G_Calib_Model_Calibration.pdf
├── data/                                    # datasets (see data/README.md)
├── run_real_data_calibration.py             # shared: A/G counts and statistics, Weibull fit, splits
├── run_real_data_kappa.py                   # shared: Weibull/RSF wrappers (+ an extra experiment)
├── run_ag_type1_table_K10.py                # Tables 1 and 4
├── run_ag_omitted_covariates_power_vs_censoring_K10.py   # Figures 2 and 4
├── run_ag_fixed_lambda_power_vs_censoring_K10.py         # Figures 2 and 4
├── run_nph_fixed_ph_power_vs_censoring.py                # Figures 2 and 4
├── plot_combined_power_figure.py            # Figures 2 and 4 (plot)
├── run_real_data_case_study.py              # Tables 2 and 3
├── make_paper_csv.py, table_rows.py, summarize_case_study.py   # real-data tables
└── extra/                                   # scripts for experiments not reported in the paper
```

## Reproducibility

Every configuration uses its own NumPy generator seeded by a `SeedSequence` built from a fixed base
seed and the configuration values, so each result can be reproduced independently. Computations
run on CPU only.

## Not yet included

- The script for Figures 1 and 3 (power as a function of λ).
- Table 5 (K = 5 and K = 20 intervals): `run_ag_type1_table_K10.py` currently only accepts K = 10.
