# PhyStack-RK: upper-ocean salinity from temperature-only Argo profiles

PhyStack-RK reconstructs practical salinity from Argo temperature profiles and gives calibrated
95 % prediction intervals. It combines:

1. a **Depth-Attention Profile Transformer (DAPT)** that treats each pressure level as a token and
   returns a heteroscedastic Gaussian prediction;
2. a **shrinkage super-learner** that stacks DAPT with SVR, CatBoost, an MLP and a 1D-CNN using
   non-negative weights shrunk towards equal weights;
3. **adaptive residual kriging**: a spatio-temporal Gaussian process on the stacking residuals whose
   weight is selected by inner cross-validation, so the correction is applied only when it lowers
   the cross-validated error;
4. **locally adaptive split-conformal prediction intervals**.

The repository also contains the full benchmark: eleven tuned baselines, nested float-grouped and
spatial-block cross-validation over several seeds, statistical tests, figures and SHAP analysis.

This is the code of the article *"Reconstructing upper-ocean salinity from temperature-only Argo
profiles with a depth-attention transformer stack, adaptive residual kriging and conformal
prediction intervals"* (M. Burukanli, submitted to *Computers & Geosciences*).

## Requirements

- Python 3.8 or later. Tested with Python 3.8 (Windows 10, CPU) and Python 3.13 (Linux, NVIDIA L4 GPU).
- The packages in `requirements.txt`: NumPy, pandas, SciPy, scikit-learn, PyTorch, XGBoost,
  LightGBM, CatBoost, Optuna, SHAP, statsmodels, scikit-posthocs, matplotlib, seaborn, openpyxl,
  PyYAML, tabulate and Jinja2. All are free and open source.
- A CUDA-capable GPU speeds up the full benchmark but is not required. The quick test runs on a CPU.

## Installation

Download the repository: on its GitHub page, click the green "Code" button and choose "Download ZIP"
(then unpack it), or copy the HTTPS address shown there and run `git clone <address>`. Then install the
packages:

```bash
cd PhyStack-RK
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

For a GPU, install the PyTorch build that matches your CUDA version first
(see https://pytorch.org/get-started/locally/), then run the command above.

## Quick test

The quick test checks that the installation works and shows how the method is used. It takes a few
minutes on a CPU (3.3 min for S100 and 3.7 min for S1050 on a Windows 10 computer without a GPU).

```bash
python examples/quick_test.py                  # salinity at 100 dbar (S100)
python examples/quick_test.py --target S1050   # mean salinity over 10-50 dbar
```

What it does: it loads the bundled profiles in `data/profiles_qc.csv`, holds out one fold of the
float-grouped cross-validation used in the paper (seed 42, fold 1 of 5; the test profiles come from
floats that are not in the training set), and fits PhyStack-RK and a tuned Ridge baseline on the
remaining profiles. To keep it short it uses one DAPT network instead of two, three inner folds,
default base-learner hyperparameters and at most 60 training epochs. It then checks that

- the predictions are finite,
- the coefficient of determination of PhyStack-RK is at least 0.80,
- the coverage of the 95 % intervals is between 0.85 and 1.00,
- every prediction lies inside its interval,
- the stacking weights are non-negative and sum to one, and the kriging weight is in [0, 1].

Expected output (the last lines; numbers can differ slightly between platforms and library versions):

```text
Data: 834 profiles, 99 floats, 69 input features
Target S100 | float_group CV, seed 42, fold 1/5: 668 training / 166 test profiles from unseen floats | device: cpu
  Ridge: RMSE=0.1833  MAE=0.1169  R2=0.8638
  PhyStack-RK: RMSE=0.1061  MAE=0.0630  R2=0.9544
PhyStack-RK stacking weights: DAPT=0.36, SVR=0.10, CatBoost=0.13, MLP=0.23, CNN1D=0.18
Kriging weight lambda* = 0.25
95 % conformal intervals: coverage (PICP) = 0.982, mean width (MPIW) = 0.4043
[PASS] predictions are finite and one per test profile
[PASS] PhyStack-RK R2 >= 0.8
[PASS] interval coverage within [0.85, 1.0]
[PASS] every prediction lies inside its interval
[PASS] stacking weights are non-negative and sum to 1
[PASS] kriging weight lambda* lies in [0, 1]
QUICK TEST PASSED: all 6 checks passed
```

The reduced budget and a single fold give larger errors than the paper (RMSE 0.083-0.093 over all
folds and seeds); the quick test checks that the method works, not the published numbers. Those come
from `run_all.py` below.

The script exits with code 0 when every check passes. It writes to `examples/output/`:

| File | Content |
|------|---------|
| `quick_test_S100_predictions.csv` | one row per test profile: position, time, true salinity, PhyStack-RK prediction, 95 % interval bounds, Ridge prediction |
| `quick_test_S100_PhyStack-RK.json`, `quick_test_S100_Ridge.json` | run records (metrics, weights, kriging weight, interval scores, timings), in the same format as the benchmark |
| `quick_test.log` | log of the run |

## Reproducing the results of the paper

`run_all.py` is the single entry point. It runs four stages: exploratory analysis (`eda`), nested
cross-validation of all models (`train`), tables, statistical tests and figures (`analyze`), and SHAP
analysis (`interpret`).

```bash
python run_all.py                                     # all stages with config.yaml
python run_all.py --stage train                       # one stage: eda | train | analyze | interpret
python run_all.py --preset quick --out results_quick  # whole pipeline with one seed and a small tuning budget
python run_all.py --data path/to/profiles_qc.csv      # another copy of the data
```

The protocol is set in `config.yaml`: targets, seeds, folds, models, tuning budget and PhyStack-RK
settings. The full benchmark has 810 units (cross-validation design x target x seed x fold x model)
and took 9 h 50 min on one NVIDIA L4 GPU. The `quick` preset takes about one hour on a Colab T4 GPU.

Each unit is saved as one JSON file under `results/runs/` as soon as it finishes. Running the same
command again skips finished units, so an interrupted run continues where it stopped. The `analyze`
and `interpret` stages rebuild every table and figure from these files.

Outputs:

| Path | Content |
|------|---------|
| `results/eda/` | descriptive tables and figures of the data |
| `results/runs/<scheme>/<target>/seed_<s>/fold_<k>/<model>.json` | one record per unit |
| `results/analysis/<scheme>/<target>/{tables,figures}/` | accuracy, statistical tests, ablation, uncertainty, spatial error |
| `results/analysis/ALL_RESULTS.xlsx`, `results/analysis/RESULTS_SUMMARY.md` | all tables in one workbook; summary |
| `results/interpretability/` | SHAP values and DAPT attention |
| `results/logs/` | log, configuration and software versions of every launch |

`notebooks/PhyStack_RK_Colab.ipynb` runs the same pipeline on Google Colab and keeps the results on
Google Drive, so a disconnected session can resume.

The scripts in `paper_scripts/` build the composite figures and supplementary tables of the article
from a finished results folder:

```bash
python paper_scripts/make_workflow_figure.py figures/              # workflow schematic (Figure 2)
python paper_scripts/make_new_figures.py results/ figures/         # stacking weights; RMSE by latitude band
python paper_scripts/make_supplementary.py results/ supplementary/ # supplementary tables
```

## Data

`data/profiles_qc.csv` contains 834 quality-controlled Argo temperature profiles of the North Atlantic
(60-10 deg W, 40-65 deg N, January-March 2023) from 99 floats, with temperature interpolated to 39
pressure levels (10-200 dbar) and the two salinity targets (S100 and S1050). It is an unmodified copy of
`processed/profiles_qc.csv` from

> Chouaf, A. (2026). Quality-controlled Argo temperature profiles and subsurface salinity on regular
> spatial lattices, North Atlantic, January-March 2023. Mendeley Data, Version 1.
> https://doi.org/10.17632/mhdd9nr54t.1

which is distributed under the Creative Commons Attribution 4.0 licence (CC BY 4.0). See
`data/README.md` for the columns. The maps of the `eda` stage draw coastlines only when the complete
Mendeley dataset is used (`--data` pointing to its zip file or folder).

These data were collected and made freely available by the International Argo Program and the national
programs that contribute to it (https://argo.ucsd.edu, https://www.ocean-ops.org). The Argo Program is
part of the Global Ocean Observing System. Argo data: https://doi.org/10.17882/42182.

## Repository layout

| Path | Content |
|------|---------|
| `run_all.py` | entry point of the benchmark (stages `eda`, `train`, `analyze`, `interpret`) |
| `config.yaml` | experimental protocol and presets |
| `examples/quick_test.py` | quick test (see above) |
| `src/data.py`, `src/features.py` | data loading; physics-informed descriptors of the temperature profile |
| `src/cv.py` | seeded float-grouped and spatial-block cross-validation |
| `src/models.py`, `src/nets.py` | eleven baselines with Optuna search spaces; PyTorch MLP, 1D-CNN and DAPT |
| `src/proposed.py` | PhyStack-RK: shrinkage stacking, adaptive residual kriging, conformal intervals |
| `src/runner.py` | nested multi-seed cross-validation with one checkpoint per unit |
| `src/metrics.py`, `src/stats_tests.py` | accuracy and interval metrics; Friedman/Nemenyi, Wilcoxon, corrected t-test, bootstrap |
| `src/analysis.py`, `src/eda.py`, `src/interpret.py`, `src/plotting.py` | tables, figures, SHAP analysis, plot style |
| `notebooks/PhyStack_RK_Colab.ipynb` | Google Colab notebook |
| `paper_scripts/` | composite figures and supplementary tables of the article |
| `data/` | bundled profile dataset (CC BY 4.0) |

## Licence

The code is released under the MIT licence (see `LICENSE`). The bundled dataset in `data/` keeps its
own licence, CC BY 4.0, and must be cited as shown above.

## Contact

Mehmet Burukanli, Department of Computer Engineering, Bitlis Eren University, Bitlis, Türkiye.
E-mail: mburukanli@beu.edu.tr. Questions and bug reports can also be opened as GitHub issues.
