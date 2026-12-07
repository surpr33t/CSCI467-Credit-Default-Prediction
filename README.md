# Explainable Credit Default Prediction with Cost-Sensitive Lending Decisions

**Author:** Surpreet Kaur  
**Course:** USC CSCI 467 - Foundations of Machine Learning  
**Semester:** Fall 2026

## Project Overview

This project investigates credit default prediction using the Home Credit
Default Risk dataset. It compares logistic regression and LightGBM
baselines with engineered financial features, external credit score
summaries, and aggregated credit bureau history.

The final pipeline incorporates class weighting, out-of-fold probability
calibration, cost-sensitive decision thresholds, SHAP explanations,
manual error analysis, and paired bootstrap confidence intervals.

## Repository Structure

- `notebooks/`: Complete experimental implementation.
- `figures/`: Generated experimental visualizations.
- `results/`: Experimental results and evaluation metrics.
- `requirements.txt`: Python package dependencies.

## Dataset

Home Credit Default Risk:
https://www.kaggle.com/competitions/home-credit-default-risk/data

Download the following files and place them inside a local `data/` directory:

- application_train.csv
- bureau.csv

The original datasets are not included in this repository.

## Environment Setup

The project was developed using Python 3.14.2.

On macOS, LightGBM may require OpenMP:

```bash
brew install libomp
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name csci467-credit
```

## Reproducing Results

From the repository root, run:

```bash
jupyter nbconvert --to notebook --execute notebooks/CSCI467_Credit_Default_Final_Project.ipynb --ExecutePreprocessor.kernel_name=csci467-credit --ExecutePreprocessor.timeout=1800 --output CSCI467_Credit_Default_Reproduced.ipynb
```

Alternatively, open the original notebook in Jupyter and execute all
cells sequentially.

The notebook generates evaluation CSV files and figures in the
corresponding output directories.

All experiments use a fixed random seed of 42.

## Held-Out Test Results

| Model | Average Precision | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.2222 | 0.7483 |
| Baseline LightGBM | 0.2437 | 0.7598 |
| Bureau-Enhanced LightGBM | 0.2553 | 0.7692 |
| Final Calibrated Model | 0.2532 | 0.7679 |

The final model improves average precision by 3.88% relative to baseline
LightGBM and achieves lower test decision cost across all five evaluated
cost ratios when thresholds are independently selected on development data.

The unweighted bureau-enhanced model remains competitive, indicating
that class weighting and calibration do not consistently improve upon
strong feature engineering and threshold optimization.

## Limitations

The evaluated cost ratios are hypothetical rather than measured lending
losses. SHAP explanations describe model behavior and do not establish
causality or fairness. Further temporal validation and subgroup fairness
evaluation would be necessary before real-world deployment.

## Note on Outputs

Saved notebook outputs are cleared, and applicant-level error-analysis files are excluded as a data-sharing precaution. Aggregate results are available in results/ and figures/. Running the notebook regenerates all experimental outputs.
