# Understanding and Predicting Flight Delays

CSCI-UA 381 final project by Adelyn Li and Xingye Chen. Explores flight delay patterns, compares airlines and routes, and predicts arrival delays using statistical analysis and machine learning.

## Overview

- Analyze temporal patterns and airline performance.
- Examine factors associated with arrival delays using hypothesis tests and regression.
- Compare Linear Regression, Logistic Regression (L1, L2, and Elastic Net), Decision Trees, and XGBoost.
- Explore hypothetical airline options through an interactive route comparison widget.

A flight is classified as delayed when it arrives **15 minutes or more late**. Models train on 2019–2021 data, validate on 2022, and test on January–August 2023.

## Getting started

Download the [Kaggle flight delay sample](https://www.kaggle.com/datasets/patrickzel/flight-delay-and-cancellation-dataset-2019-2023/data) and extract `flights_sample_3m.csv` into this directory. The CSV is excluded from Git.

Install the dependencies in a Python environment:

```bash
python -m pip install jupyterlab pandas numpy matplotlib seaborn scipy statsmodels "scikit-learn>=1.8" xgboost threadpoolctl ipywidgets
```

On macOS, XGBoost also requires `brew install libomp`.

Launch Jupyter from this directory:

```bash
jupyter lab Flight_Delay_Analysis_and_Prediction_Final.ipynb
```

Run the cells in order. The final interactive section requires the earlier data preparation and model training cells to finish first. Loading the dataset and fitting models may take time and substantial memory.

## Files

- `Flight_Delay_Analysis_and_Prediction_Final.ipynb` — executed report, static example and interactive comparison.
- `Flight_Delay_Analysis_and_Prediction.ipynb` and `Flight_Delay_Analysis_and_Prediction_Revised.ipynb` — earlier drafts.
- `Flight_Delay_Analysis_and_Prediction_ver*.ipynb` — versioned notebooks.
- `Final project CS-381.pdf` — project proposal.

## Limitations

Delay modeling excludes cancelled and diverted flights. Findings describe associations, and sample counts do not represent national flight volumes. The interactive comparison uses hypothetical options and uncalibrated risk scores; it does not provide live flight availability or booking guarantees.
