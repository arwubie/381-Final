# Understanding and Predicting Flight Delays

CSCI-UA381 final project by Adelyn Li and Xingye Chen. Explores flight delay patterns, compares airlines and routes, and predicts arrival delays using statistical analysis and machine learning.

## Overview

- Analyze temporal patterns and airline performance.
- Examine factors associated with arrival delays using hypothesis tests and regression.
- Compare Linear Regression, Logistic Regression (L1, L2, and Elastic Net), Decision Trees, and XGBoost.
- Explore hypothetical airline options through an interactive route comparison widget.

A flight is classified as delayed when it arrives **15 minutes or more late**. Models train on 2019–2021 data, validate on 2022, and test on January–August 2023.

## Getting started

Open the [Kaggle dataset page](https://www.kaggle.com/datasets/patrickzel/flight-delay-and-cancellation-dataset-2019-2023/data), click **Download**, and extract `flights_sample_3m.csv` beside the final notebook. The analysis uses the 3-million-row sample. The local CSV is ignored by Git.

From this directory, create a fresh environment with Python 3.13, the version used for the saved run. On macOS, install the OpenMP runtime with `brew install libomp` if needed by XGBoost.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab Flight_Delay_Analysis_and_Prediction_Final.ipynb
```

In JupyterLab, choose **Kernel → Restart Kernel and Run All Cells**. Loading the dataset and fitting models can take several minutes. The notebook uses the fixed seed `381` for sampling, bootstrapping, and models that use randomness.

## Files

- `Flight_Delay_Analysis_and_Prediction_Final.ipynb` — executed report, static example and interactive comparison.
- `requirements.txt` — Python dependencies for the notebook.
- `Flight_Delay_Analysis_and_Prediction.ipynb` and `Flight_Delay_Analysis_and_Prediction_Revised.ipynb` — earlier drafts.
- `Flight_Delay_Analysis_and_Prediction_ver*.ipynb` — versioned notebooks.
- `Final project CS-381.pdf` — project proposal.

## Limitations

Delay modeling excludes cancelled and diverted flights. Findings describe associations, and sample counts do not represent national flight volumes. The interactive comparison uses hypothetical options and uncalibrated risk scores; it does not provide live flight availability or booking guarantees.
