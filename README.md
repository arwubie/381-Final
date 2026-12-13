# Understanding and Predicting Flight Delays

CSCI-UA381 final project by Adelyn Li (ml9007) and Xingye Chen (xc2735), Group 5. We analyze when arrival delays are more common, how they vary across airlines and routes, and how much travelers can learn from information available before departure.

## Project background

We began by exploring e-commerce purchase behavior. After working through the initial analysis, we found that the dataset limited the questions we could investigate. We looked for a new dataset and chose a three-million-record sample of U.S. flights covering January 2019 through August 2023. It let us study a practical question from several angles. When a traveler has a choice of flights, how much can the route, carrier, and scheduled departure time tell them about delay risk?

## Analysis

- **Data preparation.** We classified an arrival as delayed when it was **15 minutes or more late**. We reported cancellations and diversions separately and used completed, non-diverted flights with a recorded arrival delay for arrival analysis. We converted scheduled departure times to local hours and treated opposite directions as separate routes.
- **Exploration and statistical analysis.** We examined delay severity, compared seasonal patterns over the same months each year, and compared airlines and directional routes. We used matched dates for the morning-versus-evening comparison, weekly resampling for airline effect size intervals, and regression with standard errors clustered by date and route.
- **Prediction and validation.** We trained on 2019–2021 flights, validated on 2022, and tested on January–August 2023. We compared logistic regression, a decision tree, and XGBoost with a majority-class baseline. For delay minutes, we compared ordinary and signed-log linear regression with the training mean and median. Predictors include scheduled information and rates from past flights. Actual departure delay is used only in descriptive analysis.
- **Interactive comparison.** The notebook compares hypothetical airlines for a route, date, and local departure hour. It shows historical rates and sample sizes alongside model scores. A worked example is visible without running the widget.

## Key findings

- **Delay patterns changed across years.** Among January–August flights, the highest monthly delay rate occurred in June or July in four of the five years. February was the peak in 2020. Across matched dates, evening flights had a delay rate **10.54 percentage points higher** than morning flights (95% confidence interval of **9.58 to 11.49 points**).
- **Route context matters.** Airline differences accounted for about **0.39%** of the variation in signed arrival-delay minutes in the pooled sample. Comparing airlines on the same directional route gives travelers more relevant context, especially when sample sizes are large enough to support the comparison.
- **Advance predictions were modest.** The selected XGBoost model achieved a test ROC-AUC of **0.638**. The lowest-scored fifth of test flights had a **12.95%** observed delay rate, versus **37.27%** in the highest-scored fifth. The model underestimated delay rates across all five groups. The signed-log regression improved mean absolute error by only **0.40 minutes** over the training-median baseline, so the widget focuses on broad delay risk.

## Contributions

We both worked on the initial e-commerce exploration and decided together to switch to flight delays when the original dataset limited the questions we could answer.

- **Adelyn Li (ml9007, `arwubie`)** found the flight dataset and designed and implemented the charts. For the final notebook, Adelyn integrated the analyses, proposed and built the interactive airline comparison with dropdown controls, and polished the presentation and documentation.
- **Xingye Chen (xc2735, `xc2735-crypto`)** developed the data cleaning pipeline that prepared the flight records for analysis. In the revised notebook, Xingye streamlined the analytical approach and focused it on the project’s research questions.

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

- **Final Executed** · [Flight_Delay_Analysis_and_Prediction_Final.ipynb](Flight_Delay_Analysis_and_Prediction_Final.ipynb)
- **Earlier drafts** · All other flight-delay notebooks.
- **Dependencies** · `requirements.txt`
- **Project proposal** · `Final project CS-381.pdf`

## Limitations

Delay modeling excludes cancelled and diverted flights. Findings describe associations, and sample counts do not represent national flight volumes. The interactive comparison uses hypothetical options and uncalibrated risk scores; it does not provide live flight availability or booking guarantees.
