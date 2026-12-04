# Customer churn prediction

A random forest that predicts which energy customers will leave, built for the
BCG Data Science Job Simulation on Forage (2025).

## Data

`data_for_predictions.csv` from the simulation: 14,606 customers and 61 features
after cleaning (consumption, margins, tenure and price changes). The file is not
in this repo. Put it in a `data/` folder next to the notebook to run it.

## Approach

- Stratified 80/20 split, because only about 10% of customers churn.
- `RandomForestClassifier(n_estimators=100, random_state=42)`.

## Result

| Metric | Value |
| --- | --- |
| Accuracy | 0.91 |
| Precision (churn) | 0.89 |
| Recall (churn) | 0.09 |
| F1 (churn) | 0.16 |

The accuracy looks good, but it is mostly the model predicting "stays". It finds
only 9% of the customers who actually leave. For a retention team that is the
number that matters, so this model is not ready to use.

## What I would do next

- Weight the classes or resample, so the model is penalised for missing churners.
- Choose the decision threshold from the precision and recall curve, not 0.5.
- Report recall on churners first, and accuracy last.

## Run it

```
pip install pandas numpy scikit-learn seaborn matplotlib
jupyter notebook churn_random_forest.ipynb
```
