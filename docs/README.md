# Research methodology

Original thesis: Machine Learning Model for Eurovision Song Contest Results Estimation, June 2025.

```mermaid
flowchart TD
 A[Historical scores, sentiment, odds, polls, contextual features] --> B[Cleaning, missing values, scaling]
 B --> C[Feature selection]
 C --> D[GradientBoostingRegressor and GridSearchCV]
 D --> E[Predict target year]
 E --> F[Temperature-scaled softmax T=4.2]
 F --> G[Streamlit ranking and evaluation]
```

The thesis reports Spearman 0.71 and MAE rank 4.25 for 2025. These metrics have not been reproduced. The reconstructed 2022 baseline uses a reduced feature set and does not implement the complete original research model.
