# Concrete Compressive Strength Prediction

A machine learning regression project that predicts the compressive strength of concrete (in MPa) from its mixture composition and curing age, and compares seven models against a baseline.

**Best result:** Gradient Boosting and XGBoost performed almost identically on the test set (R² about 0.9335, RMSE about 4.45 MPa). A baseline that always predicts the average strength scores R² of about 0.

## Dataset

[Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength), UCI Machine Learning Repository (ID 165). It has 1,030 observations, 8 input features (cement, blast furnace slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate, age) and 1 target (compressive strength in MPa). After removing 25 exact duplicate rows, 1,005 observations remain.

Source: Yeh, I.-C. (1998). Modeling of strength of high-performance concrete using artificial neural networks. *Cement and Concrete Research*, 28(12), 1797-1808.

## Method

1. Load and inspect the data, check for missing values and duplicates
2. Clean the data (remove duplicates)
3. Exploratory data analysis (correlations, scatter plots)
4. 80/20 train-test split (`random_state=42`: 804 training rows, 201 test rows)
5. Baseline model, then Linear Regression, Decision Tree, Random Forest, KNN, SVR, Gradient Boosting and XGBoost
6. Hyperparameters chosen with 5-fold cross-validation on the training data (grid search for SVR, Gradient Boosting and XGBoost)
7. Comparison with MAE, RMSE and R², then feature importance and residual analysis

## Results (test set)

| Model | MAE | RMSE | R² |
| --- | --- | --- | --- |
| Baseline (mean) | 13.9719 | 17.2964 | -0.0028 |
| Linear Regression | 8.8953 | 11.1913 | 0.5802 |
| Decision Tree | 3.8054 | 6.0043 | 0.8792 |
| Random Forest (200 trees) | 3.5263 | 5.1950 | 0.9095 |
| KNN (K=3) | 6.4519 | 8.7244 | 0.7449 |
| SVR (tuned) | 4.0306 | 6.2973 | 0.8671 |
| Gradient Boosting (tuned) | 2.9278 | 4.4552 | 0.9335 |
| XGBoost (tuned) | 3.0211 | 4.4540 | 0.9335 |

Age and Cement were the two most important features in both boosting models. The differences between Gradient Boosting and XGBoost are too small to call either one better.

## Limitations

- One dataset and one train-test split; no external validation.
- The test set was used to compare decision tree and Random Forest settings, so the test scores are comparative project results, not a fully independent final estimate.
- The split is random and the same mixture appears at several ages, so scores may be slightly optimistic.
- Several of the best Gradient Boosting and XGBoost settings sit at the edge of the grids searched.
- Feature importance describes how the models used each input. It does not prove cause and effect.

## Files

- `01_concrete_strength_prediction.ipynb`: the full analysis, with explanations after each step
- `concrete_EDA_report.pdf`: the exploratory plots (correlation chart, scatter plots, correlation matrix), created by the notebook
- `Concrete_Compressive_Strength_ML_Project_Report.docx`: the written project report

## How to run

```bash
pip install pandas numpy matplotlib scikit-learn xgboost ucimlrepo notebook
jupyter notebook 01_concrete_strength_prediction.ipynb
```

Run the cells from top to bottom. An internet connection is needed to download the dataset.
