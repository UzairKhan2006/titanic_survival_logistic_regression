# Titanic Survival Prediction with Logistic Regression

An end-to-end machine learning pipeline that predicts whether a passenger survived the Titanic disaster, using seaborn's built-in `titanic` dataset and scikit-learn.

## Project Overview

| Item | Details |
|---|---|
| **Task** | Binary classification (survived = 1, died = 0) |
| **Dataset** | `seaborn.load_dataset("titanic")` (891 passengers) |
| **Model** | Logistic Regression |
| **Preprocessing** | Imputation, scaling, one-hot encoding (inside a single `Pipeline`) |
| **Evaluation** | Accuracy, ROC AUC, confusion matrix, cross-validation |
| **Expected performance** | About 78-82% accuracy |

## Features Used

| Type | Columns | Preprocessing |
|---|---|---|
| Numerical | `age`, `sibsp`, `parch`, `fare` | Median imputation + `StandardScaler` |
| Categorical | `pclass`, `sex`, `embarked` | Most-frequent imputation + `OneHotEncoder` |

### Columns removed

| Column | Reason |
|---|---|
| `alive` | Target leakage (same as `survived`) |
| `class`, `embark_town` | Duplicates of `pclass`, `embarked` |
| `who`, `adult_male`, `alone` | Derived from other columns |
| `deck` | About 77% missing values |

## Pipeline Steps

1. **Load and inspect** the data (shape, types, missing values).
2. **Select features and target.**
3. **Split** into train/test (80/20, stratified, `random_state=42`).
4. **Preprocess** with `ColumnTransformer` (impute, scale, encode).
5. **Train** `LogisticRegression(max_iter=1000)` inside a `Pipeline`.
6. **Evaluate** on the test set (accuracy, AUC, confusion matrix, classification report).
7. **Tune** the regularization strength `C` with `GridSearchCV` (5-fold CV).
8. **Interpret** coefficients and odds ratios.
9. **Save** the best model with `joblib`.

Because preprocessing lives inside the pipeline, scaling and encoding are learned only from training data, which prevents data leakage.

## Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

Python 3.8+ is recommended.

## Usage

### Train

```python
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
import joblib

df = sns.load_dataset("titanic")
num_cols = ["age", "sibsp", "parch", "fare"]
cat_cols = ["pclass", "sex", "embarked"]

X, y = df[num_cols + cat_cols], df["survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("encoder", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

model = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])

grid = GridSearchCV(model, {"clf__C": [0.01, 0.1, 1, 10, 100]}, cv=5, scoring="roc_auc")
grid.fit(X_train, y_train)

print("Best params:", grid.best_params_)
print("Test AUC:", grid.score(X_test, y_test))
joblib.dump(grid.best_estimator_, "titanic_logreg.pkl")
```

### Predict on new passengers

Pass raw, unprocessed columns. The pipeline handles everything else.

```python
import joblib, pandas as pd

model = joblib.load("titanic_logreg.pkl")

new = pd.DataFrame([{
    "age": 25, "sibsp": 0, "parch": 0, "fare": 80.0,
    "pclass": 1, "sex": "female", "embarked": "C"
}])

print(model.predict(new))                # [1]
print(model.predict_proba(new)[:, 1])    # survival probability
```

Valid values: `sex` is `"male"` or `"female"`, `embarked` is `"C"`, `"Q"` or `"S"`, and `pclass` is `1`, `2` or `3`. Missing `age` is allowed.

## Visualizations

| Stage | Plots |
|---|---|
| Before modeling | Missing-value heatmap, target balance, survival by sex/class/port, age and fare distributions, correlation matrix |
| Preprocessing | Boxplots before vs after scaling |
| After modeling | Confusion matrix, ROC curve, coefficients, odds ratios, predicted-probability histogram, CV scores |

## Checking Underfitting and Overfitting

| Check | Purpose |
|---|---|
| Train vs test accuracy/AUC | Quick gap check |
| `cross_validate(..., return_train_score=True)` | More reliable than one split |
| Learning curve | Shows whether more data would help |
| Validation curve over `C` | Shows the effect of regularization strength |

| Situation | Train | Test | Fix |
|---|---|---|---|
| Underfitting | Low | Low | Add features, raise `C`, try a more flexible model |
| Overfitting | High | Much lower | Lower `C`, remove noisy features, use L1 penalty |
| Good fit | About 0.80-0.83 | About 0.78-0.82 | None needed |

## Key Findings

- **Sex** is the strongest predictor: women survived at a much higher rate.
- **Passenger class** matters: first class survived more, third class less.
- **Age** has a modest effect: younger passengers had slightly better odds.

## Project Structure

```
titanic-logreg/
├── README.md
├── titanic_logreg.ipynb     # training, evaluation, visualizations
├── titanic_logreg.pkl       # saved trained pipeline
└── predict.py               # optional: script for new predictions
```

## Possible Improvements

- Engineer `family_size` and `is_alone` from `sibsp` and `parch`.
- Keep `deck` and fill missing values with `"Unknown"`.
- Add interaction features such as `sex` x `pclass`.
- Compare against Random Forest or Gradient Boosting.
- Tune the decision threshold with a precision-recall curve.

## License

This project is for learning purposes. The dataset is bundled with seaborn.
