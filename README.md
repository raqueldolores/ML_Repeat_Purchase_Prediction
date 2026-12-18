# Machine Learning Project for DSAA Master 2026/2027

## Introduction to the project

This project was developed for the Machine Learning course of the Master in Data Science and Advanced Analytics (2026/2027) by Maria Inês Dias, Matilde Costa and Raquel Dolores.

Everything & Then Some, Ltd. is a wholesale company whose customers show very different purchasing patterns. The goal is to predict, for each purchase, **whether the same customer will buy again within the following 90 days** (`repeat_purchase_90d`), so that commercial actions can be targeted at the customers most likely, or least likely, to return.

The work follows four stages:

- **Exploration and preprocessing:** the 6,534 historical purchases were explored and cleaned. Impossible values were blanked and rebuilt only from purchases dated strictly before each row, and a data leakage audit checks that no future information reaches the model.
- **Classification and optimization:** every decision was measured on five temporal validation windows separated by the 90-day horizon. Eleven algorithms were compared using F1-score, ROC AUC and average precision, with feature selection, randomized hyperparameter search and nested cross-validation.
- **Final model:** a Histogram Gradient Boosting classifier with a decision threshold of 0.35. It reaches a validation ROC AUC of 0.8123 and an F1-score of 0.8004 when each window's threshold is chosen on the other windows.
- **Deployment:** the test purchases go through the same cleaning rules and pipeline, and the predictions are written to the submission file.

### This Repository contains:

| File / folder | Content |
|---|---|
| `Project_Group03.ipynb` | Main notebook: exploration, preprocessing, leakage audit, feature engineering and selection, the best models, final model comparison, deployment and conclusions. |
| `Project_Group03_extra_models.ipynb` | The weaker models (Naive Bayes, KNN, Decision Tree, Bagging, Gradient Boosting and model combination), kept separate because of their running time. |
| `Project_Group03_extra_business_validation.ipynb` | Additional checks of the business rules and consistency of the historical purchases, complementing the exploratory analysis. |
| `search_results/` | Saved results of the hyperparameter searches and nested cross-validations. A result is reused only if the data, splits, search space and code are unchanged; otherwise it is recomputed. |
| `Project_Info/data/` | The data provided for the project: `train.csv`, `test.csv`, `clientes.csv` and `sample_submission.csv`. |
| `Group03_submission.csv` | Predictions of the final model for the test set and submmited to Kaggle. |

### How to run:

1. Install the required packages: `pandas`, `numpy`, `scipy`, `scikit-learn`, `category_encoders`, `matplotlib`, `seaborn`, `joblib` and `tqdm`. The notebooks were run with Python 3.13.
2. Keep `Project_Info/` either next to the notebooks or one folder above them; the notebooks look in both places.
3. Run `Project_Group03.ipynb` first and then `Project_Group03_extra_models.ipynb`. Both use the shared `search_results/` folder. With `RUN_SEARCHES = False` (the default), saved searches are loaded instead of being run again.
