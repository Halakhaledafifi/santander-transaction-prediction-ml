# Santander Transaction Prediction ML System

## Overview

This project implements an advanced end-to-end machine learning pipeline for binary classification on the Santander dataset. The goal is to predict target labels using engineered features and advanced ensemble modeling techniques.

The system is designed to improve predictive performance through feature engineering, pseudo-labeling, and multiple ensemble strategies including blending and stacking.

---

## Key Features

* Data preprocessing and cleaning
* Extensive feature engineering (statistical + frequency-based)
* Detection of synthetic vs real samples
* Pseudo-labeling to leverage unlabeled test data
* Gradient boosting models (LightGBM & XGBoost)
* Weighted ensemble (blending)
* Stacking ensemble using Logistic Regression as a meta-model

---

## Tech Stack

* Python
* Pandas, NumPy, SciPy
* Scikit-learn
* LightGBM
* XGBoost
* CatBoost (exploratory experiments)

---

## Pipeline

1. Data Loading and Preprocessing
2. Synthetic Sample Detection
3. Feature Engineering
4. Pseudo-Label Generation
5. Model Training

   * LightGBM
   * XGBoost
6. Ensemble Methods

   * Weighted Blending (LGBM + XGBoost)
   * Stacking (Logistic Regression meta-model)
7. Evaluation and Submission Generation

---

## Results

Achieved a **ROC-AUC score of 0.915** using ensemble models with pseudo-labeling, outperforming single-model baselines.

Further improvements were obtained using stacking (meta-model), demonstrating enhanced generalization performance.

---

## Project Structure

```
src/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── outputs/
│   ├── predictions/
│   └── submissions/
├── scripts/
│   ├── 01_visualization.py
│   ├── 02_detect_fake_samples.py
│   ├── 03_feature_engineering.py
│   ├── 04_pseudo_labeling.py
│   ├── 05_train_lightgbm.py
│   ├── 06_train_lightgbm_with_pseudo.py
│   ├── 07_train_xgboost_memory.py
│   ├── 08_weighted_ensemble_lgbm_xgboost.py
│   ├── 09_stacking_ensemble_meta_model.py
```

---

## How to Run

```bash
pip install -r requirements.txt

# Step 1: Feature engineering
python src/scripts/03_feature_engineering.py

# Step 2: Generate pseudo-labels
python src/scripts/04_pseudo_labeling.py

# Step 3: Train models
python src/scripts/05_train_lightgbm.py
python src/scripts/07_train_xgboost_memory.py

# Step 4: Ensemble
python src/scripts/08_weighted_ensemble_lgbm_xgboost.py
python src/scripts/09_stacking_ensemble_meta_model.py
```

---

## Dataset

Dataset available on Kaggle:
https://www.kaggle.com/c/santander-customer-transaction-prediction

Place files in:

```
data/raw/
```

---

## Future Improvements

* Add experiment tracking (MLflow)
* Hyperparameter optimization (Optuna)
* Deploy model as an API (FastAPI)
* Add pipeline orchestration (Airflow / Prefect)

---

## Author

Hala Afifi
AI Engineer
