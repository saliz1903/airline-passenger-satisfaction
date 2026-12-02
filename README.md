# Airline Passenger Satisfaction Prediction System

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-189AB4)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

An end-to-end Machine Learning system and Python desktop application (**Tkinter**) that predicts airline passenger satisfaction (`Satisfied` vs. `Neutral or Dissatisfied`) from **23 demographic, flight, and in-flight service features** trained on **103,904 passenger records**.

---

## Key Highlights

- **Data Preprocessing & EDA:** Cleaned a 103,904-record training dataset and 25,976-record official test dataset using Pandas/NumPy—imputed missing `Arrival Delay in Minutes` using the training-set mean (`15.18 min`), filtered out-of-range ages and service ratings (`0–5`), inspected delay outliers with Boxplots, analyzed feature multicollinearity via Correlation Heatmaps, and encoded categorical attributes (`Gender`, `Customer Type`, `Type of Travel`, `Class`) using One-Hot Encoding (`drop_first=True`).
- **Model Experimentation & 5-Fold Cross-Validation:** Built a reproducible `GridSearchCV` (5-fold CV) benchmarking workflow comparing **Logistic Regression**, **Decision Tree**, **Random Forest**, **XGBoost**, and **MLP Neural Network**.
- **Optimal Model Performance:** Selected the tuned **XGBoost** classifier, achieving **96.47% validation accuracy** (`n = 20,781`), **96.38% official test accuracy** (`n = 25,976` with saved model), **0.964 weighted F1-score**, and **0.9952 ROC AUC**.
- **Desktop Application Packaging:** Packaged the saved XGBoost model into an interactive **Tkinter** desktop application supporting all 23 model features, automated input validation, one-click passenger presets, and real-time satisfaction probability scoring.

---

## Model Benchmark Results (5-Fold GridSearchCV)

All five classifiers were tuned via 5-fold `GridSearchCV` on the 80% stratified training split (`n = 83,123`) and evaluated on both the 20% validation split (`n = 20,781`) and the held-out official Kaggle test set (`n = 25,976`):

| Model | 5-Fold CV Acc | Val Acc | Test Acc | Test F1 (Weighted) | Test ROC AUC | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | **0.9630** | **0.9647** | **0.9634** *(0.9638 saved)* | **0.9633** | **0.9952** | 53.3s |
| Random Forest | 0.9606 | 0.9622 | 0.9613 | 0.9612 | 0.9937 | 51.8s |
| MLP Neural Network | 0.9578 | 0.9600 | 0.9603 | 0.9602 | 0.9939 | 73.0s |
| Decision Tree | 0.9499 | 0.9513 | 0.9516 | 0.9516 | 0.9811 | 22.6s |
| Logistic Regression | 0.8751 | 0.8763 | 0.8721 | 0.8718 | 0.9256 | 5.9s |

> Full structured metrics and optimal hyperparameters are stored in [`models/model_metrics.json`](models/model_metrics.json).

<p align="center">
  <img src="assets/figures/model_comparison.png" alt="Model Comparison on Official Test Set" width="85%"/>
</p>

<p align="center">
  <img src="assets/figures/xgboost_confusion_matrix.png" alt="XGBoost Confusion Matrix" width="46%"/>
  <img src="assets/figures/xgboost_roc_curve.png" alt="XGBoost ROC Curve" width="46%"/>
</p>

---

## Exploratory Data Analysis & Feature Insights

- **Balanced Target Classes:** 56.7% `neutral or dissatisfied` vs. 43.3% `satisfied` across 103,904 training records.
- **Top Satisfaction Drivers:** XGBoost gain analysis shows `Online boarding`, `Type of Travel_Personal Travel`, `Inflight wifi service`, `Class_Eco`, and `Customer Type_disloyal Customer` as the strongest predictors.
- **Delay Outliers & Correlations:** Boxplots highlight extreme long-tail flight delays, while heatmaps reveal strong collinearity between `Departure Delay` and `Arrival Delay` as well as among cabin service ratings (`Cleanliness`, `Food and drink`, `Seat comfort`, `Inflight entertainment`).

<p align="center">
  <img src="assets/figures/satisfaction_distribution.png" alt="Satisfaction Distribution" width="46%"/>
  <img src="assets/figures/departure_delay_boxplot.png" alt="Delay Outliers Boxplot" width="46%"/>
</p>

<p align="center">
  <img src="assets/figures/feature_importance.png" alt="XGBoost Top 15 Features" width="48%"/>
  <img src="assets/figures/correlation_heatmap.png" alt="Correlation Heatmap" width="48%"/>
</p>

---

## Project Structure

```text
airline-passenger-satisfaction/
├── .github/workflows/ci.yml              # Automated CI unit tests
├── assets/figures/                       # Publication-ready EDA & evaluation charts
├── data/
│   ├── raw/.gitkeep                      # Place Kaggle train.csv & test.csv here
│   └── sample_passengers.csv             # 10 sample records for quick inspection
├── models/
│   ├── best_model_xgboost.pkl            # Pre-trained optimal XGBoost model
│   ├── model_metrics.json                # Verified 5-fold CV & test benchmark metrics
│   └── preprocessing_metadata.json       # Training-set imputation mean & 23-feature schema
├── notebooks/
│   └── exploration_and_benchmark.ipynb   # Reproducible EDA & benchmark notebook
├── src/
│   ├── config.py                         # Paths, feature schemas, rating bounds
│   ├── preprocessing.py                  # Cleaning, validation, imputation, one-hot encoding
│   ├── eda.py                            # EDA figure generator
│   ├── train.py                          # Multi-model 5-fold GridSearchCV training pipeline
│   ├── predict.py                        # Inference wrapper & CLI predictor
│   └── app.py                            # Tkinter desktop GUI (23 features + validation)
├── tests/
│   ├── test_preprocessing.py             # Unit tests for cleaning, encoding & validation
│   └── test_predict.py                   # Unit tests for inference & GUI presets
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/saliz1903/airline-passenger-satisfaction.git
cd airline-passenger-satisfaction
python -m venv .venv

# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch the Desktop Application (Tkinter)

The pre-trained XGBoost model is included in `models/best_model_xgboost.pkl`, so you can run the GUI immediately:

```bash
python -m src.app
```

**Desktop App Capabilities:**
- Supports all **23 features** via structured numeric fields, dropdowns (`Gender`, `Customer Type`, `Type of Travel`, `Class`), and `0–5` service rating spinboxes.
- Performs **automated input validation** (numeric type checks, age `1–120`, non-negative distance/delays, and service ratings `0–5`) with clear error dialogs.
- Displays **real-time prediction** (`Satisfied` vs. `Neutral or Dissatisfied`) alongside satisfaction probability and confidence bar, plus one-click sample passenger presets.

### 3. Reproduce EDA & Model Training (Optional)

Download the [Kaggle Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) dataset and place `train.csv` and `test.csv` inside `data/raw/`:

```bash
# Generate EDA plots into assets/figures/
python -m src.eda

# Run full 5-fold GridSearchCV benchmark across all 5 classifiers
python -m src.train

# Or run a fast benchmark smoke test
python -m src.train --quick --no-save-model
```

### 4. Run Unit Tests

```bash
python -m unittest discover -s tests -v
```

---

## Author

**Pham Van Tien Phuc**
Faculty of Mathematics and Informatics — Hanoi University of Science and Technology (HUST)
License: [MIT](LICENSE)
