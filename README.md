# Explainable AI-Based Financial Fraud Detection System

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.26%2B-FF4B4B.svg)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Ensemble-green.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/XAI-SHAP%20%26%20LIME-orange.svg)](https://shap.readthedocs.io/)

> **Research Paper Implementation**  
> **Authors**: Nishant Choudhary, Ankit Kumar, Jasmeet Kaur, Aditya Priyadarshi, Rishav Kumar  
> **Affiliation**: Department of Computer Science and Engineering, Chandigarh University, Mohali-140413, Punjab, India  
> **Contact**: `n4nishantchoudhary@gmail.com`, `ankitrautsingh@gmail.com`, `jas.bbsbec@gmail.com`, `adityapriyadarshi91@gmail.com`, `kumar.rishav0852@gmail.com`

---

## 📌 Abstract

The proliferation of electronic banking, payment systems, and digital financial services has driven up the volume and complexity of financial fraud. Traditional rule-based fraud detection systems are rigid and struggle against evolving fraud patterns. 

This project implements an **Explainable Artificial Intelligence (XAI)-based Financial Fraud Detection System** that integrates machine learning models with post-hoc interpretability techniques (**SHAP** and **LIME**). The system addresses extreme class imbalance using SMOTE and SMOTE-Tomek resampling, evaluates tree-based and ensemble classifiers (Logistic Regression, Random Forest, XGBoost, LightGBM, and Weighted Ensembles), and provides transaction-level feature explanations alongside an interactive Streamlit visualization dashboard.

---

## 🔑 Key Features

- **Data Preprocessing & Feature Engineering**: Automated data cleaning, scaling, target encoding, and generation of time-based, customer transaction statistics, merchant fraud rates, and category risk metrics.
- **Imbalance-Aware Training**: SMOTE and SMOTE-Tomek resampling restricted strictly to training folds to prevent data leakage.
- **Machine Learning & Ensemble Pipeline**: Logistic Regression (Baseline), Random Forest, XGBoost, LightGBM, and Optuna-tuned Weighted Ensembles.
- **Explainable AI (XAI)**:
  - **Global Interpretability**: Summary plots highlighting top features driving overall model risk scores.
  - **Local Interpretability**: SHAP waterfall charts and LIME tabular explanations for individual transactions.
- **Interactive Visualization Dashboard**: Streamlit interface displaying real-time fraud statistics, model confusion matrices, ROC/PR curves, feature importances, and single-transaction inspection tools.

---

## 📐 System Architecture & Methodology

```
+------------------+     +-----------------------+     +------------------------+
| Financial        | --> | Data Preprocessing    | --> | Feature Engineering    |
| Transaction Data |     | Cleaning & Scaling    |     | Stats & Risk Ratios    |
+------------------+     +-----------------------+     +------------------------+
                                                                   |
                                                                   v
+------------------+     +-----------------------+     +------------------------+
| Streamlit        | <-- | Explainable AI (XAI)  | <-- | Model Training         |
| Dashboard UI     |     | SHAP & LIME Insights  |     | SMOTE + ML Ensembles   |
+------------------+     +-----------------------+     +------------------------+
```

### Workflow Steps (per Paper Framework)

1. **Data Preprocessing**: Handling missing values, encoding categorical variables, normalizing numerical attributes.
2. **Feature Engineering**: Calculating customer transaction averages, amount-to-average ratios, time differences between consecutive transactions, and category/merchant fraud probabilities.
3. **Imbalance Mitigation**: Applying SMOTE / SMOTE-Tomek resampling only on training splits to ensure zero data leakage to test evaluation.
4. **Supervised Classification**: Tuning hyperparameters via Optuna for Random Forest, XGBoost, and LightGBM models.
5. **Post-Hoc Explainability**: Generating SHAP values to explain how each feature shifts the transaction prediction toward legitimate or fraudulent states.
6. **Dashboard Deployment**: Exposing interactive analysis, metrics tracking, and single-transaction deep dives via Streamlit.

---

## 📁 Repository Structure

```
financial-fraud-detection/
├── dashboard/
│   ├── app.py                     # Streamlit web dashboard application
│   └── README.md                  # Dashboard documentation
├── data/
│   └── processed/                 # Preprocessed numpy arrays & feature names
│       ├── X_train.npy
│       ├── X_test.npy
│       ├── y_train.npy
│       ├── y_test.npy
│       └── feature_names.txt
├── models/                        # Saved models (.pkl) & performance plots
│   ├── models/                    # Model binary checkpoints (RF, XGB, LGBM, Ensemble)
│   └── visualizations/            # ROC curves, PR curves, Confusion matrices
├── src/                           # Source code modularized components
│   ├── data/
│   │   └── preprocess.py          # Data ingestion, cleaning, feature engineering
│   ├── features/
│   │   └── resampling.py          # Class imbalance handling (SMOTE, SMOTE-Tomek, ADASYN)
│   ├── models/
│   │   ├── train_model.py         # Model training & Optuna hyperparameter optimization
│   │   └── explainability.py      # SHAP & LIME explanation engines
│   └── visualization/
│       └── visualization.py       # Plotting utilities for model analysis
├── generate_dataset.py            # Synthetic financial dataset generator
├── requirements.txt               # Project Python dependencies
└── README.md                      # Complete system documentation
```

---

## 🚀 Getting Started

### Prerequisites

- **Python**: Version 3.8 to 3.13
- **Pip** package manager

### 1. Clone & Set Up Environment

```bash
# Clone repository
git clone https://github.com/yourusername/financial-fraud-detection.git
cd financial-fraud-detection

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### 2. Generate Synthetic Dataset (Optional if dataset exists)

```bash
python generate_dataset.py
```

### 3. Run Data Preprocessing

```bash
python src/data/preprocess.py
```

### 4. Train Models & Evaluate

```bash
python src/models/train_model.py
```

### 5. Launch Interactive Dashboard

```bash
streamlit run dashboard/app.py
```

Open your browser at `http://localhost:8501` to view the dashboard interface.

---

## 📊 Performance Metrics

Model evaluation prioritizes **Recall**, **Precision**, **F1-Score**, **AUC-ROC**, and **PR-AUC** due to the imbalanced nature of transactional fraud data:

| Model | Accuracy | Precision | Recall | F1 Score | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 0.4805 | 0.0496 | **0.9000** | 0.0941 | 0.8130 |
| **Random Forest** | 0.9111 | 0.1529 | 0.4333 | **0.2261** | 0.7516 |
| **XGBoost** | 0.9311 | 0.1695 | 0.3333 | 0.2247 | 0.7539 |
| **LightGBM** | 0.9031 | 0.1319 | 0.4000 | 0.1983 | 0.6894 |
| **Weighted Ensemble** | **0.9670** | **0.2857** | 0.0667 | 0.1081 | 0.7528 |

---

## 💡 Explainable AI (SHAP & LIME Insights)

- **Positive SHAP Value**: Increases probability of transaction being classified as **Fraud**.
- **Negative SHAP Value**: Decreases probability, pushing prediction toward **Normal**.
- **Top Fraud Risk Indicators**:
  1. Transaction amount exceeding 2+ standard deviations of customer average.
  2. Unusually high frequency of transactions in a short time window.
  3. High risk merchant category (e.g., online luxury shopping, net transfers).

---

## 🔬 Citation & Reference

If you use this system or research in your work, please cite:

```bibtex
@article{choudhary2024explainable,
  title={Explainable AI-Based Financial Fraud Detection System},
  author={Choudhary, Nishant and Kumar, Ankit and Kaur, Jasmeet and Priyadarshi, Aditya and Kumar, Rishav},
  journal={Department of Computer Science and Engineering, Chandigarh University},
  address={Mohali, Punjab, India},
  year={2024}
}
```

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for details.
