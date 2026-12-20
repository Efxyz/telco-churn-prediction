# 📉 Telecom Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

Predicts which telecom subscribers are about to cancel their service, so retention offers can reach them **before** they leave.

**Topics:** classification · imbalanced data · scikit-learn pipelines · customer analytics

> 🇹🇷 Türkçe açıklama için [aşağıya bakın](#-türkçe).

## 📊 Results

| Model | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|
| **Random Forest** (selected by CV) | **0.79** | 0.52 | 0.63 | 0.84 |
| Gradient Boosting | 0.80 | 0.51 | 0.63 | 0.85 |
| Decision Tree | 0.78 | 0.53 | 0.63 | 0.84 |
| Logistic Regression | 0.78 | 0.50 | 0.61 | 0.84 |

## ✨ Highlights

- The selected model catches **297 of 374 churners (79%)** in the unseen test set.
- Top churn drivers: **contract type** (month-to-month 42.7% vs two-year 2.8%), **tenure** (47% churn in the first year) and **fiber internet** (41.9%).
- Hidden blanks in `TotalCharges` traced to brand-new (tenure = 0) customers and set to 0 instead of being dropped.
- All preprocessing inside `Pipeline` + stratified CV → no data leakage.

<p align="center"><img src="figures/05_confusion_matrices.png" width="850" alt="Confusion matrices"><br><em>Confusion matrices</em></p>

<p align="center"><img src="figures/07_feature_importance.png" width="850" alt="What drives churn"><br><em>What drives churn</em></p>

## 🔍 Approach

EDA → fix `TotalCharges` → one-hot encoding + scaling in a `ColumnTransformer` → 4 models tuned with stratified 5-fold `GridSearchCV` and `class_weight='balanced'` → evaluation with recall/precision/F1/ROC-AUC and confusion matrices → permutation importance → retention recommendations.

The notebook is organized in five sections: **1. Data loading & EDA → 2. Preprocessing → 3. Modeling → 4. Evaluation → 5. Conclusions & recommendations**, with every step explained in English and Turkish.

## 📁 Project structure

```
telco-churn-prediction/
├── telco_churn_prediction.ipynb                  # full analysis (executed, with outputs)
├── data/WA_Fn-UseC_-Telco-Customer-Churn.csv     # dataset
├── figures/                                      # charts exported by the notebook
├── requirements.txt
└── LICENSE
```

## 🚀 How to run

```bash
git clone https://github.com/Efxyz/telco-churn-prediction.git
cd telco-churn-prediction
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook telco_churn_prediction.ipynb
```

## 📦 Dataset

IBM Telco Customer Churn — 7,043 customers × 21 columns. Source: [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). The data belongs to its original authors and is included here for reproducibility.

---

## 🇹🇷 Türkçe

### Telecom Customer Churn Prediction

Telekom abonelerinden hangilerinin hizmeti bırakacağını tahmin eden sınıflandırma projesi.
- Seçilen model, test setinde gerçekten ayrılan **374 müşterinin 297'sini (%79)** önceden yakalıyor.
- En etkili faktörler: **sözleşme türü**, **hizmet süresi** (ilk 12 ay) ve **fiber internet**.
- `TotalCharges` sütunundaki gizli boş değerler yeni abonelere ait olduğu için 0 ile dolduruldu; tüm ön işleme `Pipeline` içinde (veri sızıntısı yok).
- Öneriler: aylık abonelere yıllık sözleşme teşviki, ilk 90 gün karşılama programı, fiber kalite iyileştirmesi, otomatik ödeme teşviki.

**Çalıştırmak için:** `pip install -r requirements.txt` ardından `jupyter notebook telco_churn_prediction.ipynb`.

---

👤 **Efe Işık** · [GitHub @Efxyz](https://github.com/Efxyz)
