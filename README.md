# ⬡ AutoInsights — Interactive CSV Auto-Analysis App

> **Upload any CSV. Get instant statistical intelligence.**  
> A Streamlit app that automatically runs summary stats, correlation analysis, outlier detection, and ML-based feature importance — no code required.

![Python](https://img.shields.io/badge/Python-3.10+-6ee7b7?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-818cf8?style=flat-square&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-fb923c?style=flat-square&logo=scikit-learn&logoColor=white)

---

## 🚀 Quick Start

```bash
git clone https://github.com/muhammad-ali-dev0/AutoInsights.git
cd AutoInsights
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501, upload a CSV, and get instant insights.

---

## ✨ Features

### 📊 Tab 1 — Summary Statistics
- Row/column counts, data types, missing value percentages
- Descriptive stats: mean, std, min/max, quartiles
- Skewness and kurtosis per feature
- **Auto-detected data quality issues**: high missingness, high cardinality, constant columns, duplicate rows, high skew alerts

### 🔥 Tab 2 — Correlation Heatmap
- Full Pearson correlation matrix visualised as a dark-themed heatmap
- Top correlated pairs ranked by |r| value
- Multicollinearity warnings for pairs with |r| > 0.85

### 🎯 Tab 3 — Outlier Detection
- **IQR method**: outlier count per feature using 1.5× IQR rule
- **Isolation Forest**: global anomaly detection (5% contamination)
- Interactive scatter plot — select any X/Y axes to visualise anomaly positions
- Download flagged dataset as CSV

### 🌲 Tab 4 — Feature Importance
- Auto-detects **regression vs. classification** based on target column
- Trains **Random Forest** (150 trees) with label-encoded categoricals
- Horizontal bar chart of top-15 features by importance score
- Cumulative importance table
- Download importance scores as CSV

---

## 🖥️ App Preview

```
┌─────────────────────────────────────────────────────┐
│  ⬡ AutoInsights                                      │
│  Upload any CSV → instant statistical intelligence   │
├────────┬────────┬────────┬────────┬─────────────────┤
│  ROWS  │  COLS  │NUMERIC │MISSING │  DUPLICATES     │
│  1,000 │   12   │   8    │  2.3%  │       0         │
├────────┴────────┴────────┴────────┴─────────────────┤
│  📊 Summary  │ 🔥 Correlations │ 🎯 Outliers │ 🌲 FI│
└─────────────────────────────────────────────────────┘
```

---

## 🗂️ Project Structure

```
autoinsights/
├── app.py                  # Full Streamlit application (~450 lines)
├── sample_ecommerce.csv    # Demo dataset (500 rows, 9 features)
├── requirements.txt
├── .streamlit/
│   └── config.toml         # Dark theme configuration
└── README.md
```

---

## 🛠 Tech Stack

| Library | Purpose |
|---|---|
| **Streamlit** | Web UI framework |
| **pandas** | Data loading & manipulation |
| **scikit-learn** | IsolationForest, RandomForest, LabelEncoder |
| **matplotlib / seaborn** | All visualisations |
| **numpy** | Numerical operations |

---

## 💼 Real-World Use Cases

This app directly addresses common client needs:

- **Data teams** wanting quick EDA on new datasets before modelling
- **Business analysts** who need to understand data quality without writing code
- **ML engineers** doing feature selection for classification/regression projects
- **Consultants** delivering rapid dataset audits to clients

---

## ⚙️ Configuration

Edit `.streamlit/config.toml` to change the theme. The app supports any CSV with:
- Mixed numeric + categorical columns
- Missing values (handled automatically)
- Any target column for feature importance (numeric or categorical)

Row limit defaults to 10,000 (adjustable in sidebar) for performance on large files.

