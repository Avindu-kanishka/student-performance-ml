# 🎓 Predicting Student Academic Performance using Mental Health Factors

A machine learning project that investigates whether student mental health indicators can predict academic performance (CGPA). The project includes full data exploration, multiple model comparison, SHAP interpretability, and an honest evaluation of results.

---

## 📌 Project Overview

**Goal:** Predict student CGPA from mental health and lifestyle survey data using supervised machine learning.

**Dataset:** `students_mental_health_survey.csv` — 7,022 students, 19 features including stress level, anxiety score, depression score, sleep quality, financial stress, and more.

**Target variable:** CGPA (scale: 2.44 – 4.00)

---

## 🔍 Key Finding

> No model — including Random Forest, Ridge, Lasso, and ElasticNet — meaningfully outperformed a simple baseline (predicting the mean CGPA for all students).

This is an honest and important result. The numeric mental health features showed near-zero correlation with CGPA (max: -0.023), and CGPA values were tightly clustered (std = 0.287). **Identifying when a dataset lacks sufficient predictive signal is a legitimate and valuable data science outcome.**

---

## 📊 Model Comparison Results

| Model | Test MAE | Test RMSE | Test R² | CV R² (5-fold) |
|-------|----------|-----------|---------|----------------|
| Baseline (Mean) | 0.2318 | 0.2839 | 0.000 | -0.0003 ± 0.0002 |
| Ridge Regression | 0.2336 | 0.2879 | -0.014 | -0.0059 ± 0.0037 |
| Lasso Regression | 0.2318 | 0.2839 | -0.000 | -0.0003 ± 0.0002 |
| ElasticNet | 0.2320 | 0.2840 | -0.002 | -0.0004 ± 0.0003 |
| Random Forest | 0.2343 | 0.2881 | -0.030 | -0.0251 ± 0.0092 |

The Random Forest showed severe overfitting: Train R² = 0.86 vs Test R² = -0.03.

---

## 🧠 Top Features by Importance (Random Forest)

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | Semester Credit Load | 0.112 |
| 2 | Age | 0.106 |
| 3 | Anxiety Score | 0.069 |
| 4 | Stress Level | 0.068 |
| 5 | Financial Stress | 0.067 |
| 6 | Depression Score | 0.060 |

Mental health indicators collectively account for ~26% of feature importance — suggesting a real relationship exists, but it is too weak in this dataset to support reliable prediction.

---

## 🗂️ Project Structure

```
├── sp.ipynb                          # Main analysis notebook
├── students_mental_health_survey.csv # Dataset
└── README.md                         # This file
```

---

## 📓 Notebook Structure

| Section | Description |
|---------|-------------|
| 1 | Title & Overview |
| 2 | Imports & Setup |
| 3 | Load Dataset |
| 4 | Quick Data Summary |
| 5 | Target Distribution (CGPA) |
| 6 | Missing Value Handling & Cleaning |
| 7 | EDA: Correlation Heatmap & Box Plots |
| 8 | Feature / Target Definition |
| 9 | Train–Test Split |
| 10 | Preprocessing & Pipeline |
| 11 | Train Baseline & Random Forest |
| 12 | Model Evaluation Function |
| 13 | Predicted vs Actual Plot |
| 14 | Feature Name Extraction (Post-OHE) |
| 15 | Feature Importance Plot |
| 16 | SHAP Summary Plot |
| 17 | SHAP Force Plot (Single Student) |
| 18 | Model Comparison (All Models + CV) |
| 19 | Final Report & Conclusion |

---

## ⚙️ How to Run

**1. Clone the repository**
```bash
git clone https://github.com/Avindu-kanishka/student-performance-ml.git
cd student-performance-ml
```

**2. Install dependencies**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn shap
```

**3. Run the notebook**
```bash
jupyter notebook sp.ipynb
```

---

## 🛠️ Technologies Used

- **Python 3**
- **pandas & NumPy** — data manipulation
- **Matplotlib & Seaborn** — visualisation
- **scikit-learn** — ML pipelines, preprocessing, models, evaluation
- **SHAP** — model interpretability

---

## 💡 What I Would Do Differently

- Use features with stronger predictive signal: attendance records, study hours, prior GPA
- Frame as binary classification (at-risk vs. not-at-risk) rather than exact CGPA regression
- Apply cross-validation from the start rather than a single train/test split
- Collect data from multiple institutions to reduce dataset-specific noise

---

## 👤 Author

**Your Name**
- GitHub: [@your-username](https://github.com/Avindu-kanishka)
- LinkedIn: [your-linkedin](https://www.linkedin.com/in/avindu-kanishka-0891ab332/)

---


