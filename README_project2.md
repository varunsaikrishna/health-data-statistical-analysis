# 🏥 Hospital Readmission Risk Prediction
### Health Data Statistical Analysis Using Machine Learning & SHAP Explainability

This project builds a complete clinical machine learning pipeline using the real **Diabetes 130‑US Hospital Readmission Dataset**, containing **101,766 hospital encounters**.  
The goal is to **predict 30‑day readmission risk** and identify the **clinical factors** that drive these predictions.

---

## 📦 Project Structure
```
health-data-statistical-analysis/
│
├── data/
│   └── diabetic_data.csv
│
├── src/
│   └── main.py
│
├── plots/
│   ├── random_forest_shap_summary.png
│   ├── random_forest_shap_bar.png
│   ├── xgboost_shap_summary.png
│   └── xgboost_shap_bar.png
│
└── README.md
```

---

## 📊 Dataset Overview
- **Dataset:** Diabetes 130‑US Hospitals (UCI Repository)  
- **Rows:** 101,766  
- **Columns:** 50  
- **Time span:** 1999–2008  
- **Target:** Readmission within 30 days  
  - `<30` → 1  
  - `>30` or `NO` → 0  

---

## ⚙️ Methods & Pipeline

### **1️⃣ Data Cleaning**
- Removed ID columns  
- Filtered out patients who died  
- Handled missing values  
- Selected clinical predictors

### **2️⃣ Preprocessing**
- Numeric → Median imputation  
- Categorical → Mode imputation + One‑Hot Encoding

### **3️⃣ Models**
- **RandomForestClassifier**  
- **XGBoostClassifier** (with imbalance handling using scale_pos_weight)

### **4️⃣ Evaluation Metrics**
- Accuracy  
- Precision / Recall / F1  
- ROC‑AUC  
- Confusion matrix  

---

## 🧠 SHAP Explainability
SHAP reveals which clinical features drive predictions.

Generated plots:
- Summary plot  
- Bar plot  
Saved to `plots/`.

Key insights:
- Prior inpatient visits strongly increase readmission risk  
- Long hospital stays indicate complexity  
- High diagnosis counts correlate with risk  
- Certain discharge types significantly affect readmission risk  

---

## ▶️ How to Run
```
pip install -r requirements.txt
python src/main.py
```

---

## 📝 Interview Summary
> “I built a clinical ML pipeline on the Diabetes 130‑US Hospitals dataset, trained RandomForest and XGBoost models, handled class imbalance, and used SHAP explainability to identify key clinical drivers of 30‑day readmission. This demonstrates skill in EHR preprocessing, modeling, and interpretable AI—important for population health and NIH‑funded research.”

---

## 📎 Citation
Strack et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates*. UCI ML Repository.
