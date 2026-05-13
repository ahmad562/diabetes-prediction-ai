# 🏥 AI-Powered Disease Prediction System

**NAVTTC Artificial Intelligence Course — Final Project**

---

## 📌 Project Overview
A Machine Learning system that predicts diabetes risk from patient health data.
Built with Python using supervised learning algorithms trained on the PIMA Indians
Diabetes Dataset (768 patients, 9 features).

## 🎯 Results
| Model               | Accuracy | Recall | ROC-AUC |
|---------------------|----------|--------|---------|
| Logistic Regression | 70.1%    | 50.0%  | 0.813   |
| Decision Tree       | 76.0%    | 72.2%  | 0.762   |
| Random Forest       | 74.7%    | 53.7%  | 0.818   |

**✅ Best Model: Decision Tree (76% accuracy, 72.2% recall)**

## 📁 Project Structure


disease_prediction/
├── data/                    # Datasets
├── charts/                  # All EDA & model charts
├── data_exploration.py      # Step 1: Explore data
├── data_cleaning.py         # Step 2: Clean data
├── data_visualization.py    # Step 3: EDA charts
├── model_training.py        # Step 4: Train models
├── app.py                   # Step 5: Streamlit app
├── model.pkl                # Saved model
└── requirements.txt         # Dependencies



## 🛠️ Tech Stack
- **Python 3.x** — Core language
- **Pandas & NumPy** — Data processing
- **Scikit-learn** — Machine learning
- **Matplotlib & Seaborn** — Visualization
- **Streamlit** — Web application

## 🚀 How to Run

**1. Install dependencies:**
```bash
pip install -r requirements.txt
```

**2. Run the web app:**
```bash
streamlit run app.py
```

**3. Open browser at:** `http://localhost:8501`

## 📊 Dataset
- **Source:** PIMA Indians Diabetes Dataset — Kaggle / UCI Repository
- **Rows:** 768 patients
- **Features:** Pregnancies, Glucose, Blood Pressure, Skin Thickness,
  Insulin, BMI, Diabetes Pedigree Function, Age
- **Target:** Outcome (1 = Diabetic, 0 = Not Diabetic)

## 👤 Author WAQAS AHMAD
- **Course:** Artificial Intelligence — NAVTTC
- **Instructor:** 
- **Year:** 2026