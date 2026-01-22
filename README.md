# 🚗 Traffic Accident Severity Prediction System

An **end-to-end machine learning project** that predicts the **severity of traffic accidents** using a trained ML pipeline and a **Streamlit web application**.  
The project demonstrates real-world ML practices including preprocessing pipelines, class imbalance handling, and schema-safe deployment.

---

## 📌 Project Overview

Traffic accidents are a major public safety concern.  
This project aims to **predict accident severity levels** based on accident, vehicle, and environmental conditions using machine learning.

The system classifies accidents into:
- 🟢 **Minor Injury**
- 🟠 **Serious Injury**
- 🔴 **Fatal Injury**

The focus of this project is **reliable inference and correct ML deployment**, not just model accuracy.

---

## 🧠 Key Features

- ✔ End-to-end ML pipeline (preprocessing + model)
- ✔ Multiclass classification
- ✔ Class imbalance handling
- ✔ Robust preprocessing using `ColumnTransformer`
- ✔ Single saved pipeline (`pipe_new.pkl`)
- ✔ Streamlit-based web deployment
- ✔ Schema-safe inference (no feature mismatch)
- ✔ Clean, professional UI

---

## 📊 Dataset

- **Type:** Road traffic accident dataset  
- **Features include:**
  - Educational level
  - Vehicle–driver relation
  - Driving experience
  - Type of vehicle
  - Road surface type
  - Light conditions
  - Speed limit
  - Number of vehicles involved
  - Additional accident-related attributes
- **Target variable:** Accident severity (multiclass)

📌 *Real-time traffic accident data is not publicly available; this project focuses on inference using trained historical data.*

---

## ⚙️ Machine Learning Pipeline

The model is trained using a **single sklearn pipeline**, which includes:

- Missing value handling (`SimpleImputer`)
- Feature preprocessing (`ColumnTransformer`)
- Encoding & scaling
- Multiclass classification model
- Class imbalance handling

The entire pipeline is saved as:
pipe_new.pkl


This ensures **training–inference consistency**.

---

## 📈 Model Performance

- **Accuracy:** ~92%
- **Evaluation metrics used:**
  - Accuracy
  - F1-score
  - Confusion Matrix

📌 Accuracy was intentionally not over-optimized to avoid overfitting and preserve generalization.

---

## 🖥️ Web Application (Streamlit)

The project is deployed as a **Streamlit web app**.

### Application Features:
- Sidebar-based input form
- Dropdowns and sliders for user-friendly input
- Automatic schema alignment with training data
- Visual banner for improved UI
- Clear severity prediction output

The app directly feeds raw input into the trained pipeline for prediction.

---

## 🗂️ Project Structure

traffic-accident-severity-prediction/
│
├── app.py
├── pipe_new.pkl
├── pipe new.png
├── README.md
└── notebooks/
└── model_training.ipynb


---

## ▶️ How to Run the Project

1️⃣ Install dependencies: pip install -r requirements.txt
2️⃣ Run the Streamlit app: streamlit run app.py
