# AI-Powered Disease Prediction System
## Queens Hospital Akure — Junior ML Engineer Project Report

---

## 1. Project Overview

Queens Hospital Akure identified a critical gap: many patients delay hospital visits due to long waiting times and consultation costs, leading to worsened health outcomes. To address this, an AI-powered disease prediction system was developed to assist healthcare workers by predicting possible illnesses based on patient-reported symptoms.

The system takes six patient inputs — Age, Gender, Fever, Cough, Headache, and Body Pain — and returns a predicted disease from four possible classes: **Malaria, Flu, Typhoid, and Common Cold**.

---

## 2. Project Objectives

- Understand and apply Supervised Machine Learning to a healthcare problem
- Generate and prepare a custom synthetic healthcare dataset (5,000+ records)
- Train a Decision Tree Classifier on the dataset
- Encode categorical data using Label Encoding
- Evaluate model performance using accuracy score
- Save trained models and encoders using Joblib
- Deploy an AI healthcare assistant using Streamlit

---

## 3. Dataset Description

A synthetic dataset of **5,000 records** was generated using Python (NumPy and Pandas) to simulate realistic patient symptom data.

| Column     | Type        | Values               |
|------------|-------------|----------------------|
| Age        | Numeric     | 1 – 90               |
| Gender     | Categorical | Male, Female         |
| Fever      | Categorical | Yes, No              |
| Cough      | Categorical | Yes, No              |
| Headache   | Categorical | Yes, No              |
| Body_Pain  | Categorical | Yes, No              |
| Disease    | Categorical | Malaria, Flu, Typhoid, Common Cold |

The dataset contains **1,250 records per disease class** (balanced), with symptom patterns designed to reflect real clinical knowledge:

| Disease     | Fever | Cough | Headache | Body Pain |
|-------------|-------|-------|----------|-----------|
| Malaria     | High  | Rare  | High     | Very High |
| Flu         | High  | High  | Moderate | Moderate  |
| Typhoid     | High  | Rare  | Moderate | Low       |
| Common Cold | Low   | High  | Low      | Rare      |

The dataset was saved as `disease_dataset.csv`.

---

## 4. Technologies Used

| Tool / Library | Purpose                          |
|----------------|----------------------------------|
| Python 3        | Core programming language        |
| Pandas          | Data loading and manipulation    |
| NumPy           | Dataset generation               |
| Scikit-learn    | Model training, encoding, evaluation |
| Joblib          | Saving and loading model files   |
| Streamlit       | Web application development      |

---

## 5. Methodology

### Step 1 — Dataset Generation (`generate_dataset.py`)
A synthetic dataset was created using probabilistic symptom profiles for each disease. Records were shuffled and saved as a CSV file.

### Step 2 — Data Preprocessing (`train_model.py`)
- Loaded the CSV using Pandas
- Applied `LabelEncoder` to all categorical columns: Gender, Fever, Cough, Headache, Body_Pain, and Disease
- Separated features (X) from the target label (y)

### Step 3 — Model Training
- Split data: **80% training / 20% testing** using `train_test_split`
- Trained a `DecisionTreeClassifier` from Scikit-learn

### Step 4 — Model Evaluation
- Used `accuracy_score` to evaluate model performance on the test set
- **Model Accuracy: 86.3%**

### Step 5 — Saving the Model
- Saved the trained model as `disease_model.pkl`
- Saved all six LabelEncoders as individual `.pkl` files using Joblib

### Step 6 — Web Application (`app.py`)
- Built a Streamlit app that loads the saved model and encoders
- Users enter patient details via interactive form inputs
- The app encodes the inputs, runs prediction, and displays the result

---

## 6. Model Performance

| Metric           | Value  |
|------------------|--------|
| Algorithm        | Decision Tree Classifier |
| Training Split   | 80%    |
| Testing Split    | 20%    |
| Test Accuracy    | **86.3%** |

The model achieved 86.3% accuracy on unseen test data, demonstrating strong predictive capability given the four symptom-based input features.

---

## 7. Sample Prediction

**Patient Input:**

| Field      | Value  |
|------------|--------|
| Age        | 30     |
| Gender     | Male   |
| Fever      | Yes    |
| Cough      | No     |
| Headache   | Yes    |
| Body Pain  | Yes    |

**AI Prediction: Malaria**

---

## 8. Project Files

```
Med_App/
├── disease_dataset.csv      # Generated synthetic dataset (5,000 records)
├── generate_dataset.py      # Script used to generate the dataset
├── train_model.py           # Model training and evaluation script
├── app.py                   # Streamlit web application
├── disease_model.pkl        # Saved Decision Tree model
├── le_gender.pkl            # Saved LabelEncoder for Gender
├── le_fever.pkl             # Saved LabelEncoder for Fever
├── le_cough.pkl             # Saved LabelEncoder for Cough
├── le_headache.pkl          # Saved LabelEncoder for Headache
├── le_body_pain.pkl         # Saved LabelEncoder for Body Pain
├── le_disease.pkl           # Saved LabelEncoder for Disease (target)
└── project_report.md        # This report
```

---

## 9. How to Run the Application

**Step 1 — Generate dataset (already done):**
```bash
py generate_dataset.py
```

**Step 2 — Train the model (already done):**
```bash
py train_model.py
```

**Step 3 — Launch the web app:**
```bash
py -m streamlit run app.py
```

Open your browser and go to: `http://localhost:8501`

---

## 10. Conclusion

This project successfully demonstrates the application of Supervised Machine Learning to a real-world healthcare problem. A Decision Tree Classifier was trained on a synthetic dataset of 5,000 patient records and achieved **86.3% accuracy** in predicting diseases from patient symptoms. The model was deployed as an interactive Streamlit web application, fulfilling all project requirements and laying the foundation for a real hospital AI-assisted diagnosis support system.

---
