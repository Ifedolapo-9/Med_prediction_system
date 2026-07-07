# AI-Powered Disease Prediction System

An AI-powered Streamlit app that predicts a likely disease (Malaria, Flu, Typhoid, or Common Cold) from patient-reported symptoms, built as a Junior ML Engineer project for Queens Hospital Akure.

## How it works

Given a patient's Age, Gender, Fever, Cough, Headache, and Body Pain, a Decision Tree Classifier trained on a synthetic 5,000-record dataset predicts the most likely disease.

- **Model accuracy:** 86.3% on held-out test data
- **Algorithm:** Decision Tree Classifier (scikit-learn)
- **Frontend:** Streamlit

See [project_report.md](project_report.md) for the full write-up (dataset design, methodology, and evaluation).

## Project files

| File | Purpose |
|------|---------|
| `generate_dataset.py` | Generates the synthetic patient symptom dataset |
| `disease_dataset.csv` | Generated dataset (5,000 records) |
| `train_model.py` | Trains and evaluates the Decision Tree model |
| `disease_model.pkl` | Saved trained model |
| `le_*.pkl` | Saved label encoders for each categorical field |
| `app.py` | Streamlit web application |

## Setup

```bash
pip install streamlit pandas scikit-learn joblib numpy
```

## Usage

```bash
# 1. Generate the dataset (optional — already included)
py generate_dataset.py

# 2. Train the model (optional — already included)
py train_model.py

# 3. Launch the web app
py -m streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

## Disclaimer

This tool is AI-assisted and intended for demonstration purposes only. It is not a substitute for professional medical diagnosis — always consult a qualified medical professional.
