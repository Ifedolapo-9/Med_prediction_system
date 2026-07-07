import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import joblib

# ── Load dataset ──────────────────────────────────────────────
df = pd.read_csv("disease_dataset.csv")
print("Dataset shape:", df.shape)
print(df.head())

# ── Encode categorical columns ────────────────────────────────
le_gender     = LabelEncoder()
le_fever      = LabelEncoder()
le_cough      = LabelEncoder()
le_headache   = LabelEncoder()
le_body_pain  = LabelEncoder()
le_disease    = LabelEncoder()

df["Gender"]    = le_gender.fit_transform(df["Gender"])
df["Fever"]     = le_fever.fit_transform(df["Fever"])
df["Cough"]     = le_cough.fit_transform(df["Cough"])
df["Headache"]  = le_headache.fit_transform(df["Headache"])
df["Body_Pain"] = le_body_pain.fit_transform(df["Body_Pain"])
df["Disease"]   = le_disease.fit_transform(df["Disease"])

# ── Features & Target ─────────────────────────────────────────
X = df[["Age", "Gender", "Fever", "Cough", "Headache", "Body_Pain"]]
y = df["Disease"]

# ── Train / Test Split ────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ── Train Decision Tree ───────────────────────────────────────
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# ── Evaluate ──────────────────────────────────────────────────
pred = model.predict(X_test)
acc  = accuracy_score(y_test, pred)
print(f"\nModel Accuracy: {acc * 100:.2f}%")

# ── Save Model & Encoders ─────────────────────────────────────
joblib.dump(model,        "disease_model.pkl")
joblib.dump(le_gender,    "le_gender.pkl")
joblib.dump(le_fever,     "le_fever.pkl")
joblib.dump(le_cough,     "le_cough.pkl")
joblib.dump(le_headache,  "le_headache.pkl")
joblib.dump(le_body_pain, "le_body_pain.pkl")
joblib.dump(le_disease,   "le_disease.pkl")

print("\nModel and encoders saved successfully.")
