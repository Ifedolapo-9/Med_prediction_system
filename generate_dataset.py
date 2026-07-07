import numpy as np
import pandas as pd

np.random.seed(42)
N = 5000

records = []

# Disease symptom profiles: (fever_prob, cough_prob, headache_prob, body_pain_prob)
# Profiles are intentionally distinct so the Decision Tree can learn clear boundaries.
profiles = {
    "Malaria":      (0.97, 0.03, 0.95, 0.97),  # high fever, NO cough, high headache + severe body pain
    "Flu":          (0.88, 0.95, 0.78, 0.72),  # fever + strong cough combo
    "Typhoid":      (0.93, 0.08, 0.60, 0.12),  # fever, rare cough, mild headache, almost NO body pain
    "Common Cold":  (0.05, 0.96, 0.28, 0.05),  # almost NO fever, strong cough
}

diseases = list(profiles.keys())
counts_per_disease = N // len(diseases)   # 1250 each = 5000 total

for disease, (fp, cp, hp, bp) in profiles.items():
    for _ in range(counts_per_disease):
        age    = int(np.random.randint(1, 91))
        gender = np.random.choice(["Male", "Female"])
        fever      = "Yes" if np.random.random() < fp else "No"
        cough      = "Yes" if np.random.random() < cp else "No"
        headache   = "Yes" if np.random.random() < hp else "No"
        body_pain  = "Yes" if np.random.random() < bp else "No"
        records.append([age, gender, fever, cough, headache, body_pain, disease])

df = pd.DataFrame(records, columns=["Age", "Gender", "Fever", "Cough", "Headache", "Body_Pain", "Disease"])
df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

df.to_csv("disease_dataset.csv", index=False)
print(f"Dataset saved: {len(df)} records")
print(df["Disease"].value_counts())
print(df.head())
