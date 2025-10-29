import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB

# ---------------------------
# File Setup
# ---------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(BASE_DIR, "ats_data.csv")

# ---------------------------
# Load Dataset
# ---------------------------
try:
    df = pd.read_csv(CSV_FILE)
except FileNotFoundError:
    print(f"Error: CSV file not found at {CSV_FILE}")
    exit()

# ---------------------------
# Assign Suitability Labels Automatically (for training)
# ---------------------------
def calculate_label(row):
    edu_score = 3 if row["Education"].lower() == "master" else 1
    total_score = (row["Experience"] * 2) + edu_score
    return "Suitable" if total_score >= 10 else "Not Suitable"

df["Label"] = df.apply(calculate_label, axis=1)

# ---------------------------
# Encode categorical data
# ---------------------------
le_skill = LabelEncoder()
le_edu = LabelEncoder()

df["Skill_lower"] = df["Skill"].str.lower()
df["Skill_enc"] = le_skill.fit_transform(df["Skill_lower"])
df["Edu_enc"] = le_edu.fit_transform(df["Education"])
df["Label_enc"] = LabelEncoder().fit_transform(df["Label"])

# ---------------------------
# Train Model
# ---------------------------
X = df[["Experience", "Skill_enc", "Edu_enc"]]
y = df["Label_enc"]

model = GaussianNB()
model.fit(X, y)

print("\n🎯 ATS Analyser Predictive System Started 🎯")

# ---------------------------
# Continuous Loop
# ---------------------------
while True:
    print("\nAvailable Roles:", ", ".join(sorted(df["Skill"].unique())))
    choice = input("\nEnter a skill/role to analyze (or type 'exit' to quit): ").strip()
    if choice.lower() in ["exit", "quit", "q"]:
        print("\n👋 Exiting ATS Analyser. Have a great day, Dhanu!")
        break

    choice_lower = choice.lower()

    if choice_lower not in df["Skill_lower"].values:
        print(f"\n❌ Role '{choice}' not found in dataset.")
        continue

    # Make a clean copy to avoid SettingWithCopyWarning
    candidates = df[df["Skill_lower"] == choice_lower].copy()

    print(f"\n👥 Candidates for role '{choice.capitalize()}':")
    print(candidates[["Name", "Experience", "Skill", "Education"]].to_string(index=False))

    # Predict suitability
    X_test = candidates[["Experience", "Skill_enc", "Edu_enc"]]
    predictions = model.predict(X_test)
    candidates.loc[:, "Predicted"] = ["Suitable" if p == 1 else "Not Suitable" for p in predictions]

    # Display predictions
    print(f"\n🧠 Predicted Suitability for '{choice.capitalize()}':\n")
    print(candidates[["Name", "Experience", "Skill", "Education", "Predicted"]].to_string(index=False))

    # Highlight best
    suitable = candidates[candidates["Predicted"] == "Suitable"].sort_values(by="Experience", ascending=False)
    if not suitable.empty:
        best = suitable.iloc[0]
        print(f"\n🏆 Best Candidate for '{choice.capitalize()}': {best['Name']} ({best['Experience']} yrs, {best['Education']})")
    else:
        print(f"\n⚠️ No suitable candidates found for '{choice.capitalize()}'.")
    
    print("\n" + "-" * 70)
