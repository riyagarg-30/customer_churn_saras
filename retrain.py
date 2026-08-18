"""
Reproduces the EXACT pipeline from Week4_Random_Forest_Assignment (Riya Garg).
Same preprocessing, same split, same model, same random_state -> same 0.7888 test accuracy.
The only difference: this version SAVES the model, the per-column LabelEncoders,
and the feature order, so they can be reused for deployment.

USAGE:
    Put customer_churn_dataset-training-master.csv in this folder, then:
    python retrain.py
"""
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

CSV_PATH = "customer_churn_dataset-training-master.csv"

df = pd.read_csv(CSV_PATH)
print("Shape:", df.shape)
print("\nMissing Values")
print(df.isnull().sum())

data = df.copy()
if "customerID" in data.columns:
    data = data.drop(columns=["customerID"])

# Label-encode every object column (matches the original notebook exactly),
# but this time we KEEP the fitted encoders so the app/API can reuse them.
encoders = {}
for col in data.select_dtypes(include="object").columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col].astype(str))
    encoders[col] = le

X = data.drop("Churn", axis=1)
y = data["Churn"]
print("Feature Shape:", X.shape)
print("Target Shape:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

train_pred = rf.predict(X_train)
test_pred = rf.predict(X_test)
print("Train Accuracy:", accuracy_score(y_train, train_pred))
print("Test Accuracy:", accuracy_score(y_test, test_pred))
print(classification_report(y_test, test_pred))

# --- Save everything the app/API needs ---
joblib.dump(rf, "model.pkl")
joblib.dump(encoders, "encoders.pkl")
joblib.dump(list(X.columns), "feature_columns.pkl")
# Save the Churn encoder's classes so we can turn 0/1 back into "No"/"Yes"
joblib.dump(list(encoders["Churn"].classes_), "churn_classes.pkl")

print("\nSaved: model.pkl, encoders.pkl, feature_columns.pkl, churn_classes.pkl")
