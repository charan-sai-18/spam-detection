from scipy.io import arff
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# Load ARFF file
data, meta = arff.loadarff('data/PhishingData.arff')
df = pd.DataFrame(data)

# Convert bytes to string
for col in df.columns:
    if df[col].dtype == object:
        df[col] = df[col].str.decode('utf-8')

# Last column is class
target_col = df.columns[-1]

# Convert labels
df[target_col] = df[target_col].astype(int)

X = df.drop(columns=[target_col])
y = df[target_col]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Accuracy
pred = model.predict(X_test)
print('Phishing Model Accuracy:', accuracy_score(y_test, pred))

# Save
joblib.dump(model, 'models/phishing_model.pkl')

print('Phishing model saved!')