import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("data/diabetes_012_health_indicators_BRFSS2015.csv")

# Select the 8 features
features = ['HighBP', 'HighChol', 'BMI', 'Smoker', 'PhysActivity', 'HeartDiseaseorAttack', 'GenHlth', 'Age']
X = df[features]
y = df['Diabetes_012']  # Multiclass: 0, 1, 2

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LogisticRegression(max_iter=1000, multi_class='multinomial', solver='lbfgs')
model.fit(X_train, y_train)

# Evaluate
print("Train Accuracy:", model.score(X_train, y_train))
print("Test Accuracy:", model.score(X_test, y_test))

# Save model
os.makedirs("model", exist_ok=True)
with open("model/logistic_regression_model.sav", "wb") as f:
    pickle.dump(model, f)

print("Model saved to model/logistic_regression_model.sav")
