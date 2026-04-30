import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# Load dataset
df = pd.read_csv("data/historical_data.csv")
df.columns = df.columns.str.strip()  # remove spaces

#Drop rows with missing Fault_Condition
df = df.dropna(subset=['Fault_Condition'])

#Fill numeric missing values with mean
col_mean = ['Temperature', 'RPM', 'Fuel_Efficiency', 'Vibration_X', 'Vibration_Y', 'Vibration_Z', 'Torque', 'Power_Output']
df[col_mean] = df[col_mean].fillna(df[col_mean].mean())

# Prepare features and target
X = df.drop(['Fault_Condition', 'Time_Stamp'], axis=1, errors='ignore')
y = df['Fault_Condition']

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest Classifier
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)

# Evaluate model
y_pred = rf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred)

# Print evaluation results
print("Model Accuracy:", accuracy)
print("Confusion Matrix:\n", conf_matrix)
print("Classification Report:\n", class_report)

# Save the model
joblib.dump((rf, X.columns.tolist()), "models/model_clf.pkl")
print("Model saved successfully.")