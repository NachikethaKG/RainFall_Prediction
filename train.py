import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib

# 1. Load dataset 
data = {
    'MinTemp': [8.0, 14.0, 13.4, 20.0, 11.0, 18.5, 7.2, 19.1],
    'MaxTemp': [24.3, 26.9, 22.9, 35.0, 21.0, 31.2, 18.0, 30.0],
    'Humidity9am': [70, 65, 80, 45, 90, 55, 85, 60],
    'Humidity3pm': [55, 40, 75, 30, 80, 45, 70, 50],
    'Pressure9am': [1017.6, 1012.4, 1007.7, 1010.0, 1005.2, 1015.0, 1008.0, 1013.5],
    'Pressure3pm': [1014.2, 1010.1, 1007.1, 1008.2, 1003.1, 1012.8, 1006.4, 1011.0],
    'RainToday': [0, 0, 1, 0, 1, 0, 1, 0], # 0: No, 1: Yes
    'RainTomorrow': [0, 0, 1, 0, 1, 0, 1, 0] # Target
}
df = pd.DataFrame(data)

# 2. Features and Target
X = df[['MinTemp', 'MaxTemp', 'Humidity9am', 'Humidity3pm', 'Pressure9am', 'Pressure3pm', 'RainToday']]
y = df['RainTomorrow']

# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Feature Scaling & Model Training
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# 5. Save Artifacts
joblib.dump(model, 'rainfall_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Model and Scaler exported successfully.")