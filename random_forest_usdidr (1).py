# ==============================
# Import Library
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==============================
# Load Dataset
# ==============================
df = pd.read_csv('Indonesia_Financial_Time_Series.csv')

# ==============================
# Data Preprocessing
# ==============================
# Konversi kolom Date menjadi tipe datetime
df['Date'] = pd.to_datetime(df['Date'])

# Mengurutkan data berdasarkan tanggal (data time series)
df = df.sort_values(by='Date')

# Menangani missing value dengan menghapus baris yang mengandung nilai kosong
df = df.dropna()

# Reset index setelah proses cleaning
df = df.reset_index(drop=True)

# ==============================
# Menentukan Feature dan Target
# ==============================
# Target: USDIDR (nilai tukar Rupiah terhadap Dolar Amerika)
# Feature: OIL, GOLD, SP500, IHSG, VIX, CPI, BI_rate, US_rate
X = df[['OIL', 'GOLD', 'SP500', 'IHSG', 'VIX', 'CPI', 'BI_rate', 'US_rate']]
y = df['USDIDR']

# ==============================
# Train Test Split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# Random Forest Regressor
# ==============================
model = RandomForestRegressor(random_state=42)

# ==============================
# Training Model
# ==============================
model.fit(X_train, y_train)

# ==============================
# Prediction
# ==============================
y_pred = model.predict(X_test)

# ==============================
# MAE
# ==============================
mae = mean_absolute_error(y_test, y_pred)
print("MAE (Mean Absolute Error):", mae)

# ==============================
# RMSE
# ==============================
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("RMSE (Root Mean Squared Error):", rmse)

# ==============================
# R2 Score
# ==============================
r2 = r2_score(y_test, y_pred)
print("R2 Score:", r2)

# ==============================
# Scatter Plot Actual vs Prediction
# ==============================
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title('Actual vs Prediction USD/IDR')
plt.xlabel('Actual USD/IDR')
plt.ylabel('Predicted USD/IDR')
plt.grid(True)
plt.show()

# ==============================
# Feature Importance
# ==============================
feature_importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x=feature_importance.values, y=feature_importance.index, palette='viridis')
plt.title('Feature Importance - Random Forest Regressor')
plt.xlabel('Importance Score')
plt.ylabel('Feature')
plt.show()
