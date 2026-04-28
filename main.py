# ================================
# House Price Prediction Project
# ================================

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# 2. Load Dataset
# Make sure your dataset path is correct
data = pd.read_csv("datahouse_data.csv")

print("First 5 rows of dataset:")
print(data.head())


# 3. Data Preprocessing
# Drop missing values
data = data.dropna()

# Select features (Change column names based on your dataset)
# Example columns: area, bedrooms, bathrooms, price
X = data[['Area_in_Marla', 'bedrooms', 'baths']]
y = data['price']

print("\nFeatures used:")
print(X.head())


# 4. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ================================
# 5. Linear Regression Model
# ================================
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)


# ================================
# 6. Decision Tree Model
# ================================
dt_model = DecisionTreeRegressor(random_state=42)
dt_model.fit(X_train, y_train)

dt_predictions = dt_model.predict(X_test)


# ================================
# 7. Model Evaluation
# ================================
lr_mae = mean_absolute_error(y_test, lr_predictions)
dt_mae = mean_absolute_error(y_test, dt_predictions)

lr_r2 = r2_score(y_test, lr_predictions)
dt_r2 = r2_score(y_test, dt_predictions)

print("\n===== MODEL PERFORMANCE =====")
print("Linear Regression MAE:", lr_mae)
print("Decision Tree MAE:", dt_mae)

print("\nLinear Regression R2 Score:", lr_r2)
print("Decision Tree R2 Score:", dt_r2)


# ================================
# 8. Visualization
# ================================

# Scatter plot for actual vs predicted (Linear Regression)
plt.figure()
plt.scatter(y_test, lr_predictions)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Linear Regression: Actual vs Predicted")
plt.show()

# Scatter plot for actual vs predicted (Decision Tree)
plt.figure()
plt.scatter(y_test, dt_predictions)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Decision Tree: Actual vs Predicted")
plt.show()


# ================================
# 9. Sample Prediction
# ================================

# Example: Predict price of a new house
# Format: [area, bedrooms, bathrooms]
sample_house = np.array([[2000, 3, 2]])

lr_price = lr_model.predict(sample_house)
dt_price = dt_model.predict(sample_house)

print("\n===== SAMPLE PREDICTION =====")
print("Linear Regression Predicted Price:", lr_price[0])
print("Decision Tree Predicted Price:", dt_price[0])


# ================================
# 10. Feature Importance (Decision Tree)
# ================================
importance = dt_model.feature_importances_
features = X.columns

plt.figure()
plt.bar(features, importance)
plt.xlabel("Features")
plt.ylabel("Importance")
plt.title("Feature Importance (Decision Tree)")
plt.show()