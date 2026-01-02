import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -------------------------------------------------
# 1. Load Dataset
# -------------------------------------------------
data = pd.read_csv("Advertising.csv")

print("Dataset loaded successfully\n")
print(data.head())

# -------------------------------------------------
# 2. Drop unwanted column
# -------------------------------------------------
if 'Unnamed: 0' in data.columns:
    data = data.drop('Unnamed: 0', axis=1)

print("\nColumns after cleaning:\n", data.columns)

# -------------------------------------------------
# 3. Feature Selection
# -------------------------------------------------
X = data[['TV', 'Radio', 'Newspaper']]
y = data['Sales']

# -------------------------------------------------
# 4. Train-Test Split
# -------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------------------------
# 5. Train Model
# -------------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -------------------------------------------------
# 6. Prediction
# -------------------------------------------------
y_pred = model.predict(X_test)

# -------------------------------------------------
# 7. Model Evaluation
# -------------------------------------------------
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5   # FIXED HERE
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# -------------------------------------------------
# 8. Advertising Impact
# -------------------------------------------------
impact = pd.DataFrame({
    'Feature': X.columns,
    'Impact_on_Sales': model.coef_
})

print("\nAdvertising Impact on Sales:")
print(impact)

# -------------------------------------------------
# 9. Visualization
# -------------------------------------------------
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.show()

