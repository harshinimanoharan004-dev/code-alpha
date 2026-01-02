import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
data = pd.read_csv("car data.csv")
print("Dataset loaded successfully")
print(data.head())
print("\nColumns in dataset:\n", data.columns)

# 2. Select features and target
X = data[['Year', 'Present_Price', 'Driven_kms', 'Owner']]  # numerical features
y = data['Selling_Price']  # target

# 3. Handle missing values (if any)
X = X.fillna(X.mean())
y = y.fillna(y.mean())

# 4. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Predict on test set
y_pred = model.predict(X_test)

# 7. Evaluate model
print("\nModel Evaluation:")
print("Mean Absolute Error (MAE):", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error (MSE):", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# 8. Visualization: Actual vs Predicted
plt.scatter(y_test, y_pred, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Actual Selling Price (Lakh)")
plt.ylabel("Predicted Selling Price (Lakh)")
plt.title("Actual vs Predicted Car Prices")
plt.show()
