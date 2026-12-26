# Standalone simple regression walkthrough with explicit sample inputs.
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

X = np.array([[1], [2], [3], [4], [5]], dtype=float)
y = np.array([3, 5, 7, 9, 11], dtype=float)
model = LinearRegression().fit(X, y)
prediction = model.predict([[6]])
print("Walkthrough: numeric regression")
print("Feature: x; target: y")
print("Slope:", round(float(model.coef_[0]), 4))
print("Intercept:", round(float(model.intercept_), 4))
print("Prediction at x=6:", round(float(prediction[0]), 4))
print("Training MSE:", round(float(mean_squared_error(y, model.predict(X))), 4))
