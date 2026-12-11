import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso
)

from sklearn.metrics import mean_squared_error

# =========================
# ĐỌC FILE CSV
# =========================

df = pd.read_csv("robot_energy_dataset_50.csv")

print(df.head())

# =========================
# TÁCH DỮ LIỆU
# =========================

X = df[['Speed', 'Load', 'Slope', 'Time']]

y = df['Energy']

# =========================
# LINEAR REGRESSION
# =========================

linear_model = LinearRegression()

linear_model.fit(X, y)

y_pred_linear = linear_model.predict(X)

# =========================
# RIDGE REGRESSION
# =========================

ridge_01 = Ridge(alpha=0.1)

ridge_01.fit(X, y)

ridge_1 = Ridge(alpha=1)

ridge_1.fit(X, y)

ridge_10 = Ridge(alpha=10)

ridge_10.fit(X, y)

# =========================
# LASSO REGRESSION
# =========================

lasso_01 = Lasso(alpha=0.1)

lasso_01.fit(X, y)

lasso_1 = Lasso(alpha=1)

lasso_1.fit(X, y)

lasso_10 = Lasso(alpha=10)

lasso_10.fit(X, y)

# =========================
# DỰ ĐOÁN
# =========================

y_pred_ridge = ridge_1.predict(X)

y_pred_lasso = lasso_1.predict(X)

# =========================
# TÍNH MSE
# =========================

mse_linear = mean_squared_error(y, y_pred_linear)

mse_ridge = mean_squared_error(y, y_pred_ridge)

mse_lasso = mean_squared_error(y, y_pred_lasso)

print("\nMSE Linear =", mse_linear)

print("MSE Ridge =", mse_ridge)

print("MSE Lasso =", mse_lasso)

# =========================
# HỆ SỐ HỒI QUY
# =========================

print("\nLinear Coefficients:")
print(linear_model.coef_)

print("\nRidge Coefficients:")
print(ridge_1.coef_)

print("\nLasso Coefficients:")
print(lasso_1.coef_)

# =========================
# THỬ NGHIỆM ALPHA
# =========================

print("\n===== Ridge Alpha =====")

print("alpha = 0.1 :", ridge_01.coef_)

print("alpha = 1 :", ridge_1.coef_)

print("alpha = 10 :", ridge_10.coef_)

print("\n===== Lasso Alpha =====")

print("alpha = 0.1 :", lasso_01.coef_)

print("alpha = 1 :", lasso_1.coef_)

print("alpha = 10 :", lasso_10.coef_)

# =========================
# VẼ ĐỒ THỊ
# =========================

plt.figure(figsize=(8,5))

plt.plot(y.values, label='Actual')

plt.plot(y_pred_linear, label='Linear')

plt.plot(y_pred_ridge, label='Ridge')

plt.plot(y_pred_lasso, label='Lasso')

plt.xlabel("Sample")

plt.ylabel("Energy Consumption")

plt.title("Linear vs Ridge vs Lasso")

plt.legend()

plt.grid(True)

plt.show()