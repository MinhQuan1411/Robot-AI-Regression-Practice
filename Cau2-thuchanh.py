import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# =========================
# ĐỌC DỮ LIỆU
# =========================
df = pd.read_csv(
    r"C:\Users\Admin\Downloads\du_lieu_nhiet_do_robot_50_mau.csv"
)

print(df.head())

# =========================
# KIỂM TRA DỮ LIỆU THIẾU
# =========================
print("\nKiem tra du lieu thieu:")
print(df.isnull().sum())

# =========================
# TÁCH INPUT / OUTPUT
# =========================
X = df[[
    'Moment_tai_Nm',
    'Thoi_gian_hoat_dong_phut'
]]

y = df['Nhiet_do_dong_co_C']

# =========================
# CHIA TRAIN / TEST
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================================
# CÂU 1 - VẼ BIỂU ĐỒ PHÂN TÁN
# =====================================================
plt.figure(figsize=(8,6))

plt.scatter(
    df['Moment_tai_Nm'],
    df['Nhiet_do_dong_co_C']
)

plt.xlabel("Moment tai (Nm)")
plt.ylabel("Nhiet do dong co (C)")
plt.title("Bieu do phan tan du lieu")

plt.grid(True)

plt.show()

# =====================================================
# CÂU 2 - LINEAR REGRESSION
# =====================================================
linear_model = LinearRegression()

linear_model.fit(X_train, y_train)

y_pred_linear = linear_model.predict(X_test)

# =====================================================
# POLYNOMIAL REGRESSION BẬC 2
# =====================================================
poly = PolynomialFeatures(degree=2)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

poly_model = LinearRegression()

poly_model.fit(X_train_poly, y_train)

y_pred_poly = poly_model.predict(X_test_poly)

# =====================================================
# CÂU 3 - ĐÁNH GIÁ MÔ HÌNH
# =====================================================

# =========================
# LINEAR REGRESSION
# =========================
mse_linear = mean_squared_error(
    y_test,
    y_pred_linear
)

r2_linear = r2_score(
    y_test,
    y_pred_linear
)

# =========================
# POLYNOMIAL REGRESSION
# =========================
mse_poly = mean_squared_error(
    y_test,
    y_pred_poly
)

r2_poly = r2_score(
    y_test,
    y_pred_poly
)

# =========================
# IN KẾT QUẢ
# =========================
print("\n===== LINEAR REGRESSION =====")

print("MSE =", mse_linear)
print("R2 =", r2_linear)

print("\n===== POLYNOMIAL REGRESSION =====")

print("MSE =", mse_poly)
print("R2 =", r2_poly)

# =====================================================
# SO SÁNH THỰC TẾ VÀ DỰ ĐOÁN
# =====================================================
plt.figure(figsize=(10,6))

plt.plot(
    y_test.values,
    label='Gia tri thuc te',
    marker='o'
)

plt.plot(
    y_pred_linear,
    label='Linear Prediction',
    marker='x'
)

plt.plot(
    y_pred_poly,
    label='Polynomial Prediction',
    marker='s'
)

plt.xlabel("Mau du lieu")
plt.ylabel("Nhiet do dong co")

plt.title("So sanh du doan")

plt.legend()

plt.grid(True)

plt.show()

# =====================================================
# CÂU 4 - DỰ ĐOÁN DỮ LIỆU MỚI
# =====================================================
new_data = pd.DataFrame({
    'Moment_tai_Nm': [60],
    'Thoi_gian_hoat_dong_phut': [30]
})

# =========================
# LINEAR PREDICTION
# =========================
linear_prediction = linear_model.predict(new_data)

# =========================
# POLYNOMIAL PREDICTION
# =========================
new_data_poly = poly.transform(new_data)

poly_prediction = poly_model.predict(new_data_poly)

# =========================
# KẾT QUẢ
# =========================
print("\n===== DU DOAN DU LIEU MOI =====")

print("Moment tai = 60 Nm")
print("Thoi gian hoat dong = 30 phut")

print("\nNhiet do du doan (Linear) =",
      linear_prediction[0], "C")

print("Nhiet do du doan (Polynomial) =",
      poly_prediction[0], "C")

# =====================================================
# VẼ ĐƯỜNG CONG POLYNOMIAL
# =====================================================
plt.figure(figsize=(8,6))

plt.scatter(
    df['Moment_tai_Nm'],
    df['Nhiet_do_dong_co_C'],
    label='Du lieu thuc te'
)

sorted_index = np.argsort(
    df['Moment_tai_Nm']
)

plt.plot(
    df['Moment_tai_Nm'].values[sorted_index],
    poly_model.predict(
        poly.transform(X)
    )[sorted_index],
    color='red',
    linewidth=3,
    label='Polynomial Regression'
)

plt.xlabel("Moment tai (Nm)")
plt.ylabel("Nhiet do dong co (C)")

plt.title("Polynomial Regression Bac 2")

plt.legend()

plt.grid(True)

plt.show()