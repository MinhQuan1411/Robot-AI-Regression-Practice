import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_squared_error, r2_score

# =========================
# Đọc dữ liệu
# =========================
df = pd.read_csv(r"C:\Users\Admin\Downloads\du_lieu_robot_50_mau.csv")

print(df.head())

# =========================
# Kiểm tra dữ liệu thiếu
# =========================
print("\nKiem tra du lieu thieu:")
print(df.isnull().sum())

# =========================
# Tách input/output
# =========================
X = df[[
    'Toc_do_m_s',
    'Do_truot_percent',
    'Cuong_do_LiDAR',
    'Tai_trong_kg'
]]

y = df['Sai_so_vi_tri_cm']

# =========================
# Chia train/test
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# Chuẩn hóa dữ liệu
# =========================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# Tạo mô hình
# =========================
model = LinearRegression()

model.fit(X_train_scaled, y_train)

# =========================
# Dự đoán
# =========================
y_pred = model.predict(X_test_scaled)

# =========================
# Đánh giá mô hình
# =========================
mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nDanh gia mo hinh:")
print("MSE =", mse)
print("RMSE =", rmse)
print("R2 Score =", r2)

# =========================
# Hệ số hồi quy
# =========================
coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})

print("\nHe so hoi quy:")
print(coefficients)

# =========================
# Dự đoán dữ liệu mới
# =========================
new_data = pd.DataFrame({
    'Toc_do_m_s': [2.0],
    'Do_truot_percent': [5.5],
    'Cuong_do_LiDAR': [70],
    'Tai_trong_kg': [40]
})

new_data_scaled = scaler.transform(new_data)

prediction = model.predict(new_data_scaled)

print("\nSai so du doan =", prediction[0], "cm")

# =====================================================
# VẼ BIỂU ĐỒ
# =====================================================

# =========================
# 1. Biểu đồ Actual vs Predicted
# =========================
plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)

plt.xlabel("Gia tri thuc te")
plt.ylabel("Gia tri du doan")

plt.title("Actual vs Predicted")

plt.grid(True)

plt.show()

# =========================
# 2. Biểu đồ hệ số hồi quy
# =========================
plt.figure(figsize=(8,6))

plt.bar(coefficients['Feature'], coefficients['Coefficient'])

plt.xlabel("Feature")
plt.ylabel("Coefficient")

plt.title("He so anh huong cua cac bien")

plt.grid(True)

plt.show()

# =========================
# 3. Biểu đồ sai số
# =========================
errors = y_test - y_pred

plt.figure(figsize=(8,6))

plt.scatter(y_pred, errors)

plt.axhline(y=0, color='r', linestyle='--')

plt.xlabel("Gia tri du doan")
plt.ylabel("Sai so")

plt.title("Residual Error Plot")

plt.grid(True)

plt.show()

# =========================
# 4. Biểu đồ phân bố dữ liệu
# =========================
df.hist(figsize=(12,8))

plt.suptitle("Phan bo du lieu")

plt.show()