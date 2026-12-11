# =========================================================
# BÀI 4
# MULTIPLE LINEAR REGRESSION
# VISION AI SYSTEM
# =========================================================

# =========================================================
# IMPORT THƯ VIỆN
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =========================================================
# ĐỌC DỮ LIỆU
# =========================================================

df = pd.read_csv("Vision_AI_50.csv")

print("===== 5 DÒNG ĐẦU =====")

print(df.head())

# =========================================================
# CÂU 1 - HEATMAP
# =========================================================

plt.figure(figsize=(8,6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Heatmap tương quan")

plt.show()

# =========================================================
# TÁCH DỮ LIỆU
# =========================================================

X = df[['Resolution_MP',
        'Objects',
        'CPU_Usage',
        'GPU_Usage']]

y = df['Processing_Time_ms']

# =========================================================
# TRAIN TEST SPLIT 80/20
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# HUẤN LUYỆN MÔ HÌNH
# =========================================================

model = LinearRegression()

model.fit(X_train, y_train)

# =========================================================
# DỰ ĐOÁN
# =========================================================

y_pred = model.predict(X_test)

# =========================================================
# ĐÁNH GIÁ MÔ HÌNH
# =========================================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n===== KẾT QUẢ ĐÁNH GIÁ =====")

print("MAE =", round(mae, 4))

print("RMSE =", round(rmse, 4))

print("R2 Score =", round(r2, 4))

# =========================================================
# VẼ ĐỒ THỊ DỰ ĐOÁN
# =========================================================

plt.figure(figsize=(10,6))

plt.plot(
    y_test.values,
    marker='o',
    label='Actual'
)

plt.plot(
    y_pred,
    marker='x',
    label='Predicted'
)

plt.title("So sánh Actual và Predicted")

plt.xlabel("Mẫu dữ liệu test")

plt.ylabel("Processing Time (ms)")

plt.legend()

plt.grid(True)

plt.show()

# =========================================================
# CÂU 4 - DỰ ĐOÁN DỮ LIỆU MỚI
# =========================================================

new_data = np.array([[20, 12, 95, 98]])

prediction = model.predict(new_data)

print("\n===== DỰ ĐOÁN MỚI =====")

print(
    "Thời gian xử lý dự đoán =",
    round(prediction[0], 2),
    "ms"
)