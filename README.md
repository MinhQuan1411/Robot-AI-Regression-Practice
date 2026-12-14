# Robot AI Regression Practice – Hồi quy tuyến tính, đa thức, Ridge/Lasso và Feature Engineering

**Bài tập thực hành 2 – Học máy.** Gồm 5 bài hồi quy trên dữ liệu mô phỏng robot và hệ thống thị giác AI. Các bài đi từ hồi quy tuyến tính cơ bản đến hồi quy đa thức, điều chuẩn Ridge/Lasso, feature engineering và kiểm định chéo K-Fold. Bài 5 có giao diện Tkinter.

| Bài | File | Bài toán | Mô hình |
|---|---|---|---|
| 1 | `Cau1-thuchanh.py` | Dự đoán **sai số vị trí (cm)** của robot từ tốc độ, độ trượt bánh, cường độ LiDAR, tải trọng | Linear Regression + StandardScaler |
| 2 | `Cau2-thuchanh.py` | Dự đoán **nhiệt độ động cơ (°C)** từ moment tải và thời gian hoạt động | Linear so với Polynomial bậc 2 |
| 3 | `bai3-thuchanh.py` | Dự đoán **năng lượng tiêu thụ** từ tốc độ, tải, độ dốc, thời gian | Linear, Ridge, Lasso (α = 0.1 / 1 / 10) |
| 4 | `bai4-thuchanh.py` | Dự đoán **thời gian xử lý ảnh (ms)** từ độ phân giải, số vật thể, % CPU, % GPU | Multiple Linear Regression + heatmap tương quan |
| 5 | `bai5-thuchanh.py` | Dự đoán **độ chính xác nhận dạng vật thể (%)** của robot từ độ sáng, khoảng cách, FPS, kích thước vật | Feature engineering + Linear/Polynomial + KFold 5, **GUI Tkinter** |

---

## 👥 Sinh viên thực hiện

| STT | Họ và tên | GitHub |
|:-:|---|---|
| 1 | Lại Đỗ Minh Quân | [@MinhQuan1411](https://github.com/MinhQuan1411) |
| 2 | Nguyễn Vũ Thanh | [@JustStarbon112](https://github.com/JustStarbon112) |
| 3 | Hồ Ấn Triệu | [@HoAnTrieu](https://github.com/HoAnTrieu) |
| 4 | Nguyễn Thị Thủy Tiên | [@ohgum998-max](https://github.com/ohgum998-max) |

## 🧩 Sơ đồ khối hệ thống

```mermaid
flowchart TB
    subgraph DATA["📂 Dữ liệu mô phỏng robot & Vision AI (CSV)"]
        direction LR
        D1["Bài 1<br/>sai số vị trí"]
        D2["Bài 2<br/>nhiệt độ động cơ"]
        D3["Bài 3<br/>năng lượng tiêu thụ"]
        D4["Bài 4<br/>thời gian xử lý ảnh"]
        D5["Bài 5<br/>độ chính xác nhận dạng"]
    end
    subgraph PIPE["⚙️ Quy trình chung"]
        direction LR
        P1["Chia train / test 80/20<br/>random_state=42"] --> P2["StandardScaler<br/>fit trên train"] --> P3["Feature engineering<br/>đa thức bậc 2 · tương tác"]
    end
    subgraph MOD["🧠 Mô hình"]
        direction LR
        M1["Linear Regression"]
        M2["Polynomial bậc 2"]
        M3["Ridge / Lasso<br/>α = 0.1 · 1 · 10"]
        M4["KFold 5"]
    end
    subgraph OUT["📊 Kết quả"]
        direction LR
        O1["MSE · RMSE · MAE · R²"]
        O2["Biểu đồ thực tế–dự đoán<br/>phần dư · heatmap · 3D"]
        O3["🔮 Dự đoán mẫu mới"]
        O4["🖥️ GUI Tkinter (Bài 5)"]
    end
    DATA --> PIPE --> MOD --> OUT

    classDef input fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef ctrl fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef comm fill:#FFF8E1,stroke:#F9A825,stroke-width:2px,color:#E65100
    classDef proc fill:#EDE7F6,stroke:#5E35B1,stroke-width:2px,color:#311B92
    classDef store fill:#E0F7FA,stroke:#00ACC1,stroke-width:2px,color:#006064
    classDef out fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    class D1,D2,D3,D4,D5 input
    class P1,P2,P3,M1,M2,M3,M4 proc
    class O1,O2,O3,O4 out
    style DATA fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style PIPE fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style MOD fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style OUT fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
```

<sub>🟦 Đầu vào / cảm biến · 🟩 Vi điều khiển / bộ điều khiển · 🟨 Truyền thông · 🟪 Xử lý / AI · 🩵 Lưu trữ / Cloud · 🟥 Đầu ra / cơ cấu chấp hành</sub>

## 📊 Dữ liệu & tiền xử lý

### Bộ dữ liệu

| Bài | File | Mẫu × cột | Đặc trưng đầu vào (khoảng giá trị) | Biến mục tiêu |
|---|---|---|---|---|
| 1 | `du_lieu_robot_50_mau.csv` | 50 × 5 | Tốc độ 0,5–3 m/s · độ trượt 1,2–9,8 % · cường độ LiDAR 48–95 · tải 10–60 kg | `Sai_so_vi_tri_cm` (1,5–12,5 cm) |
| 2 | `du_lieu_nhiet_do_robot_50_mau.csv` | 50 × 3 | Moment tải 10–108 N·m · thời gian hoạt động 5–54 phút | `Nhiet_do_dong_co_C` (35–419 °C) |
| 3 | `du_lieu_nang_luong_robot_50_mau.csv` *(code đang đọc sai tên file, xem Nhược điểm 1)* | 50 × 5 | Tốc độ 1–5,9 · tải 5–29,5 · góc nghiêng 2–26,5 · thời gian 10–59 | `Nang_luong_tieu_thu` (20–408) |
| 4 | `Vision_AI_50.csv` | 50 × 5 | Độ phân giải 2–20 MP · số vật 1–14 · CPU 20–98 % · GPU 30–99 % | `Processing_Time_ms` (76,7–221,8 ms) |
| 5 | `robot_object_accuracy_50.csv` *(do chương trình tự sinh)* | 50 × 5 → 50 × 7 | Độ sáng 20–100 · khoảng cách 1–5 m · fps 10–30 · kích thước vật 10–50 | `accuracy` (35–99 %) |

> Mình kiểm tra cả 4 file CSV trong repo: **không có giá trị thiếu**, toàn bộ là số. Vì vậy code không cần bước làm sạch hay điền khuyết. Đây là dữ liệu **mô phỏng** phục vụ bài thực hành.

### Các bước tiền xử lý

```mermaid
flowchart LR
    subgraph IN["📥 Dữ liệu (50 mẫu mỗi bài)"]
        D["📄 CSV có sẵn<br/>Bài 1 · 2 · 3 · 4"]
        G["🎲 Bài 5: 5 mẫu đề +<br/>45 mẫu sinh theo công thức"]
    end
    subgraph FE["🛠️ Feature engineering (Bài 5)"]
        F1["✖️ brightness_x_fps<br/>= sáng × fps"]
        F2["²  distance_squared<br/>= khoảng_cách²"]
    end
    subgraph SPLIT["✂️ Chia dữ liệu"]
        S1["Bài 1 · 2 · 4<br/>80 / 20 · seed 42<br/>40 train · 10 test"]
        S3["Bài 3: không chia"]
        S5["Bài 5: KFold 5<br/>+ fit toàn bộ"]
    end
    subgraph TF["📏 Biến đổi đặc trưng"]
        Z["StandardScaler<br/>Bài 1 · Bài 5<br/>(fit trên train / từng fold)"]
        P["PolynomialFeatures bậc 2<br/>Bài 2: 2 → 6 cột<br/>Bài 5: 6 → 27 cột"]
    end
    M["🧠 Linear · Polynomial<br/>Ridge · Lasso"]
    Y["🎯 1 giá trị số<br/>(hồi quy)"]
    D --> S1 & S3
    G --> F1 & F2 --> S5
    S1 --> Z & P
    S5 --> Z --> P
    S3 --> M
    Z --> M
    P --> M --> Y
    classDef input fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef ctrl fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef comm fill:#FFF8E1,stroke:#F9A825,stroke-width:2px,color:#E65100
    classDef proc fill:#EDE7F6,stroke:#5E35B1,stroke-width:2px,color:#311B92
    classDef store fill:#E0F7FA,stroke:#00ACC1,stroke-width:2px,color:#006064
    classDef out fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    class D,G input
    class F1,F2,S1,S3,S5,Z,P comm
    class M proc
    class Y out
    style IN fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style FE fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style SPLIT fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style TF fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
```

<sub>🟦 Dữ liệu vào · 🟨 Tiền xử lý · 🟪 Trích đặc trưng / mô hình · 🩵 Lưu trữ · 🟥 Đầu ra</sub>

| # | Việc làm | Bài | Code | Lý do | Kết quả |
|:-:|---|:-:|---|---|---|
| 1 | Tách đặc trưng `X` và mục tiêu `y` | 1–5 | `X = df[[...]]`, `y = df[...]` | Hồi quy có giám sát | 2–6 cột đặc trưng, 1 mục tiêu |
| 2 | **Sinh dữ liệu** 45 mẫu + 5 mẫu đề | 5 | `create_dataset()`: `np.random.uniform`, nhiễu N(0; 2,5), `np.clip(35, 99)`, seed 42 | Đề chỉ cho 5 mẫu, không đủ để huấn luyện | 50 mẫu |
| 3 | **Tạo đặc trưng mới** | 5 | `brightness_x_fps = do_sang × fps` · `distance_squared = khoang_cach²` | Mô tả **tương tác** (ảnh vừa sáng vừa mượt) và ảnh hưởng **phi tuyến** của khoảng cách | 4 → **6** đặc trưng |
| 4 | **Chia train/test 80/20** | 1, 2, 4 | `train_test_split(test_size=0.2, random_state=42)` | Đánh giá trên dữ liệu mô hình chưa thấy | 40 train · 10 test |
| 5 | **KFold 5** | 5 | `KFold(n_splits=5, shuffle=True, random_state=42)` | Với 50 mẫu, một lần chia 10 mẫu test không đáng tin; KFold cho R² trung bình 5 lần | 5 × (40 train · 10 test) |
| 6 | **Chuẩn hoá z-score** | 1, 5 | `StandardScaler`: `fit_transform(train)` → `transform(test)` (Bài 5 fit lại trong từng fold) | Đưa các đặc trưng có đơn vị khác nhau (m/s, %, kg…) về cùng thang; hệ số so sánh được với nhau | Trung bình 0, độ lệch chuẩn 1 |
| 7 | **Khai triển đa thức bậc 2** | 2, 5 | `PolynomialFeatures(degree=2)` | Cho phép mô hình tuyến tính học quan hệ cong và tích chéo | Bài 2: 2 → 6 cột (gồm hằng số) · Bài 5: 6 → **27** cột |

### 🎯 Đầu vào → đầu ra của mô hình

| Bài | Đầu vào | Đầu ra |
|---|---|---|
| 1 | **4** số: tốc độ, độ trượt, cường độ LiDAR, tải trọng (đã chuẩn hoá) | Sai số vị trí (cm) |
| 2 | **2** số: moment tải, thời gian → **6** cột sau khai triển bậc 2 | Nhiệt độ động cơ (°C) |
| 3 | **4** số: tốc độ, tải, góc nghiêng, thời gian | Năng lượng tiêu thụ |
| 4 | **4** số: độ phân giải, số vật thể, CPU %, GPU % | Thời gian xử lý ảnh (ms) |
| 5 | **6** số (4 gốc + 2 tạo mới) → **27** cột sau khai triển | Độ chính xác nhận diện vật (%) |

**Vì sao số đặc trưng thay đổi như vậy:**
- Mọi bài đều là **hồi quy**: đầu ra là **một số thực**, không phải nhãn lớp.
- Bài 2 và 5 **tăng** số cột bằng khai triển đa thức để mô hình tuyến tính học được đường cong. Với 2 biến gốc, bậc 2 tạo ra 1, x₁, x₂, x₁², x₁x₂, x₂² (6 cột). Với 6 biến, bậc 2 tạo ra 6 + 21 = 27 cột.
- Bài 5 thêm 2 đặc trưng tự tạo **trước khi** khai triển, vì giả thuyết đề bài là "ảnh sáng **và** mượt" và "khoảng cách tác động phi tuyến".
- Tăng cột giúp mô hình linh hoạt hơn, nhưng với **40 mẫu train và 27 cột** thì mô hình dễ học thuộc dữ liệu (xem Nhược điểm 5).

## 1. Cách làm từng bài

### Bài 1 – Sai số vị trí robot
- Chia dữ liệu train/test 80/20 (`random_state=42`) và chuẩn hoá bằng `StandardScaler`. Scaler chỉ được fit trên tập train nên không rò rỉ thông tin sang tập test.
- In MSE, RMSE, R² và hệ số hồi quy. Dự đoán cho một mẫu mới: tốc độ 2 m/s, trượt 5.5 %, LiDAR 70, tải 40 kg.
- Vẽ 4 biểu đồ: thực tế–dự đoán, hệ số, phần dư (residual), histogram phân bố.

### Bài 2 – Nhiệt độ động cơ
- So sánh `LinearRegression` với `PolynomialFeatures(degree=2)` + `LinearRegression`.
- Vẽ scatter dữ liệu, đường dự đoán của hai mô hình, đường cong đa thức. Dự đoán cho mẫu moment 60 Nm, thời gian 30 phút.

### Bài 3 – Ridge và Lasso
- Huấn luyện Linear, Ridge và Lasso với ba mức α. In hệ số để thấy:
  - **Ridge (L2)** thu nhỏ dần các hệ số;
  - **Lasso (L1)** có thể ép hệ số về đúng 0, tức tự chọn đặc trưng.

### Bài 4 – Thời gian xử lý của Vision AI
- Vẽ heatmap tương quan, chia train/test 80/20, in MAE/RMSE/R². Dự đoán cho cấu hình 20 MP, 12 vật thể, CPU 95 %, GPU 98 %.

### Bài 5 – GUI Feature Engineering (Tkinter)
Giao diện có 6 nút theo thứ tự, mỗi phần kết quả nằm trong một khung thu gọn/mở rộng được:
1. **Tạo dataset 50 mẫu**: 5 mẫu gốc của đề cộng 45 mẫu sinh theo quy luật
   `accuracy = 35 + 0.22·sáng + 0.55·fps + 0.35·kích_thước − 4.2·k/cách − 0.95·k/cách² + 0.006·sáng·fps + nhiễu N(0, 2.5)`,
   kẹp trong khoảng [35, 99].
2. **Feature engineering**: thêm `brightness_x_fps = sáng × fps` (chất lượng ảnh) và `distance_squared = khoảng_cách²` (ảnh hưởng phi tuyến).
3. **Huấn luyện** Linear và Polynomial bậc 2 trên 6 đặc trưng đã chuẩn hoá (27 đặc trưng sau khi khai triển đa thức). Sau đó chạy **KFold 5** với scaler fit riêng ở từng fold, tránh rò rỉ dữ liệu.
4. Vẽ **biểu đồ 2D** (độ sáng – accuracy) và **3D** (độ sáng, khoảng cách, accuracy) nhúng trong cửa sổ.
5. **Phân tích** các điều kiện làm giảm accuracy, kèm giải pháp.
6. **Dự đoán mẫu mới**: sáng 70, cách 3 m, 24 fps, kích thước 35.

## 2. Kết quả (chạy lại code với dữ liệu trong repo)

| Bài | Mô hình | Kết quả |
|---|---|---|
| 1 | Linear | R² = **0.9992**, RMSE = 0.094 cm. Mẫu mới dự đoán sai số 6.72 cm |
| 2 | Linear | R² = 0.890, MSE = 1331 |
| 2 | Polynomial bậc 2 | R² = **0.9987**, MSE = 15.4. Mẫu mới: Linear dự đoán 164.8 °C, Polynomial 127.3 °C |
| 4 | Multiple Linear | R² = **0.963**, MAE = 3.69 ms, RMSE = 4.57 ms. Mẫu mới dự đoán 252.6 ms |
| 5 | Linear (6 đặc trưng) | R² trên toàn bộ tập = 0.751. **KFold-5: R² trung bình = 0.39** (một fold âm: −1.21) |
| 5 | Polynomial bậc 2 | R² trên toàn bộ tập = 0.865. **KFold-5: R² trung bình = −1.45**, tức quá khớp (overfitting) nặng |
| 3 | — | **Không chạy được** với dữ liệu kèm theo (xem mục Nhược điểm) |

Nhận xét chính:
- Bài 2 cho thấy rõ lợi ích của hồi quy đa thức khi quan hệ phi tuyến: MSE giảm khoảng 86 lần.
- Bài 5 cho thấy rõ **cái bẫy của đánh giá trên tập huấn luyện**: mô hình đa thức đạt R² 0.865 trên dữ liệu đã học, nhưng trên dữ liệu chưa thấy thì tệ hơn cả việc đoán bằng giá trị trung bình.

## 3. Cài đặt và chạy

```bash
pip install -r requirements.txt
python bai4-thuchanh.py
python bai5-thuchanh.py     # mở giao diện, bấm các nút 1 → 6 theo thứ tự
```

> `Cau1` và `Cau2` đọc file theo **đường dẫn tuyệt đối** `C:\Users\Admin\Downloads\...`. Trên máy khác, sửa thành tên file (ví dụ `"du_lieu_robot_50_mau.csv"`) vì dữ liệu nằm cùng thư mục.

## 4. Ưu điểm
- Bao quát nhiều kỹ thuật hồi quy trong một bộ bài: tuyến tính, đa thức, điều chuẩn L1/L2, feature engineering, kiểm định chéo.
- Chia train/test và **chuẩn hoá đúng cách**: fit scaler trên tập train, và fit lại riêng trong từng fold ở bài 5.
- Có nhiều biểu đồ chẩn đoán (residual, actual–predicted, heatmap, 3D) và dự đoán cho mẫu mới, giúp diễn giải mô hình.
- Bài 5 có giao diện trực quan với các bước rõ ràng, phù hợp để trình bày. Dữ liệu sinh với `seed=42` nên lặp lại được.

## 5. Nhược điểm / khuyết điểm chưa khắc phục
1. **Bài 3 không chạy được**: code đọc `robot_energy_dataset_50.csv` với các cột tiếng Anh `Speed, Load, Slope, Time, Energy`, nhưng file đi kèm là `du_lieu_nang_luong_robot_50_mau.csv` với cột `Toc_do, Tai_trong, Goc_nghieng, Thoi_gian, Nang_luong_tieu_thu`.
2. Bài 3 **huấn luyện và đánh giá trên cùng dữ liệu** (không chia train/test). Ridge/Lasso **không chuẩn hoá đặc trưng**, nên mức phạt α tác động không đều lên các biến có thang đo khác nhau.
3. **Đa cộng tuyến nghiêm trọng**:
   - Bài 1: 4 biến đầu vào tương quan với nhau tới |r| ≈ 0.998, nên hệ số bị đổi dấu trái trực giác. Tốc độ mang hệ số −1.54 dù tương quan với sai số là +0.995; LiDAR mang +2.24 dù tương quan là −0.995. Vì vậy không thể dùng các hệ số này để kết luận "biến nào ảnh hưởng mạnh".
   - Bài 2: `Thoi_gian = Moment / 2` trên mọi dòng, tức hai biến thực chất là một.
   - Bài 3: cả 4 biến cùng tương quan 0.969 với năng lượng.
4. **Dữ liệu nhỏ và mô phỏng** (50 mẫu, nhiều bộ gần như tuyến tính hoàn hảo), nên R² ≈ 0.999 không phản ánh độ khó của bài toán thật. Tập test chỉ có 10 mẫu, chỉ số dao động lớn.
5. **Bài 5 quá khớp**: Polynomial bậc 2 trên 6 đặc trưng tạo ra 27 đặc trưng cho khoảng 40 mẫu train mỗi fold, nên R² CV âm. Mô hình cuối và các chỉ số hiển thị chính vẫn được **fit và đánh giá trên toàn bộ dữ liệu**. Hai đặc trưng chế sẵn (`sáng×fps`, `k/cách²`) lại bị khai triển bậc 2 thêm lần nữa, gây trùng lặp.
6. **Ngoại suy**: bài 4 dự đoán cho cấu hình ở biên dữ liệu (20 MP, CPU 95 %, GPU 98 %) ra 252.6 ms, vượt giá trị lớn nhất từng quan sát (221.8 ms). Ở bài 2, hai mô hình dự đoán chênh nhau 37 °C.
7. **File `bai5-thuchanh.py` gốc bị lỗi thụt lề ở 3 dòng** (102, 203, 375), nên Python báo `IndentationError` ngay khi chạy. Bản trong repo **đã được sửa thụt lề** (chỉ thêm khoảng trắng, không đổi logic) và đã chạy thử được các bước 1 → 6.
8. Code lặp lại nhiều, đường dẫn tuyệt đối, biểu đồ chỉ `plt.show()` mà không lưu. Bài 4 dự đoán bằng `np.array` không có tên cột nên sklearn phát cảnh báo. Bài 5 dùng `except:` trần.
9. **Feature engineering ở Bài 5 bị "vòng tròn"**: `accuracy` được **sinh ra** từ công thức có sẵn `sáng × fps` và `khoảng_cách²`, rồi hai đặc trưng mới lại đúng là hai số hạng đó. Mô hình "phát hiện" lại công thức sinh dữ liệu, nên không chứng minh được feature engineering có ích trên dữ liệu thật. Ngoài ra `np.clip(35, 99)` cắt các giá trị vượt biên, tạo điểm gãy mà hồi quy tuyến tính không mô tả được.
10. **Không có bước kiểm tra tính hợp lý của dữ liệu**: Bài 2 có nhiệt độ động cơ tới **419 °C**, vượt xa giới hạn cách điện thông thường của động cơ điện (khoảng 130–180 °C). Mô hình vẫn học và dự đoán theo các giá trị này. Nên thêm bước kiểm tra miền giá trị vật lý trước khi huấn luyện.

## 6. Hướng khắc phục & tối ưu
- Bài 3:
  - đổi tên file và cột cho khớp, hoặc thêm `df.rename(columns=…)`;
  - chia train/test;
  - dùng `Pipeline(StandardScaler(), Ridge())`;
  - chọn α bằng `RidgeCV`/`LassoCV` và vẽ đường đi của hệ số (regularization path) theo α.
- Xử lý đa cộng tuyến:
  - kiểm tra **VIF**;
  - bỏ bớt biến trùng (ví dụ chỉ giữ Moment ở bài 2);
  - dùng Ridge/PCA trước khi diễn giải hệ số;
  - đánh giá độ quan trọng bằng permutation importance thay vì đọc hệ số.
- Bài 5:
  - giảm số đặc trưng đa thức, chỉ giữ tương tác có ý nghĩa, hoặc dùng `PolynomialFeatures(interaction_only=True)` kèm Ridge;
  - báo cáo **R² KFold** làm chỉ số chính;
  - dùng `cross_val_score` với `Pipeline` cho gọn và an toàn;
  - giữ lại một tập test độc lập.
- Dùng `RepeatedKFold` hoặc thu thập thêm dữ liệu thật. Kiểm tra phân phối phần dư và hiện tượng phương sai sai số thay đổi (heteroscedasticity). Cảnh báo khi đầu vào nằm ngoài miền dữ liệu đã thấy.
- Đường dẫn tương đối (`pathlib`), lưu biểu đồ bằng `savefig`, tách hàm dùng chung, bắt lỗi cụ thể (`FileNotFoundError`).

## 🔐 Lỗ hổng còn tồn tại & hướng khắc phục (dành cho người tải về sử dụng)

> Đánh giá tĩnh mã nguồn ngày 13/12/2026. Dự án phục vụ **học tập**, chưa được kiểm thử bảo mật để dùng trong môi trường thật. Nếu tải về sử dụng, hãy đọc bảng dưới và khắc phục các mục 🔴 trước khi triển khai.

| # | Lỗ hổng | Vị trí | Mức | Rủi ro | Cách khắc phục |
|:-:|---|---|:-:|---|---|
| 1 | Đường dẫn tuyệt đối viết cứng (`C:\…`) | `Cau1-thuchanh.py`, `Cau2-thuchanh.py` | 🟡 Thấp | Chạy trên máy khác sẽ lỗi, hoặc ghi/ghi đè file vào thư mục ngoài ý muốn nếu thư mục đó tồn tại | Đổi sang đường dẫn tương đối theo thư mục dự án (`pathlib.Path(__file__).parent`) hoặc tham số dòng lệnh |
| 2 | `bai3-thuchanh.py` đọc file không có trong repo | `bai3-thuchanh.py` (`robot_energy_dataset_50.csv`) | 🟡 Thấp | Chạy báo `FileNotFoundError` | Đổi tên thành `du_lieu_nang_luong_robot_50_mau.csv` (file có sẵn) hoặc thêm file |
| 3 | Ghi đè file CSV trong thư mục đang chạy | `bai5-thuchanh.py` (`to_csv(...)`) | 🟡 Thấp | Có thể ghi đè file trùng tên của người dùng | Ghi vào thư mục `results/` riêng |
| 4 | Thư viện không ghim phiên bản | `requirements.txt` | 🟡 Thấp | Cài vào thời điểm khác có thể kéo bản mới không tương thích hoặc bản đã bị lỗi bảo mật | Tạo môi trường ảo (`python -m venv .venv`), cài rồi `pip freeze > requirements.lock`; kiểm tra bằng `pip-audit` |

### ✅ Checklist trước khi chạy

- [ ] Chạy từ thư mục gốc repo và sửa đường dẫn `C:\…`.

---
*Bài tập thực hành 2 – môn Học máy · Python, scikit-learn, pandas, matplotlib, seaborn, Tkinter.*
