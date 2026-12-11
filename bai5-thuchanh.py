# ===============================
# BÀI 5 - GUI FEATURE ENGINEERING + LINEAR / POLYNOMIAL REGRESSION
# Dự đoán độ chính xác nhận dạng vật thể của Robot AI
# ===============================

import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ===============================
# TẠO DATASET 50 MẪU
# ===============================

def create_dataset():
    np.random.seed(42)

    # 5 mẫu gốc trong đề
    base_data = pd.DataFrame({
        "do_sang": [100, 80, 60, 40, 20],
        "khoang_cach": [1, 2, 3, 4, 5],
        "fps": [30, 25, 20, 15, 10],
        "kich_thuoc": [50, 40, 30, 20, 10],
        "accuracy": [95, 89, 80, 68, 52]
    })

    # Tạo thêm 45 mẫu theo quy luật thực tế
    n_extra = 45

    do_sang = np.round(np.random.uniform(20, 100, n_extra), 2)
    khoang_cach = np.round(np.random.uniform(1, 5, n_extra), 2)
    fps = np.round(np.random.uniform(10, 30, n_extra), 2)
    kich_thuoc = np.round(np.random.uniform(10, 50, n_extra), 2)

    noise = np.random.normal(0, 2.5, n_extra)

    # Quy luật tạo accuracy:
    # Độ sáng cao, FPS cao, vật thể lớn -> accuracy tăng
    # Khoảng cách xa và distance^2 -> accuracy giảm mạnh
    accuracy = (
        35
        + 0.22 * do_sang
        + 0.55 * fps
        + 0.35 * kich_thuoc
        - 4.2 * khoang_cach
        - 0.95 * khoang_cach**2
        + 0.006 * do_sang * fps
        + noise
    )

    accuracy = np.clip(accuracy, 35, 99)
    accuracy = np.round(accuracy, 2)

    extra_data = pd.DataFrame({
        "do_sang": do_sang,
        "khoang_cach": khoang_cach,
        "fps": fps,
        "kich_thuoc": kich_thuoc,
        "accuracy": accuracy
    })

    df = pd.concat([base_data, extra_data], ignore_index=True)

    df.to_csv("robot_object_accuracy_50.csv", index=False)
    return df


# ===============================
# KHUNG MỞ / ĐÓNG
# ===============================

class CollapsibleFrame(ttk.Frame):
    def __init__(self, parent, title):
        super().__init__(parent)

        self.show = tk.BooleanVar(value=False)

        self.button = ttk.Checkbutton(
            self,
            text="▶ " + title,
            variable=self.show,
            command=self.toggle,
            style="Toolbutton"
        )
        self.button.pack(fill="x", pady=4)

        self.content = ttk.Frame(self)

    def toggle(self):
        if self.show.get():
            self.button.config(text=self.button.cget("text").replace("▶", "▼"))
            self.content.pack(fill="both", expand=True, padx=10, pady=5)
        else:
            self.button.config(text=self.button.cget("text").replace("▼", "▶"))
            self.content.forget()


# ===============================
# APP CHÍNH
# ===============================

class RobotAccuracyApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Bài 5 - Dự đoán độ chính xác nhận dạng vật thể Robot AI")
        self.root.geometry("1250x780")

        self.df = None
        self.df_fe = None

        self.X = None
        self.y = None
        self.X_scaled = None

        self.scaler = None
        self.linear_model = None
        self.poly_model = None
        self.poly = None

        self.y_pred_linear = None
        self.y_pred_poly = None

        self.linear_cv_scores = None
        self.poly_cv_scores = None

        self.setup_ui()

    def setup_ui(self):
        title = ttk.Label(
            self.root,
            text="BÀI 5 - DỰ ĐOÁN ĐỘ CHÍNH XÁC NHẬN DẠNG VẬT THỂ ROBOT AI",
            font=("Times New Roman", 18, "bold")
        )
        title.pack(pady=10)

        button_frame = ttk.Frame(self.root)
        button_frame.pack(fill="x", padx=15, pady=5)

        ttk.Button(
            button_frame,
            text="1. Tạo dataset 50 mẫu",
            command=self.generate_data
        ).pack(side="left", padx=5)

        ttk.Button(
            button_frame,
            text="2. Tạo đặc trưng mới",
            command=self.feature_engineering
        ).pack(side="left", padx=5)

        ttk.Button(
            button_frame,
            text="3. Huấn luyện mô hình",
            command=self.train_models
        ).pack(side="left", padx=5)

        ttk.Button(
            button_frame,
            text="4. Vẽ biểu đồ 2D",
            command=self.plot_2d
        ).pack(side="left", padx=5)

        ttk.Button(
            button_frame,
            text="5. Vẽ biểu đồ 3D",
            command=self.plot_3d
        ).pack(side="left", padx=5)

        ttk.Button(
            button_frame,
            text="6. Dự đoán mẫu mới",
            command=self.predict_new
        ).pack(side="left", padx=5)

        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill="both", expand=True, padx=15, pady=10)

        canvas = tk.Canvas(main_frame)
        scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)

        self.scroll_frame = ttk.Frame(canvas)

        self.scroll_frame.bind(
            "<Configure>",
            lambda event: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.frame_data = CollapsibleFrame(
            self.scroll_frame,
            "Dataset 50 mẫu và kiểm tra dữ liệu thiếu"
        )
        self.frame_data.pack(fill="x", pady=5)

        self.frame_fe = CollapsibleFrame(
            self.scroll_frame,
            "Câu 1 - Feature Engineering: Brightness × FPS và Distance²"
        )
        self.frame_fe.pack(fill="x", pady=5)

        self.frame_linear = CollapsibleFrame(
            self.scroll_frame,
            "Câu 2 - Linear Regression"
        )
        self.frame_linear.pack(fill="x", pady=5)

        self.frame_poly = CollapsibleFrame(
            self.scroll_frame,
            "Câu 2 - Polynomial Regression"
        )
        self.frame_poly.pack(fill="x", pady=5)

        self.frame_cv = CollapsibleFrame(
            self.scroll_frame,
            "Câu 3 - Cross Validation KFold và R² trung bình"
        )
        self.frame_cv.pack(fill="x", pady=5)

        self.frame_analysis = CollapsibleFrame(
            self.scroll_frame,
            "Câu 4 - Phân tích điều kiện làm giảm accuracy và giải pháp"
        )
        self.frame_analysis.pack(fill="x", pady=5)

        self.frame_predict = CollapsibleFrame(
            self.scroll_frame,
            "Dự đoán mẫu mới"
        )
        self.frame_predict.pack(fill="x", pady=5)

        self.frame_plot2d = CollapsibleFrame(
            self.scroll_frame,
            "Biểu đồ 2D - Độ sáng và Accuracy"
        )
        self.frame_plot2d.pack(fill="x", pady=5)

        self.frame_plot3d = CollapsibleFrame(
            self.scroll_frame,
            "Biểu đồ 3D - Độ sáng, khoảng cách, Accuracy"
        )
        self.frame_plot3d.pack(fill="x", pady=5)

    def clear_frame(self, frame):
        for widget in frame.winfo_children():
            widget.destroy()

    def add_text(self, frame, text, height=12):
        self.clear_frame(frame)

        box = tk.Text(
            frame,
            height=height,
            wrap="word",
            font=("Consolas", 11)
        )
        box.pack(fill="both", expand=True)

        box.insert("end", text)
        box.config(state="disabled")

    # ===============================
    # TẠO DATASET
    # ===============================

    def generate_data(self):
        self.df = create_dataset()

        text = "Đã tạo file: robot_object_accuracy_50.csv\n\n"
        text += "===== 10 DÒNG ĐẦU TIÊN =====\n"
        text += str(self.df.head(10))

        text += "\n\n===== KÍCH THƯỚC DỮ LIỆU =====\n"
        text += str(self.df.shape)

        text += "\n\n===== KIỂM TRA DỮ LIỆU THIẾU =====\n"
        text += str(self.df.isnull().sum())

        text += "\n\n===== QUY LUẬT TẠO DỮ LIỆU =====\n"
        text += "accuracy = 35 + 0.22*do_sang + 0.55*fps + 0.35*kich_thuoc\n"
        text += "           - 4.2*khoang_cach - 0.95*khoang_cach²\n"
        text += "           + 0.006*do_sang*fps + noise\n\n"
        text += "Ý nghĩa:\n"
        text += "- Độ sáng cao, FPS cao, vật thể lớn làm accuracy tăng.\n"
        text += "- Khoảng cách xa làm accuracy giảm mạnh.\n"
        text += "- Distance² mô phỏng ảnh hưởng phi tuyến của khoảng cách."

        self.add_text(self.frame_data.content, text, height=18)

        messagebox.showinfo("Hoàn tất", "Đã tạo dataset 50 mẫu.")

    # ===============================
    # CÂU 1: FEATURE ENGINEERING
    # ===============================

    def feature_engineering(self):
        try:
            self.df = pd.read_csv("robot_object_accuracy_50.csv")
        except:
            messagebox.showerror(
                "Lỗi",
                "Chưa có file robot_object_accuracy_50.csv. Hãy bấm tạo dataset trước."
            )
            return

        self.df_fe = self.df.copy()

        self.df_fe["brightness_x_fps"] = self.df_fe["do_sang"] * self.df_fe["fps"]
        self.df_fe["distance_squared"] = self.df_fe["khoang_cach"] ** 2

        self.df_fe.to_csv("robot_object_accuracy_50_feature_engineering.csv", index=False)

        text = "Đã tạo thêm đặc trưng mới:\n\n"
        text += "1. brightness_x_fps = do_sang × fps\n"
        text += "2. distance_squared = khoang_cach²\n\n"

        text += "===== 10 DÒNG DỮ LIỆU SAU FEATURE ENGINEERING =====\n"
        text += str(self.df_fe.head(10))

        text += "\n\nÝ nghĩa:\n"
        text += "- brightness_x_fps thể hiện chất lượng hình ảnh theo độ sáng và tốc độ khung hình.\n"
        text += "- distance_squared thể hiện tác động phi tuyến của khoảng cách camera.\n"
        text += "- Khi robot nhìn vật thể càng xa, accuracy có thể giảm nhanh hơn tuyến tính."

        self.add_text(self.frame_fe.content, text, height=18)

        messagebox.showinfo("Hoàn tất", "Đã tạo đặc trưng mới.")

    # ===============================
    # CÂU 2 + CÂU 3: TRAIN MODEL + KFOLD
    # ===============================

    def train_models(self):
        try:
            self.df_fe = pd.read_csv("robot_object_accuracy_50_feature_engineering.csv")
        except:
            messagebox.showerror(
                "Lỗi",
                "Chưa có file feature engineering. Hãy bấm tạo đặc trưng mới trước."
            )
            return

        self.X = self.df_fe[
            [
                "do_sang",
                "khoang_cach",
                "fps",
                "kich_thuoc",
                "brightness_x_fps",
                "distance_squared"
            ]
        ]

        self.y = self.df_fe["accuracy"]

        self.scaler = StandardScaler()
        self.X_scaled = self.scaler.fit_transform(self.X)

        # Linear Regression
        self.linear_model = LinearRegression()
        self.linear_model.fit(self.X_scaled, self.y)    
        self.y_pred_linear = self.linear_model.predict(self.X_scaled)

        linear_mae = mean_absolute_error(self.y, self.y_pred_linear)
        linear_rmse = np.sqrt(mean_squared_error(self.y, self.y_pred_linear))
        linear_r2 = r2_score(self.y, self.y_pred_linear)

        linear_text = "===== LINEAR REGRESSION =====\n\n"
        linear_text += "Công thức tổng quát:\n"
        linear_text += "y = β0 + β1*x1 + β2*x2 + β3*x3 + β4*x4 + β5*x5 + β6*x6\n\n"

        linear_text += "Trong đó:\n"
        linear_text += "x1 = do_sang\n"
        linear_text += "x2 = khoang_cach\n"
        linear_text += "x3 = fps\n"
        linear_text += "x4 = kich_thuoc\n"
        linear_text += "x5 = brightness_x_fps\n"
        linear_text += "x6 = distance_squared\n"
        linear_text += "y  = accuracy\n\n"

        linear_text += f"β0 = {self.linear_model.intercept_}\n\n"

        for name, coef in zip(self.X.columns, self.linear_model.coef_):
            linear_text += f"Hệ số của {name}: {coef}\n"

        linear_text += "\n===== ĐÁNH GIÁ TRÊN TOÀN BỘ DATASET =====\n"
        linear_text += f"MAE  = {linear_mae}\n"
        linear_text += f"RMSE = {linear_rmse}\n"
        linear_text += f"R²   = {linear_r2}\n"

        self.add_text(self.frame_linear.content, linear_text, height=18)

        # Polynomial Regression
        self.poly = PolynomialFeatures(degree=2, include_bias=False)
        X_poly = self.poly.fit_transform(self.X_scaled)

        self.poly_model = LinearRegression()
        self.poly_model.fit(X_poly, self.y)
        self.y_pred_poly = self.poly_model.predict(X_poly)

        poly_mae = mean_absolute_error(self.y, self.y_pred_poly)
        poly_rmse = np.sqrt(mean_squared_error(self.y, self.y_pred_poly))
        poly_r2 = r2_score(self.y, self.y_pred_poly)

        feature_names = self.poly.get_feature_names_out(self.X.columns)

        poly_text = "===== POLYNOMIAL REGRESSION BẬC 2 =====\n\n"
        poly_text += "Công thức cơ bản:\n"
        poly_text += "y = a0 + a1*x + a2*x²\n\n"
        poly_text += "Trong bài này, mô hình được mở rộng cho nhiều đặc trưng.\n\n"
        poly_text += f"a0 = {self.poly_model.intercept_}\n\n"

        poly_text += "===== MỘT SỐ HỆ SỐ ĐẦU TIÊN =====\n"
        for name, coef in list(zip(feature_names, self.poly_model.coef_))[:15]:
            poly_text += f"Hệ số của {name}: {coef}\n"

        poly_text += "\n===== ĐÁNH GIÁ TRÊN TOÀN BỘ DATASET =====\n"
        poly_text += f"MAE  = {poly_mae}\n"
        poly_text += f"RMSE = {poly_rmse}\n"
        poly_text += f"R²   = {poly_r2}\n"

        self.add_text(self.frame_poly.content, poly_text, height=18)

        self.run_kfold_cv()
        self.show_analysis()

        messagebox.showinfo("Hoàn tất", "Đã huấn luyện Linear Regression và Polynomial Regression.")
# ===============================
    # KFOLD CROSS VALIDATION THỦ CÔNG
    # ===============================

    def run_kfold_cv(self):
        kfold = KFold(n_splits=5, shuffle=True, random_state=42)

        linear_scores = []
        poly_scores = []

        for train_index, test_index in kfold.split(self.X):
            X_train = self.X.iloc[train_index]
            X_test = self.X.iloc[test_index]
            y_train = self.y.iloc[train_index]
            y_test = self.y.iloc[test_index]

            # Chuẩn hóa theo từng fold để tránh rò rỉ dữ liệu
            scaler_fold = StandardScaler()
            X_train_scaled = scaler_fold.fit_transform(X_train)
            X_test_scaled = scaler_fold.transform(X_test)

            # Linear Regression
            linear_fold = LinearRegression()
            linear_fold.fit(X_train_scaled, y_train)
            y_pred_linear = linear_fold.predict(X_test_scaled)
            linear_scores.append(r2_score(y_test, y_pred_linear))

            # Polynomial Regression
            poly_fold = PolynomialFeatures(degree=2, include_bias=False)
            X_train_poly = poly_fold.fit_transform(X_train_scaled)
            X_test_poly = poly_fold.transform(X_test_scaled)

            poly_model_fold = LinearRegression()
            poly_model_fold.fit(X_train_poly, y_train)
            y_pred_poly = poly_model_fold.predict(X_test_poly)
            poly_scores.append(r2_score(y_test, y_pred_poly))

        self.linear_cv_scores = np.array(linear_scores)
        self.poly_cv_scores = np.array(poly_scores)

        cv_table = pd.DataFrame({
            "Fold": [1, 2, 3, 4, 5],
            "R2 Linear Regression": self.linear_cv_scores,
            "R2 Polynomial Regression": self.poly_cv_scores
        })

        cv_text = "===== CROSS VALIDATION KFOLD =====\n\n"
        cv_text += "Số fold: 5\n"
        cv_text += "Mỗi lần: 4 phần train, 1 phần test\n\n"

        cv_text += str(cv_table)

        cv_text += "\n\n===== R² TRUNG BÌNH =====\n"
        cv_text += f"R² trung bình Linear Regression     = {self.linear_cv_scores.mean()}\n"
        cv_text += f"R² trung bình Polynomial Regression = {self.poly_cv_scores.mean()}\n\n"

        if self.poly_cv_scores.mean() > self.linear_cv_scores.mean():
            cv_text += "Kết luận: Polynomial Regression có R² trung bình cao hơn, mô hình phù hợp hơn với quan hệ phi tuyến.\n"
        else:
            cv_text += "Kết luận: Linear Regression có R² trung bình cao hơn, mô hình đơn giản nhưng ổn định hơn.\n"

        cv_text += "\nCông thức R²:\n"
        cv_text += "R² = 1 - Σ(yi - ŷi)² / Σ(yi - ȳ)²\n"

        self.add_text(self.frame_cv.content, cv_text, height=18)

    # ===============================
    # CÂU 4: PHÂN TÍCH
    # ===============================
    def show_analysis(self):
        coef_abs = pd.DataFrame({
            "Bien": self.X.columns,
            "He_so_tuyet_doi": np.abs(self.linear_model.coef_)
        }).sort_values(by="He_so_tuyet_doi", ascending=False)

        strongest = coef_abs.iloc[0]["Bien"]

        analysis_text = "===== PHÂN TÍCH ĐIỀU KIỆN LÀM GIẢM ACCURACY =====\n\n"

        analysis_text += "Bảng mức độ ảnh hưởng theo trị tuyệt đối hệ số Linear Regression:\n"
        analysis_text += str(coef_abs)

        analysis_text += "\n\nBiến có ảnh hưởng mạnh nhất theo mô hình là: "
        analysis_text += str(strongest)

        analysis_text += "\n\nNhận xét thực tế:\n"
        analysis_text += "- Khoảng cách camera lớn làm vật thể nhỏ hơn trên ảnh, YOLO khó nhận diện hơn.\n"
        analysis_text += "- Distance² cho thấy khi khoảng cách tăng, độ chính xác có thể giảm phi tuyến.\n"
        analysis_text += "- Độ sáng thấp làm ảnh thiếu chi tiết, dễ gây nhầm lẫn giữa các vật thể.\n"
        analysis_text += "- FPS thấp làm robot nhận ít khung hình hơn, ảnh hưởng đến nhận dạng thời gian thực.\n"
        analysis_text += "- Kích thước vật thể nhỏ làm số pixel chứa vật thể ít, độ chính xác giảm.\n\n"

        analysis_text += "===== ĐỀ XUẤT GIẢI PHÁP CẢI THIỆN CHO ROBOT AI =====\n\n"
        analysis_text += "1. Cải thiện ánh sáng môi trường:\n"
        analysis_text += "- Gắn đèn LED phụ trợ hoặc dùng camera có khả năng xử lý thiếu sáng.\n\n"

        analysis_text += "2. Giảm khoảng cách camera đến vật thể:\n"
        analysis_text += "- Điều chỉnh vị trí camera, dùng zoom quang học hoặc tăng độ phân giải ảnh.\n\n"

        analysis_text += "3. Tăng FPS camera:\n"
        analysis_text += "- Dùng camera FPS cao, giảm độ phân giải nếu cần xử lý thời gian thực.\n\n"

        analysis_text += "4. Tăng kích thước vật thể trên ảnh:\n"
        analysis_text += "- Đặt camera gần hơn, chọn góc nhìn tốt hơn, hoặc dùng kỹ thuật crop ROI.\n\n"

        analysis_text += "5. Cải thiện mô hình AI:\n"
        analysis_text += "- Fine-tune YOLO với dữ liệu thực tế của robot.\n"
        analysis_text += "- Bổ sung dữ liệu trong điều kiện ánh sáng yếu, vật thể xa, FPS thấp.\n"
        analysis_text += "- Dùng data augmentation: blur, brightness, noise, scale.\n"

        self.add_text(self.frame_analysis.content, analysis_text, height=22)

    # ===============================
    # DỰ ĐOÁN MẪU MỚI
    # ===============================

    def predict_new(self):
        if self.linear_model is None or self.poly_model is None:
            messagebox.showerror("Lỗi", "Bạn cần huấn luyện mô hình trước.")
            return

        new_data = pd.DataFrame({
            "do_sang": [70],
            "khoang_cach": [3],
            "fps": [24],
            "kich_thuoc": [35]
        })

        new_data["brightness_x_fps"] = new_data["do_sang"] * new_data["fps"]
        new_data["distance_squared"] = new_data["khoang_cach"] ** 2

        new_scaled = self.scaler.transform(new_data)

        pred_linear = self.linear_model.predict(new_scaled)

        new_poly = self.poly.transform(new_scaled)
        pred_poly = self.poly_model.predict(new_poly)

        text = "===== DỰ ĐOÁN MẪU MỚI =====\n\n"
        text += "Dữ liệu đầu vào:\n"
        text += str(new_data)

        text += "\n\nKết quả dự đoán Accuracy:\n"
        text += f"Linear Regression: {pred_linear[0]:.3f} %\n"
        text += f"Polynomial Regression: {pred_poly[0]:.3f} %\n"

        text += "\nNhận xét:\n"
        text += "- Nếu độ sáng và FPS khá tốt, accuracy có xu hướng cao.\n"
        text += "- Nếu khoảng cách tăng, accuracy giảm rõ rệt.\n"

        self.add_text(self.frame_predict.content, text, height=12)

    # ===============================
    # BIỂU ĐỒ 2D
    # ===============================

    def plot_2d(self):
        if self.linear_model is None:
            messagebox.showerror("Lỗi", "Bạn cần huấn luyện mô hình trước.")
            return

        self.clear_frame(self.frame_plot2d.content)

        sort_idx = np.argsort(self.df_fe["do_sang"].values)

        x_sorted = self.df_fe["do_sang"].values[sort_idx]
        y_true = self.y.values[sort_idx]
        y_linear = self.y_pred_linear[sort_idx]
        y_poly = self.y_pred_poly[sort_idx]

        fig = Figure(figsize=(10, 5), dpi=100)
        ax = fig.add_subplot(111)

        ax.scatter(x_sorted, y_true, label="Accuracy thực tế")
        ax.plot(x_sorted, y_linear, marker="o", label="Linear Regression")
        ax.plot(x_sorted, y_poly, marker="o", label="Polynomial Regression")

        ax.set_title("Biểu đồ 2D: Độ sáng và Accuracy")
        ax.set_xlabel("Độ sáng môi trường")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(True)
        ax.legend()

        canvas = FigureCanvasTkAgg(fig, master=self.frame_plot2d.content)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    # ===============================
    # BIỂU ĐỒ 3D
    # ===============================

    def plot_3d(self):
        if self.df_fe is None:
            messagebox.showerror("Lỗi", "Bạn cần tạo đặc trưng và huấn luyện trước.")
            return

        self.clear_frame(self.frame_plot3d.content)

        fig = Figure(figsize=(10, 6), dpi=100)
        ax = fig.add_subplot(111, projection="3d")

        ax.scatter(
            self.df_fe["do_sang"],
            self.df_fe["khoang_cach"],
            self.df_fe["accuracy"],
            label="Dữ liệu thực tế"
        )

        ax.set_title("Biểu đồ 3D: Độ sáng - Khoảng cách - Accuracy")
        ax.set_xlabel("Độ sáng")
        ax.set_ylabel("Khoảng cách camera (m)")
        ax.set_zlabel("Accuracy (%)")
        ax.legend()

        canvas = FigureCanvasTkAgg(fig, master=self.frame_plot3d.content)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)


# ===============================
# CHẠY CHƯƠNG TRÌNH
# ===============================

if __name__ == "__main__":
    root = tk.Tk()
    app = RobotAccuracyApp(root)
    root.mainloop()