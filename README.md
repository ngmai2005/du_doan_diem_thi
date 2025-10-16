# Dự đoán điểm thi dựa trên số giờ học (Python)

Dự án nhỏ dùng **hồi quy tuyến tính** (Linear Regression) để dự đoán *điểm thi* từ *số giờ học*.
Bạn có thể:
- Huấn luyện mô hình từ file CSV (`data/study_hours.csv`)
- Dự đoán nhanh qua dòng lệnh (`predict.py`)
- Chạy giao diện web đơn giản bằng **Streamlit** (`app_streamlit.py`)

## 1. Cài đặt môi trường

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

## 2. Cấu trúc dự án

```
du_doan_diem_thi/
├─ data/
│  └─ study_hours.csv
├─ models/
│  └─ (linear_regression.pkl sẽ tạo sau khi train)
├─ src/
│  ├─ train.py
│  ├─ predict.py
│  └─ app_streamlit.py
├─ requirements.txt
└─ README.md
```

## 3. Huấn luyện mô hình

```bash
python src/train.py --data data/study_hours.csv --model models/linear_regression.pkl
```
Tuỳ chọn:
- `--poly 1` (mặc định 1: tuyến tính thuần)
- `--test_size 0.2` (mặc định 20% cho tập test)
- `--random_state 42`

Sau khi chạy, xem **kết quả** trong `models/metrics.json` và mô hình tại `models/linear_regression.pkl`.

## 4. Dự đoán nhanh qua CLI

```bash
python src/predict.py --model models/linear_regression.pkl --hours 4.5
```

## 5. Chạy giao diện web (Streamlit)

```bash
streamlit run src/app_streamlit.py
```
Vào đường link hiển thị (thường là http://localhost:8501).

## 6. Thay dữ liệu của bạn

- Mở `data/study_hours.csv` và thay bằng dữ liệu thật (2 cột: `hours`, `score`).
- Giờ học nên là số thực (float), điểm là 0–100.
- Huấn luyện lại mô hình: `python src/train.py ...`

## 7. Ghi chú
- Dự án minh hoạ cho quan hệ đơn giản **1 biến đầu vào** → **1 biến đầu ra**.
- Nếu dữ liệu có quan hệ cong, thử `--poly 2` để dùng đa thức bậc 2.
