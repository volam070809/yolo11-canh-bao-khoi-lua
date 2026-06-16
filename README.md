# YOLO11 - Hệ Thống Nhận Diện Khói và Lửa- Nhóm 2 Ca 1 DEEP LEARNING

> Huấn luyện và triển khai mô hình Deep Learning nhận diện khói và lửa cảnh báo cháy sớm sử dụng YOLO11.

---

## Mục lục

- [Giới thiệu](#giới-thiệu)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Cài đặt](#cài-đặt)
- [Dataset](#dataset)
- [Cách sử dụng](#cách-sử-dụng)
- [Kết quả](#kết-quả)

---

## Giới thiệu

Dự án xây dựng hệ thống nhận diện **khói (smoke)** và **lửa (fire)** theo thời gian thực bằng mô hình YOLO11. Hệ thống có thể:

- Nhận diện trên ảnh, video và webcam trực tiếp
- Phát cảnh báo âm thanh khi phát hiện khói/lửa
- Lưu log và snapshot các sự kiện nguy hiểm
- Đánh giá hiệu suất mô hình sau huấn luyện

---

## Cấu trúc dự án

```
yolo11-smoke-fire-detection/
├── src/
│   ├── train.py              # Huấn luyện mô hình
│   ├── predict_test.py       # Dự đoán trên ảnh/video
│   ├── detect_realtime.py    # Nhận diện thời gian thực (webcam/video)
│   ├── test_model.py         # Đánh giá mô hình trên tập test/val
│   └── check_dataset.py      # Kiểm tra và thống kê dataset
├── datasets/
│   └── fire_data/
│       ├── train/images/
│       ├── train/labels/
│       ├── valid/images/
│       ├── valid/labels/
│       ├── test/images/
│       └── test/labels/
├── runs/
│   ├── train/                # Kết quả huấn luyện
│   ├── predict/              # Kết quả dự đoán
│   ├── realtime/             # Log và snapshot thời gian thực
│   └── val/                  # Kết quả đánh giá
├── data.yaml                 # Cấu hình dataset
├── requirements.txt
└── README.md
```

---

## Cài đặt

### Yêu cầu
- Python 3.8+
- GPU (khuyến nghị, CPU sẽ rất chậm khi train)

### Các bước cài đặt

```bash
# 1. Clone repo
git clone https://github.com/volam070809/yolo11-canh-bao-khoi-lua.git
cd yolo11-canh-bao-khoi-lua

# 2. Tạo môi trường ảo (khuyến nghị)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# 3. Cài thư viện
pip install ultralytics opencv-python pyyaml torch
```

---

## Dataset

Cấu hình dataset trong file `data.yaml`:

```yaml
path: datasets/fire_data
train: train/images
val:   valid/images
test:  test/images

nc: 2
names:
  0: smoke
  1: fire
```

> Lưu ý: Thư mục validation phải đặt tên là `valid/` (không phải `val/`)

Trước khi train, kiểm tra dataset bằng lệnh:

```bash
python src/check_dataset.py
```

Lệnh này sẽ in thống kê:
- Số ảnh/label theo từng split (train/val/test)
- Số bounding box theo từng class
- Phát hiện label lỗi, ảnh bị hỏng
- Phân bố kích thước object (small/medium/large)

---

## Cách sử dụng

### 1. Huấn luyện mô hình

```bash
python src/train.py
```

Chỉnh thông số trong `train.py`:

| Tham số | Mặc định | Mô tả |
|---------|----------|-------|
| `EPOCHS` | `1` | Số epoch huấn luyện |
| `IMGSZ` | `640` | Kích thước ảnh đầu vào |
| `BATCH` | `8` | Batch size |
| `MODEL` | `yolo11n.pt` | Model base |

Kết quả lưu tại: `runs/train/train_fire_001/`

---

### 2. Dự đoán trên ảnh / video

```bash
python src/predict_test.py
```

Chỉnh `SOURCE` trong file `predict_test.py`:

```python
# Dự đoán thư mục ảnh test
SOURCE = "datasets/fire_data/test/images"

# Dự đoán 1 ảnh cụ thể
SOURCE = "test.jpg"

# Dự đoán video
SOURCE = "video.mp4"

# Dự đoán webcam
SOURCE = "0"
```

Kết quả lưu tại: `runs/predict/`

---

### 3. Nhận diện thời gian thực

```bash
# Dùng webcam mặc định
python src/detect_realtime.py

# Dùng video file
python src/detect_realtime.py --source video.mp4

# Tùy chỉnh ngưỡng confidence
python src/detect_realtime.py --source 0 --conf 0.5
```

**Phím tắt khi chạy:**

| Phím | Chức năng |
|------|-----------|
| `q` | Thoát chương trình |
| `s` | Chụp ảnh thủ công |
| `c` | Tăng ngưỡng confidence thêm 0.05 |

Kết quả (video + log + snapshot) lưu tại: `runs/realtime/<timestamp>/`

---

### 4. Đánh giá mô hình

```bash
# Mở menu chọn run
python src/test_model.py

# Tự động chọn run tốt nhất
python src/test_model.py --best

# Chọn run mới nhất
python src/test_model.py --latest

# Chọn run cụ thể
python src/test_model.py --run train_fire_003

# Đánh giá trên tập val thay vì test
python src/test_model.py --best --split val
```

**Metrics đầu ra:**

| Metric | Ý nghĩa |
|--------|---------|
| mAP@0.5 | Độ chính xác trung bình tại IoU=0.5 |
| mAP@0.5:0.95 | Độ chính xác trung bình tổng hợp |
| Precision | Tỉ lệ phát hiện đúng |
| Recall | Tỉ lệ không bỏ sót |
| F1 | Cân bằng giữa Precision và Recall |

Kết quả lưu tại: `runs/val/`

---

## Kết quả

Sau khi train và đánh giá, kết quả mẫu:

```
mAP@0.5      : 0.87   (87.0%)
mAP@0.5:0.95 : 0.62   (62.0%)
Precision    : 0.85   (85.0%)
Recall       : 0.83   (83.0%)
F1           : 0.84   (84.0%)
```

> Kết quả thực tế phụ thuộc vào dataset và số epoch huấn luyện.

---

## Công nghệ sử dụng

- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)
- [OpenCV](https://opencv.org/)
- [PyTorch](https://pytorch.org/)
- [PyYAML](https://pyyaml.org/)

---

## Tác giả

**volam070809**  
GitHub: [@volam070809](https://github.com/volam070809)
