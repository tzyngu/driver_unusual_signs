# Abnormal Driver Behavior Detection using Bi-LSTM

Hệ thống phát hiện hành vi bất thường của tài xế sử dụng mạng **Bidirectional LSTM (Bi-LSTM)** kết hợp trích xuất đặc trưng bằng **MediaPipe**.  
Project phân loại nhị phân (**Binary Classification**): `Safe` (An toàn) vs `Dangerous` (Nguy hiểm).

---

## Tổng quan

| Hạng mục | Chi tiết |
|---|---|
| **Bài toán** | Nhận diện hành vi bất thường của tài xế (buồn ngủ, mất tập trung) |
| **Phân loại** | Binary — `Safe (0)` vs `Dangerous (1)` |
| **Kiến trúc** | Bi-LSTM + BatchNormalization |
| **Đánh giá** | 5-Fold Group Cross-Validation (đảm bảo không rò rỉ dữ liệu giữa các subject) |
| **Đặc trưng** | MediaPipe Holistic — 1440 features / frame, chuỗi 90 frames |

### Ánh xạ nhãn

| Class gốc | Nhãn nhị phân |
|---|---|
| `0_Normal`, `1_Talking` | `0 -> Safe` |
| `2_Drowsy`, `3_Warning` | `1 -> Dangerous` |

---

## Cấu trúc project

```
biLSTM_DRIVER/
│
├── Train_Kaggle_Binary_All_Folds.ipynb   # Notebook train chính (5-fold, chạy trên Kaggle)
├── extract_features.py                   # Trích xuất đặc trưng từ video bằng MediaPipe
├── augment_data.py                       # Tăng cường dữ liệu video
├── subject_parser.py                     # Helper parse subject ID từ tên file
│
├── app_binary_demo.py                    # Demo trực tiếp bằng Streamlit (Binary)
├── run_demo.bat                          # Script chạy demo (Windows)
├── run_binary.bat                        # Script chạy binary demo (Windows)
├── setup_demo.bat                        # Script cài đặt môi trường
│
└── README.md
```

---

## Dataset & Model

> **Dataset và model được lưu trữ trên Google Drive (không commit vào repo do dung lượng lớn).**

| Tài nguyên | Link |
|---|---|
| Dataset đã trích xuất (`.npy` features) | [Google Drive](https://drive.google.com/drive/folders/1dVGoPwthUj3iIfhRp2sbDITM_miQezS9?usp=drive_link) |
| Model đã train (`binary_model_fold5.h5`) | [Google Drive](https://drive.google.com/file/d/1Rw1twR-WUytcKPyhoN-oBU4WOWLm8tCP/view?usp=drive_link) |

---

## Hướng dẫn sử dụng

### 1. Trích xuất đặc trưng từ video

```bash
python extract_features.py
```

Kết quả: các file `.npy` được lưu vào `Data_Features/<class_name>/`.

### 2. Tăng cường dữ liệu *(tùy chọn)*

```bash
python augment_data.py
```

### 3. Train mô hình (trên Kaggle)

1. Tải `Data_Features/` lên Kaggle Dataset.
2. Mở notebook `Train_Kaggle_Binary_All_Folds.ipynb` trên Kaggle.
3. Chạy toàn bộ notebook — sẽ tự động train 5 fold và xuất model + metrics.

### 4. Chạy Demo Streamlit

```bash
# Cài đặt lần đầu
setup_demo.bat

# Chạy demo
run_binary.bat
```

Hoặc chạy trực tiếp:

```bash
streamlit run app_binary_demo.py
```

---

## Kết quả Cross-Validation

| Fold | Accuracy |
|---|---|
| Fold 1 | *(điền sau khi train)* |
| Fold 2 | *(điền sau khi train)* |
| Fold 3 | *(điền sau khi train)* |
| Fold 4 | *(điền sau khi train)* |
| Fold 5 | *(điền sau khi train)* |
| **Mean +/- Std** | **     +/-     ** |

---

## Yêu cầu môi trường

```
tensorflow >= 2.10
mediapipe
opencv-python
streamlit
scikit-learn
numpy
matplotlib
seaborn
```

Cài đặt:

```bash
pip install tensorflow mediapipe opencv-python streamlit scikit-learn numpy matplotlib seaborn
```

---

## Giấy phép

MIT License

---
---

# Abnormal Driver Behavior Detection using Bi-LSTM (English)

A system for detecting abnormal driver behavior using a **Bidirectional LSTM (Bi-LSTM)** network combined with **MediaPipe** feature extraction.  
The project performs **Binary Classification**: `Safe` vs `Dangerous`.

---

## Overview

| Item | Detail |
|---|---|
| **Problem** | Detecting abnormal driver behavior (drowsiness, distraction) |
| **Classification** | Binary — `Safe (0)` vs `Dangerous (1)` |
| **Architecture** | Bi-LSTM + BatchNormalization |
| **Evaluation** | 5-Fold Group Cross-Validation (subject-independent, no data leakage) |
| **Features** | MediaPipe Holistic — 1440 features/frame, sequence length 90 frames |

### Label Mapping

| Original Class | Binary Label |
|---|---|
| `0_Normal`, `1_Talking` | `0 -> Safe` |
| `2_Drowsy`, `3_Warning` | `1 -> Dangerous` |

---

## Project Structure

```
biLSTM_DRIVER/
│
├── Train_Kaggle_Binary_All_Folds.ipynb   # Main training notebook (5-fold, run on Kaggle)
├── extract_features.py                   # Feature extraction from video using MediaPipe
├── augment_data.py                       # Video data augmentation
├── subject_parser.py                     # Helper to parse subject ID from filenames
│
├── app_binary_demo.py                    # Live Streamlit demo (Binary)
├── run_demo.bat                          # Demo launch script (Windows)
├── run_binary.bat                        # Binary demo launch script (Windows)
├── setup_demo.bat                        # Environment setup script
│
└── README.md
```

---

## Dataset & Model

> **Dataset and models are stored on Google Drive (not committed to the repo due to large file sizes).**

| Resource | Link |
|---|---|
| Extracted features (`.npy` files) | [Google Drive](https://drive.google.com/drive/folders/1dVGoPwthUj3iIfhRp2sbDITM_miQezS9?usp=drive_link) |
| Trained model (`binary_model_fold5.h5`) | [Google Drive](https://drive.google.com/file/d/1Rw1twR-WUytcKPyhoN-oBU4WOWLm8tCP/view?usp=drive_link) |

---

## Usage

### 1. Extract Features from Video

```bash
python extract_features.py
```

Output: `.npy` files saved to `Data_Features/<class_name>/`.

### 2. Data Augmentation *(optional)*

```bash
python augment_data.py
```

### 3. Train the Model (on Kaggle)

1. Upload `Data_Features/` as a Kaggle Dataset.
2. Open `Train_Kaggle_Binary_All_Folds.ipynb` on Kaggle.
3. Run all cells — the notebook will train all 5 folds and export models + metrics automatically.

### 4. Run the Streamlit Demo

```bash
# First-time setup
setup_demo.bat

# Launch demo
run_binary.bat
```

Or run directly:

```bash
streamlit run app_binary_demo.py
```

---

## Cross-Validation Results

| Fold | Accuracy |
|---|---|
| Fold 1 | *(fill after training)* |
| Fold 2 | *(fill after training)* |
| Fold 3 | *(fill after training)* |
| Fold 4 | *(fill after training)* |
| Fold 5 | *(fill after training)* |
| **Mean +/- Std** | **     +/-     ** |

---

## Requirements

```
tensorflow >= 2.10
mediapipe
opencv-python
streamlit
scikit-learn
numpy
matplotlib
seaborn
```

Install:

```bash
pip install tensorflow mediapipe opencv-python streamlit scikit-learn numpy matplotlib seaborn
```

---

## License

MIT License
