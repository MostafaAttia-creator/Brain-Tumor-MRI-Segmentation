# 🧠 Brain Tumor MRI Segmentation

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![U-Net++](https://img.shields.io/badge/U--Net++-Segmentation-FF6F00?style=for-the-badge)
![Encoder](https://img.shields.io/badge/Encoder-ResNet50-E11D48?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-Web%20App-009688?style=for-the-badge&logo=fastapi&logoColor=white)

Deep learning system for automatic brain tumor segmentation from MRI images using **U-Net++** with a **ResNet50** encoder, served via **FastAPI** and an interactive Web UI.

---

## 📊 Training Results

Trained with **U-Net++ (ResNet50)** using combined **Dice (70%) + Focal (30%) Loss** (Early Stopping at Epoch 23):

| Metric | Value |
| :--- | :---: |
| **Architecture** | `U-Net++` (`ResNet50` encoder) |
| **Best Dice Score** | `89.01%` (`0.8901` @ Epoch 19) |
| **Best IoU Score** | `80.19%` (`0.8019` @ Epoch 19) |
| **Best Val Loss** | `0.1020` (@ Epoch 16) |
| **Best Train Loss** | `0.0653` (@ Epoch 20) |

---

## 📁 Project Structure
```text
brain-tumor-segmentation/
├── models/
│   └── best.pt
├── src/
│   ├── training/
│   │   ├── dataset.py
│   │   └── train.py
│   ├── inference/
│   │   └── predictor.py
│   └── api/
│       ├── main.py
│       └── schemas.py
├── frontend/
│   └── index.html
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Run the API and Web UI:**
```bash
uvicorn src.api.main:app --reload
```
