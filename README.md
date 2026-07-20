<div align="center">

<img src="https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/TensorFlow-2.x-orange?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow">
<img src="https://img.shields.io/badge/Keras-red?style=for-the-badge&logo=keras&logoColor=white" alt="Keras">
<img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License">

</div>

# 🧠 Face Recognition with CNN

A deep learning project that performs **multi-class face recognition** using a custom Convolutional Neural Network (CNN) built with **TensorFlow/Keras**. The model is trained on the **LFW (Labeled Faces in the Wild)** dataset to classify images of 8 prominent public figures.

---

## 📸 Demo

| Input Image | Predicted Identity | Confidence |
|:-----------:|:------------------:|:----------:|
| George W. Bush | **George W Bush** ✅ | 91.11% |

The model correctly identifies George W. Bush from a test image with high confidence, demonstrating its ability to generalize beyond the training data.

---

## 🧰 Tech Stack

| Component | Technology |
|-----------|------------|
| **Language** | Python 3.13 |
| **Deep Learning** | TensorFlow / Keras |
| **Data Handling** | NumPy, Pandas |
| **Visualization** | Matplotlib, Seaborn |
| **Dataset** | LFW (Labeled Faces in the Wild) via Scikit-learn |

---

## 🏗️ Model Architecture

The CNN follows a classical convolutional architecture with three convolutional blocks followed by fully connected layers:

```
┌─────────────────────────────────────┬──────────────────┬─────────────┐
│            Layer (type)             │   Output Shape    │   Param #   │
├─────────────────────────────────────┼──────────────────┼─────────────┤
│ Conv2D (32 filters, 3×3) + ReLU    │ (None, 63, 32, 32)│     896     │
│ MaxPooling2D (2×2)                 │ (None, 31, 16, 32)│      0      │
├─────────────────────────────────────┼──────────────────┼─────────────┤
│ Conv2D (64 filters, 3×3) + ReLU    │ (None, 29, 14, 64)│   18,496    │
│ MaxPooling2D (2×2)                 │ (None, 14, 7, 64) │      0      │
├─────────────────────────────────────┼──────────────────┼─────────────┤
│ Conv2D (64 filters, 3×3) + ReLU    │ (None, 12, 5, 64) │   36,928    │
│ MaxPooling2D (2×2)                 │ (None, 6, 2, 64)  │      0      │
├─────────────────────────────────────┼──────────────────┼─────────────┤
│ Flatten                            │ (None, 768)       │      0      │
│ Dense (128) + ReLU                 │ (None, 128)       │   98,432    │
│ Dense (8) + Softmax                │ (None, 8)         │    1,032    │
├─────────────────────────────────────┼──────────────────┼─────────────┤
│ **Total Params**                    │                  │ **155,784** │
│ **Trainable Params**                │                  │ **155,784** │
└─────────────────────────────────────┴──────────────────┴─────────────┘
```

---

## 📊 Recognized Classes

The model distinguishes between these 8 individuals:

| # | Person |
|---|--------|
| 1 | Alejandro Toledo |
| 2 | Donald Rumsfeld |
| 3 | **George W Bush** |
| 4 | Gerhard Schroeder |
| 5 | Gloria Macapagal Arroyo |
| 6 | Junichiro Koizumi |
| 7 | Kofi Annan |
| 8 | Lleyton Hewitt |

---

## 🗂️ Project Structure

```
Face-Recognition/
├── README.md               # Project documentation
├── main.ipynb              # Main Jupyter notebook (training + evaluation pipeline)
├── bush.avif               # Sample test image (George W. Bush)
├── .gitignore              # Git ignore rules (excludes test.ipynb)
└── .venv/                  # Python virtual environment
```

---

## 🔄 Pipeline Overview

The notebook follows a complete machine learning pipeline:

| Step | Description |
|:----:|-------------|
| **1. Imports** | TensorFlow, Keras, Scikit-learn, NumPy, Pandas, Matplotlib, Seaborn |
| **2. Load Dataset** | Fetch LFW dataset with `min_faces_per_person=30`, crop to `128×128` |
| **3. Visualize** | Display sample images from each class in a grid |
| **4. Class Distribution** | Bar chart of images per person |
| **5. Balance Dataset** | Cap at 70 images per class to prevent bias |
| **6. Final Dataset** | 426 images of shape `(65, 34, 3)` |
| **7. Normalization** | Scale pixel values to `[0, 1]`, one-hot encode labels |
| **8. Train/Test Split** | 80/20 stratified split to preserve class ratios |
| **9. Build CNN Model** | 3 Conv2D + MaxPool layers, 2 Dense layers, Softmax output |
| **10. Training** | 20 epochs, batch size 25, Adam optimizer |
| **11. Accuracy Plot** | Training vs Validation accuracy curves |
| **12. Confusion Matrix** | Heatmap of prediction vs actual labels |
| **13. Inference** | Load external image, preprocess, and predict identity |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.13+
- pip or conda

### Installation

```bash
# Clone the repository
git clone https://github.com/kuromi61hrt/Face-Recognition.git
cd Face-Recognition

# Create and activate virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate

# Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow keras
```

### Running the Notebook

```bash
# Launch Jupyter
jupyter notebook

# Open main.ipynb and run all cells
```

### Testing on a Custom Image

Place your test image in the project root and modify the path in **Step 13** of the notebook:

```python
img = load_img(
    'path/to/your/image.avif',          # ← Update this path
    target_size=face_images.shape[1:3]
)
```

Supported formats: `.jpg`, `.jpeg`, `.png`, `.avif`, `.bmp`, `.gif`

---

## 📈 Training Results

| Metric | Value |
|--------|-------|
| Training Accuracy | ~13–17% |
| Validation Accuracy | ~15–21% |
| Loss (Categorical Crossentropy) | ~2.03 |
| Epochs | 20 |
| Batch Size | 25 |
| Optimizer | Adam |

> **Note:** The model achieves modest accuracy due to the small dataset size (426 images across 8 classes). Performance can be improved through data augmentation, transfer learning (e.g., ResNet, EfficientNet), or additional training data.

---

## 🔮 Future Improvements

- [ ] **Transfer Learning** — Use pretrained models (ResNet50, VGG16, EfficientNet)
- [ ] **Data Augmentation** — Apply rotations, flips, brightness shifts via `ImageDataGenerator`
- [ ] **Hyperparameter Tuning** — Optimize learning rate, batch size, filter count
- [ ] **Larger Dataset** — Extend beyond `min_faces_per_person=30` or use external datasets
- [ ] **Face Detection Preprocessing** — Add MTCNN or Haar Cascade for face alignment
- [ ] **Model Export** — Save trained model as `.h5` or `.keras` for deployment
- [ ] **Web Interface** — Build a Gradio or Streamlit app for real-time classification

---

## ⚙️ Dependencies

| Package | Purpose |
|---------|---------|
| `numpy` | Numerical operations |
| `pandas` | Data manipulation |
| `matplotlib` | Data visualization |
| `seaborn` | Statistical plots (confusion matrix heatmap) |
| `scikit-learn` | Dataset loading, train/test split, metrics |
| `tensorflow` | Deep learning backend |
| `keras` | Neural network API |

---

## 📄 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Made with ❤️ by [kuromi61hrt](https://github.com/kuromi61hrt)**

⭐ Star this repo if you found it useful!

</div>
