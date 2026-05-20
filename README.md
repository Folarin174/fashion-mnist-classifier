# 👗 Fashion MNIST Image Classifier

A deep learning web application that classifies clothing images into 10 categories using a Convolutional Neural Network (CNN) built with PyTorch and deployed with Streamlit.

🔗 **Live App:** [fashion-mnist-classifier.streamlit.app](https://fashion-mnist-classifier-kpufx4mb3hxurxlnmn7uiv.streamlit.app)

---

## 📌 Project Overview

This project builds a CNN model trained on the Fashion MNIST dataset to classify grayscale clothing images into 10 categories. Users can upload any clothing image and instantly get a prediction with confidence scores for all categories.

---

## 👗 Classes

| Label | Item |
|-------|------|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

---

## 📂 Dataset

- **Source:** Fashion MNIST — Zalando Research
- **Training set:** 60,000 images
- **Test set:** 10,000 images
- **Image size:** 28x28 pixels (grayscale)
- **Classes:** 10 clothing categories

---

## 🔍 Project Steps

1. **Data Loading** — loaded Fashion MNIST dataset using TensorFlow/Keras datasets
2. **Preprocessing** — normalized pixel values from 0-255 to 0-1, reshaped for CNN input
3. **Model Building** — built a 3-layer CNN using PyTorch
4. **Model Training** — trained for 10 epochs using Adam optimizer
5. **Model Evaluation** — evaluated on 10,000 test images
6. **Deployment** — deployed as an interactive web app using Streamlit

---

## 📈 Model Performance

| Metric | Score |
|--------|-------|
| Test Accuracy | 90.79% |
| Ankle boot confidence | 100% |
| Trouser confidence | 100% |
| Pullover confidence | 99.93% |
| Shirt confidence | 93.28% |

---

## 🏗️ CNN Architecture

```
Input (28x28x1)
    ↓
Conv2D (32 filters) → ReLU → MaxPooling
    ↓
Conv2D (64 filters) → ReLU → MaxPooling
    ↓
Conv2D (128 filters) → ReLU
    ↓
Flatten → Dense (128) → ReLU → Dropout (0.5)
    ↓
Dense (10) → Softmax
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core programming language |
| PyTorch | CNN model building and training |
| TensorFlow/Keras | Dataset loading |
| NumPy | Data manipulation |
| Pillow | Image processing |
| Matplotlib | Data visualization |
| Streamlit | Web app deployment |
| GitHub | Version control |

---

## 🚀 Run Locally

1. Clone the repository:
```bash
git clone https://github.com/Folarin174/fashion-mnist-classifier.git
cd fashion-mnist-classifier
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the app:
```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
fashion-mnist-classifier/
│
├── app.py                      # Streamlit web app
├── fashion_mnist.ipynb         # Full training notebook
├── fashion_model_pytorch.pth   # Trained PyTorch model
├── requirements.txt            # Project dependencies
└── test_*.png                  # Sample test images
```

---

## 💡 Key Insights

- CNN achieved **90.79% accuracy** on 10,000 unseen test images
- Model is most confident on distinct items like **Ankle boots and Trousers**
- Slight uncertainty between **Shirt and T-shirt** is realistic — they look very similar
- Loss decreased consistently from **0.67 → 0.20** across 10 epochs showing healthy learning

---

## 👤 Author

**Umar Musa (Folarin174)**
- GitHub: [@Folarin174](https://github.com/Folarin174)
