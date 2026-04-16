# 🧠 AI Disease Detection System (Digits + Skin Cancer)

## 📌 Overview

This project is an **AI-powered image classification system** that detects:

* 🔢 Handwritten digits (0–9)
* 🧬 Skin diseases using the HAM10000 dataset

It uses **Machine Learning (SVM)** with **PCA for dimensionality reduction** and provides predictions through a **FastAPI backend with a simple web interface**.

---

## 🚀 Features

* ✔ Dual dataset support (Digits + Skin Cancer)
* ✔ Image preprocessing using OpenCV
* ✔ Dimensionality reduction using PCA
* ✔ Classification using Support Vector Machine (SVM)
* ✔ FastAPI backend for predictions
* ✔ Simple and clean frontend UI
* ✔ Model persistence (no need to retrain every time)

---

## 🛠️ Tech Stack

* **Backend:** FastAPI (Python)
* **Machine Learning:** Scikit-learn (SVM, PCA, StandardScaler)
* **Image Processing:** OpenCV
* **Frontend:** HTML, CSS, JavaScript
* **Dataset:**

  * Digits Dataset(https://share.google/A0ReCCLZOOp3Tr13o) -> save it as digits
  * HAM10000 Skin Cancer Dataset(https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) -> save it as skin

---

## 📁 Project Structure

```
project/
│
├── backend/
│   ├── main.py
│   ├── loader.py
│   ├── model.py
│   ├── requirements.txt
│   └── saved/
│
├── dataset/
│   ├── digits/
│   └── skin/
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name/backend
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run Backend Server

```bash
uvicorn main:app --reload
```

---

## 🧪 Training the Model (First Time Only)

Open in browser:

```
http://127.0.0.1:8000/train
```

✔ This will:

* Load datasets
* Train model
* Save trained files

---

## 🔍 Prediction

### Run Frontend

Open:

```
frontend/index.html
```

### Steps:

1. Upload an image
2. Click **Analyze**
3. View prediction + confidence

---

## 📊 Output Example

```
Label: Melanoma  
Confidence: 91.23%
```

---

## 💾 Model Persistence

After training, models are saved in:

```
backend/saved/
```

👉 No need to retrain every time
👉 Directly run `/predict`

---

## ⚠️ Notes

* Dataset is **not included in repository** (large size)
* Ensure correct folder structure before running
* First training takes ~1–2 minutes

---

## 🔮 Future Enhancements

* 🔥 Deep Learning (CNN for higher accuracy)
* 🔥 Real Quantum SVM (QSVM with Qiskit)
* 🔥 Improved UI with image preview
* 🔥 Deployment (Cloud / Web Hosting)

---

## 👩‍💻 Author

**BHARATH DHARMASOTH**

---

## 📜 License

This project is for academic and educational purposes.
