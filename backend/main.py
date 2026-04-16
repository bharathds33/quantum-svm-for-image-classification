from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import cv2
import joblib

from loader import load_digits_dataset, load_skin_dataset
from model import train_model

app = FastAPI()

# -------- CORS --------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------- GLOBALS --------
model = None
pca = None
scaler = None

# -------- LOAD SAVED MODEL --------
def load_saved():
    global model, pca, scaler
    model = joblib.load("saved/model.pkl")
    pca = joblib.load("saved/pca.pkl")
    scaler = joblib.load("saved/scaler.pkl")

# -------- TRAIN --------
@app.get("/train")
def train():
    try:
        print("Loading datasets...")

        X1, y1 = load_digits_dataset("../dataset/digits", 50)
        X2, y2 = load_skin_dataset("../dataset/skin", 200)

        print("Digits:", X1.shape)
        print("Skin:", X2.shape)

        # combine datasets
        X = np.concatenate((X1, X2))
        y = np.concatenate((y1, y2 + 10))  # avoid label clash

        print("Training...")

        msg = train_model(X, y)

        return {"message": msg}

    except Exception as e:
        return {"error": str(e)}

# -------- LABEL INFO --------
labels = {
    0: "Digit 0", 1: "Digit 1", 2: "Digit 2", 3: "Digit 3",
    4: "Digit 4", 5: "Digit 5", 6: "Digit 6", 7: "Digit 7",
    8: "Digit 8", 9: "Digit 9",

    10: "Melanoma",
    11: "Nevus",
    12: "Basal Cell Carcinoma",
    13: "Actinic Keratosis",
    14: "Benign Keratosis",
    15: "Dermatofibroma",
    16: "Vascular Lesion"
}

# -------- PREDICT --------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        load_saved()

        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        img = cv2.resize(img, (28, 28))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = img / 255.0
        img = img.flatten().reshape(1, -1)

        img = scaler.transform(img)
        img = pca.transform(img)

        pred = int(model.predict(img)[0])
        prob = float(model.predict_proba(img).max())

        return {
            "prediction": pred,
            "label": labels.get(pred, "Unknown"),
            "confidence": prob
        }

    except Exception as e:
        return {"error": str(e)}

# -------- HOME --------
@app.get("/")
def home():
    return {"message": "QSVM API is running 🚀"}