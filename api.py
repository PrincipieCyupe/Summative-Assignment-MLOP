# prediction and retraining API for the soil model
import sys
sys.path.insert(0, 'src')

import os
import sqlite3
from enum import Enum
from datetime import datetime
from fastapi import FastAPI, UploadFile, File
from model import load_soil_model, retrain_model
from preprocessing import load_classes, prepare_upload

app = FastAPI(title="Soil Classification API")

# load once at startup
model = load_soil_model()
classes = load_classes()
class_to_idx = {c: i for i, c in enumerate(classes)}

SoilClass = Enum('SoilClass', {c: c for c in classes})

# sqlite for tracking uploads
def init_db():
  conn = sqlite3.connect("uploads.db")
  conn.execute("""
    CREATE TABLE IF NOT EXISTS uploads (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      filename TEXT,
      soil_class TEXT,
      uploaded_at TEXT
    )
  """)
  conn.commit()
  return conn

db = init_db()

@app.get("/health")
def health():
  return {"status": "online", "classes": len(classes)}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
  data = await file.read()
  arr = prepare_upload(data)
  proba = model.predict(arr, verbose=0)[0]
  idx = int(proba.argmax())
  return {
    "class": classes[idx],
    "confidence": round(float(proba[idx]), 4)
  }

@app.post("/upload")
async def upload(soil_class: SoilClass, file: UploadFile = File(...)):
  cls = soil_class.value
  save_dir = os.path.join("data", "retrain", cls)
  os.makedirs(save_dir, exist_ok=True)
  path = os.path.join(save_dir, file.filename)
  with open(path, "wb") as out:
    out.write(await file.read())
  # log to database
  db.execute(
    "INSERT INTO uploads (filename, soil_class, uploaded_at) VALUES (?, ?, ?)",
    (file.filename, cls, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
  )
  db.commit()
  return {"saved": file.filename, "class": cls}

@app.get("/uploads")
def list_uploads():
  # show all uploaded files from the database
  rows = db.execute(
    "SELECT filename, soil_class, uploaded_at FROM uploads ORDER BY id DESC"
  ).fetchall()
  return [{"file": r[0], "class": r[1], "uploaded": r[2]} for r in rows]

@app.post("/retrain")
def retrain():
  global model
  retrain_dir = os.path.join("data", "retrain")
  if not os.path.exists(retrain_dir):
    return {"error": "no training data uploaded yet"}
  new_paths, new_labels = [], []
  for cls in os.listdir(retrain_dir):
    cls_path = os.path.join(retrain_dir, cls)
    if not os.path.isdir(cls_path):
      continue
    for fname in os.listdir(cls_path):
      if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
        new_paths.append(os.path.join(cls_path, fname))
        new_labels.append(cls)
  if not new_paths:
    return {"error": "no images found in data/retrain/"}
  history = retrain_model(new_paths, new_labels, class_to_idx, epochs=5)
  model = load_soil_model()
  return {
    "status": "retrained",
    "images": len(new_paths),
    "final_accuracy": round(history.history['accuracy'][-1], 4),
    "final_loss": round(history.history['loss'][-1], 4)
  }