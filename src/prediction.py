from preprocessing import prepare_image, load_classes, prepare_upload
from model import load_soil_model


def predict(image_path, model=None, classes=None):
  # This will return the predicted soil class and how confident the model is
  if model is None:
    model = load_soil_model()
  if classes is None:
    classes = load_classes()
  arr = prepare_image(image_path)
  proba = model.predict(arr, verbose=0)[0]
  i = int(proba.argmax())
  return classes[i], float(proba[i])

def predict_upload(file_bytes, model=None, classes=None):
  if model is None:
    model = load_soil_model()
  if classes is None:
    classes = load_classes()
  arr = prepare_upload(file_bytes)
  proba = model.predict(arr, verbose=0)[0]
  i = int(proba.argmax())
  return classes[i], float(proba[i])