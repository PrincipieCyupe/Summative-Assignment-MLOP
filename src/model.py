# loading and retraining the soil model
from tensorflow import keras
from preprocessing import build_dataset

MODEL_PATH = "models/soil_model.keras"


def load_soil_model(path=MODEL_PATH):
  # load the saved model the app uses for prediction
  return keras.models.load_model(path)


def retrain_model(new_paths, new_labels, class_to_idx, epochs=5, path=MODEL_PATH):
  # continue training the saved model on new images, then save it back
  # the saved model is the pre-trained base, so it picks up where it left off
  model = load_soil_model(path)
  train_ds = build_dataset(new_paths, new_labels, class_to_idx, training=True)
  model.compile(optimizer=keras.optimizers.Adam(1e-5),
                loss='sparse_categorical_crossentropy', metrics=['accuracy'])
  history = model.fit(train_ds, epochs=epochs)
  model.save(path)
  return history
