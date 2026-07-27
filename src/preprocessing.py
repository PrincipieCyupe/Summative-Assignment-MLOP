import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import io

IMG_SIZE = 224   # ResNet-50 input size, the best perforing model saved
BATCH = 32


def load_classes(path="models/class_names.json"):
  with open(path) as f:
    return json.load(f)


def prepare_image(image_path):
  # turn one image file into a model ready batch, same as the notebook prediction
  img = keras.utils.load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
  arr = keras.utils.img_to_array(img)
  return np.expand_dims(arr, axis=0)


def load_one(path, label):
  # read and resize a single image for the tf.data pipeline
  img = tf.io.read_file(path)
  img = tf.io.decode_image(img, channels=3, expand_animations=False)
  img.set_shape([None, None, 3])
  img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
  return img, label


def build_dataset(paths, labels, class_to_idx, training=False):
  # build a tf.data pipeline for retraining, same steps as I used in the notebook
  idx = [class_to_idx[l] for l in labels]
  ds = tf.data.Dataset.from_tensor_slices((paths, idx))
  if training:
    ds = ds.shuffle(len(paths))
  ds = ds.map(load_one, num_parallel_calls=tf.data.AUTOTUNE)
  return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

def prepare_upload(file_bytes):
  # for images uploaded through the app or API
  img = Image.open(io.BytesIO(file_bytes)).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
  arr = np.array(img, dtype=np.float32)
  return np.expand_dims(arr, axis=0)