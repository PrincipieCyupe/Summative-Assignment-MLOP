import sys
sys.path.insert(0, 'src')

import streamlit as st
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

from model import load_soil_model, retrain_model
from preprocessing import load_classes, prepare_upload

# page setup
st.set_page_config(
  page_title="Smart Soil Intelligence",
  page_icon="🌱",
  layout="wide"
)


st.markdown("""
<style>
  .main-title { font-size: 2.2rem; font-weight: 700; color: #2e7d32; margin-bottom: 0; }
  .sub-text { font-size: 1.05rem; color: #666; }
  .status-box { padding: 0.6rem 1rem; border-radius: 8px; font-weight: 600; text-align: center; }
  .online { background: #e8f5e9; color: #2e7d32; }
  .offline { background: #ffebee; color: #c62828; }
</style>
""", unsafe_allow_html=True)

# track when the app started
if 'start_time' not in st.session_state:
  st.session_state.start_time = time.time()

# load model and classes once (cached across reruns)
@st.cache_resource
def get_model():
  return load_soil_model()

@st.cache_resource
def get_classes():
  return load_classes()

try:
  model = get_model()
  classes = get_classes()
  class_to_idx = {c: i for i, c in enumerate(classes)}
  model_loaded = True
except Exception as e:
  model_loaded = False
  classes = []
  class_to_idx = {}

# sidebar
st.sidebar.title("🌱 Smart Soil Intelligence")
st.sidebar.markdown("Soil classification for smallholder farmers")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", ["Dashboard", "Predict", "Visualizations", "Retrain"])

# Dahboard
if page == "Dashboard":
  st.markdown('<p class="main-title">Smart Soil Intelligence</p>', unsafe_allow_html=True)
  st.markdown('<p class="sub-text">AI-powered soil type classification to help farmers grow the right crops</p>', unsafe_allow_html=True)
  st.markdown("---")

  col1, col2, col3 = st.columns(3)
  with col1:
    if model_loaded:
      st.markdown('<div class="status-box online">Model Online</div>', unsafe_allow_html=True)
    else:
      st.markdown('<div class="status-box offline">Model Offline</div>', unsafe_allow_html=True)
  with col2:
    uptime_sec = time.time() - st.session_state.start_time
    mins, secs = int(uptime_sec // 60), int(uptime_sec % 60)
    st.metric("Uptime", f"{mins}m {secs}s")
  with col3:
    st.metric("Soil Classes", len(classes))

  if model_loaded:
    st.markdown("---")
    st.subheader("Supported soil types")
    cols = st.columns(len(classes))
    for i, c in enumerate(classes):
      cols[i].success(c.replace("_", " "))

    if os.path.exists("models/soil_model.keras"):
      mod_time = os.path.getmtime("models/soil_model.keras")
      size_mb = os.path.getsize("models/soil_model.keras") / (1024 * 1024)
      st.caption(f"Model: {size_mb:.0f} MB | Last updated: {datetime.fromtimestamp(mod_time).strftime('%Y-%m-%d %H:%M')}")

# Predict
elif page == "Predict":
  st.markdown('<p class="main-title">Predict Soil Type</p>', unsafe_allow_html=True)
  st.markdown("Upload a soil image and the model will tell you which type it is.")
  st.markdown("---")

  uploaded = st.file_uploader("Choose a soil image", type=["jpg", "jpeg", "png"])

  if uploaded:
    col1, col2 = st.columns(2)
    with col1:
      st.image(uploaded, caption="Uploaded image", use_container_width=True)
    with col2:
      if st.button("Predict", use_container_width=True):
        with st.spinner("Classifying..."):
          arr = prepare_upload(uploaded.getvalue())
          proba = model.predict(arr, verbose=0)[0]
          idx = int(proba.argmax())
          label = classes[idx]
          conf = float(proba[idx])

        st.success(f"**{label.replace('_', ' ')}** ({conf:.1%} confident)")

        # show probabilities for all classes
        fig, ax = plt.subplots(figsize=(5, 3))
        colors = ['#2e7d32' if i == idx else '#bbb' for i in range(len(classes))]
        ax.barh([c.replace('_', ' ') for c in classes], proba, color=colors)
        ax.set_xlim(0, 1); ax.set_xlabel('Probability')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# Visualizations
elif page == "Visualizations":
  st.markdown('<p class="main-title">Data Insights</p>', unsafe_allow_html=True)
  st.markdown("Three features of the soil image dataset and what each tells us.")
  st.markdown("---")

  charts = [
    ("Class Balance (Real vs Augmented)", "static/class_balance.png",
     "The classes are imbalanced and most images are synthetic. "
     "Minority classes like Alluvial and Mountain have very few originals, "
     "making them harder to learn."),
    ("Average Colour per Class", "static/color_per_class.png",
     "Red soil sits high on the red channel and Black soil is low on every channel, "
     "so those two are easy to place. Others like Alluvial and Arid share a similar "
     "warm colour balance, so colour alone can not tell them apart."),
    ("Brightness per Class", "static/brightness_per_class.png",
     "Black soil is the darkest and the arid and yellow soils the brightest. "
     "Brightness adds a second signal that helps separate some classes.")
  ]

  for title, path, text in charts:
    st.subheader(title)
    if os.path.exists(path):
      st.image(path, use_container_width=True)
    else:
      st.warning(f"Chart image not found at {path}. Save it from the notebook.")
    st.markdown(text)
    st.markdown("---")

# Retrain
elif page == "Retrain":
  st.markdown('<p class="main-title">Retrain the Model</p>', unsafe_allow_html=True)
  st.markdown("Upload new soil images to improve the model over time.")
  st.markdown("---")

  # step 1: upload images for a class
  st.subheader("1. Upload images")
  selected_class = st.selectbox("Soil class for these images", classes if classes else ["no classes loaded"])
  uploaded_files = st.file_uploader(
    "Choose images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

  if uploaded_files and st.button("Save uploaded images"):
    save_dir = os.path.join("data", "retrain", selected_class)
    os.makedirs(save_dir, exist_ok=True)
    for f in uploaded_files:
      with open(os.path.join(save_dir, f.name), "wb") as out:
        out.write(f.getvalue())
    st.success(f"Saved {len(uploaded_files)} images to {selected_class}")

  # step 2: show what is ready
  st.markdown("---")
  st.subheader("2. Review uploaded data")
  retrain_dir = os.path.join("data", "retrain")
  total = 0
  if os.path.exists(retrain_dir):
    for cls in sorted(os.listdir(retrain_dir)):
      cls_path = os.path.join(retrain_dir, cls)
      if os.path.isdir(cls_path):
        count = len([f for f in os.listdir(cls_path)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        if count > 0:
          st.text(f"  {cls}: {count} images")
          total += count
  if total == 0:
    st.info("No images uploaded yet.")
  else:
    st.text(f"  Total: {total} images ready")

  # step 3: retrain
  st.markdown("---")
  st.subheader("3. Retrain")
  if total > 0:
    if st.button("Retrain Model", type="primary", use_container_width=True):
      new_paths, new_labels = [], []
      for cls in os.listdir(retrain_dir):
        cls_path = os.path.join(retrain_dir, cls)
        if not os.path.isdir(cls_path):
          continue
        for fname in os.listdir(cls_path):
          if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            new_paths.append(os.path.join(cls_path, fname))
            new_labels.append(cls)

      with st.spinner("Retraining... this may take a minute."):
        history = retrain_model(new_paths, new_labels, class_to_idx, epochs=5)

      st.success("Model retrained and saved.")
      if hasattr(history, 'history'):
        c1, c2 = st.columns(2)
        c1.metric("Final Accuracy", f"{history.history['accuracy'][-1]:.3f}")
        c2.metric("Final Loss", f"{history.history['loss'][-1]:.3f}")

      # reload the updated model
      st.cache_resource.clear()
      st.info("Model reloaded. Go to Predict to test it.")
  else:
    st.warning("Upload images first before retraining.")