# Smart Soil Intelligence

A soil type classification system built to help smallholder farmers identify their soil type from a photo and make informed decisions such as; grow crops that match it and etc.

## About the project

This project continues the work I started in the Introduction to Machine Learning summative assignment. My mission is rooted in agriculture. In my community in Eastern Rwanda, most people depend on farming for their income, but poor crop selection due to a lack of understanding of the soil leads to low yields and economic losses. Instead of relying on expensive lab tests, this system uses a trained deep learning model to classify soil from an image.

The goal of this assignment is to take that model and build the full machine learning pipeline around it: preprocessing, training, evaluation, an API, a web application, containerisation with Docker, and load testing with Locust.

## Dataset

The project uses the [Soil Classification Dataset](https://www.kaggle.com/datasets/ai4a-lab/comprehensive-soil-classification-datasets) which contains seven soil types:

- Alluvial Soil
- Arid Soil
- Black Soil
- Laterite Soil
- Mountain Soil
- Red Soil
- Yellow Soil

There are 1189 original images and 5097 CycleGAN augmented images. In the notebook, I split the data so that augmented images only go into training and never into validation or test, to avoid data leakage. Each augmented image shares its filename with the original it came from, so I match by filename and exclude augmented twins of any held out image.

The `data/` folder in this repo contains only a small sample of images per class, enough to test prediction and retraining locally. The full dataset is too large for GitHub. Download it from the Kaggle link above if you need the complete set.

## Model and evaluation

I trained three models and compared them:

| Model | Approach | Accuracy |	Precision |	Recall | Macro F1 |	Weighted F1 | AUC |
|-------|----------|----------|-----------|--------|----------|-------------|-----|
| ResNet50 Fine-tuned |	Transfer Learning |	0.8883 | 0.8440 | 0.8416 | 0.8395 |	0.8890 |0.9891 |
| Basic CNN | Deep Learning | 0.7486 | 0.7355 |	0.7540 | 0.7381 | 0.7543 | 0.9497 |
| Improved CNN | Deep Learning |0.7095 | 0.6994 | 0.7534 | 0.7051 |	0.7033 |0.9407 |

The ResNet-50 with transfer learning performed the best and is the model saved for deployment. The CNN models plateau in the 65 to 75 range because the training data is mostly synthetic (CycleGAN) while the test set is real photos, creating a domain gap that a from-scratch CNN cannot bridge well. Transfer learning overcomes this because the pretrained ImageNet features generalise better Even though, there was a left sign of overfitting still which means I would like to enhance it for the real world deployment.

The model is evaluated using accuracy, precision, recall, F1 score and AUC, along with confusion matrices, ROC curves and learning curves documented in the notebook.

## Features

The deployed web application has the following main functionalities:

**Prediction**: upload a soil image and get the predicted soil type with a confidence score and a probability chart for all classes.

**Data visualisations**: three features of the dataset explored with interpretations (class balance, average colour per class, brightness per class).

**Retraining**: upload new soil images by class, save them to disk and a SQLite database, then trigger retraining with a button. The saved model is used as the pre-trained base and training continues on the new data.

**Model uptime**: the dashboard shows whether the model is online, the uptime, and model file details.


## Project structure

```
Summative-Assignment-MLOP/
├── app.py                  # Streamlit web application
├── api.py                  # FastAPI for prediction and retraining
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── locustfile.py            # Locust load test script
├── README.md
├── notebook/
│   └── PrincipieCyubahiro_Summative_Assignment_MLOP.ipynb
├── src/
│   ├── preprocessing.py
│   ├── model.py
│   └── prediction.py
├── static/
│   ├── class_balance.png
│   ├── color_per_class.png
│   └── brightness_per_class.png
├── data/
│   ├── train/
│   ├── test/
└── models/
    ├── soil_model.keras
    └── class_names.json
```

## Local Setup

**Requirements**: Python 3.11, pip

1. Clone the repo:
```bash
git clone https://github.com/PrincipieCyupe/Summative-Assignment-MLOP.git
cd Summative-Assignment-MLOP
```

2. Install dependencies:
```bash
pip install -r requirements.txt
pip install fastapi uvicorn python-multipart
```

3. Make sure `models/soil_model.keras` and `models/class_names.json` are present. If using Git LFS:
```bash
git lfs pull
```

4. Run the Streamlit app:
```bash
streamlit run app.py
```

5. Run the FastAPI (separate terminal):
```bash
uvicorn api:app --port 8000
```

6. Run with Docker:
```bash
docker-compose up --build
```

## Deployed application

The Streamlit app is live at: [soilclassificationmodel.streamlit.app](https://soilclassificationmodel.streamlit.app)

![Dashboard](<static/screenshots/Screenshot 2026-07-28 113649.png>)

![Prediction](<static/screenshots/Screenshot 2026-07-28 113612.png>)

![Visualisations](<static/screenshots/Screenshot 2026-07-28 113731.png>)

![Retrain](<static/screenshots/Screenshot 2026-07-28 113754.png>)

## API endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /health | Model status |
| POST | /predict | Upload an image, get the soil class and confidence |
| POST | /upload | Upload an image for a soil class (saved for retraining) |
| GET | /uploads | View upload history from the database |
| POST | /retrain | Retrain the model on all uploaded images |

API docs available at `http://localhost:8000/docs` when running.

## Flood request simulation (Locust)

The API was load tested using Locust with 50 concurrent users hitting the Dockerised FastAPI.

**Results with 1 container:**

| Endpoint | Requests | Fails | Median (ms) | Avg (ms) | RPS |
|----------|----------|-------|-------------|----------|-----|
| POST /predict | 932 | 0 | 4900 | 5084 | 4.84 |
| GET /health | 300 | 0 | 11000 | 11434 | 1.56 |
| Aggregated | 1232 | 0 | 5500 | 6630 | 6.40 |

Zero failures across all requests. The model handled the load with a median response time of about 5 seconds per prediction.

![Locust statistics](<static/screenshots/Screenshot 2026-07-28 160340.png>)

![Locust charts](<static/screenshots/Screenshot 2026-07-28 160411.png>)

![Docker containers](<static/screenshots/Screenshot 2026-07-28 161926.png>)

## Video demo

YouTube link:
[Youtube demo video](https://youtu.be/IaRsOa4iE08) 

The short demo shows the prediction process (uploading a soil image and getting the correct class) and the retraining process (uploading new images, saving to database, triggering retrain).

## Tech stack

- Python 3.11
- TensorFlow / Keras (model training and inference)
- Streamlit (web application)
- FastAPI (API)
- Docker (containerisation)
- Locust (load testing)
- SQLite (upload tracking)
- Streamlit Community Cloud (deployment)
