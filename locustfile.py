# load test for the soil prediction API
import os
from locust import HttpUser, task, between

# picking one test image to send with each request
TEST_IMAGE = "data/test/Arid_Soil/1.jpg"

class SoilUser(HttpUser):
  wait_time = between(0.5, 1.5)

  @task(3)
  def predict(self):
    # the main load: upload an image and get a prediction
    with open(TEST_IMAGE, "rb") as f:
      self.client.post("/predict", files={"file": ("test.jpg", f, "image/jpeg")})

  @task(1)
  def health(self):
    self.client.get("/health")
