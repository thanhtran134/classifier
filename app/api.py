from fastapi import FastAPI
import joblib
import yaml
from pydantic import BaseModel


def load_config(path="src/config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


config = load_config()
model = joblib.load(config["output"]["model_path"])

app = FastAPI()


class TextRequest(BaseModel):
    text: str


@app.get("/")
def home():
    return {"message": "Spam classifier API running"}


@app.post("/predict")
def predict(request: TextRequest):

    prediction = model.predict([request.text])[0]

    label_map = {0: "ham", 1: "spam"}

    return {
        "text": request.text,
        "prediction": label_map[prediction]
    }