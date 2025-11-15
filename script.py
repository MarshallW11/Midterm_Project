import pickle
from typing import Dict

import uvicorn
import xgboost as xgb
from fastapi import FastAPI
from pydantic import BaseModel, RootModel



with open("dv.bin", "rb") as f_in:
    dv = pickle.load(f_in)

with open("xgb_model.bin", "rb") as f_in:
    xgb_model = pickle.load(f_in)

feature_names = dv.get_feature_names_out().astype(str).tolist()

app = FastAPI(title="Breast Cancer XGBoost API")


class BreastCancerFeatures(RootModel[Dict[str, float]]):
    pass


class PredictionResponse(BaseModel):
    probability: float
    prediction: int
    message: str


@app.post("/predict", response_model=PredictionResponse)
def predict(features: BreastCancerFeatures):
    data = features.root

    X = dv.transform([data])


    dmatrix = xgb.DMatrix(X, feature_names=feature_names)


    y_pred = float(xgb_model.predict(dmatrix)[0])
    y_class = int(y_pred >= 0.5)

    if y_class == 1:
        msg = "Prediction suggests a malignant tumor (positive) with a prediction of 1."
    else:
        msg = "Prediction suggests a benign tumor (negative) prediction of 0."

    return PredictionResponse(
        probability=y_pred,
        prediction=y_class,
        message=msg
    )


@app.get("/")
def root():
    return {"message": "Breast cancer XGBoost model is live"}
#Go to http://localhost:8000/docs to see the API documentation
if __name__ == "__main__":
    uvicorn.run("script:app", host="0.0.0.0", port=8000, reload=True)