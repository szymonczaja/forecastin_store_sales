from contextlib import asynccontextmanager
import mlflow 
import numpy as np
import pandas as pd 
from pydantic import BaseModel, ConfigDict
from typing import Any
from fastapi import FastAPI, Request, HTTPException
from src.config import load_config

config = load_config("configs/config.yaml")

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: list[dict[str, Any]]
  
def get_latest_forecast_run():
    tracking_config = config['tracking']
    model_name = config['model']['name']
    mlflow.set_tracking_uri(tracking_config["tracking_uri"])
    experiment = mlflow.get_experiment_by_name(
        tracking_config['experiment_name']
    )
    if experiment is None: 
        raise RuntimeError("Mlflow experiment not found.")
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id], 
        filter_string=(
            f"tags.run_type = 'forecast' AND tags.model_name = '{model_name}'"
        ), 
        order_by=['start_time DESC'], 
        max_results=1
    )
    if runs.empty:
        raise RuntimeError("No forecast run found in MLflow")
    return runs.iloc[0]

def load_model():
    run = get_latest_forecast_run() 
    model_uri = f"runs:/{run['run_id']}/lightgbm-model"
    return mlflow.lightgbm.load_model(model_uri)

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model() 
    yield 

app = FastAPI(lifespan=lifespan)

@app.get('/health')
def health():
    return {"status" : "ok"}

@app.post("/predict")
def predict(request: Request, payload: PredictionRequest):
    model = request.app.state.model
    try:
        X = pd.DataFrame(payload.features)
        predictions = np.expm1(model.predict(X))
        predictions = np.clip(predictions, 0, None)
        return {"predictions": predictions.tolist()}
    except Exception as error:
        raise HTTPException(
            status_code=400, 
            detail=str(error)
        )