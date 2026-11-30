from contextlib import asynccontextmanager
import mlflow 
import numpy as np
import pandas as pd 
from fastapi import FastAPI, Request
from src.config import load_config
from pathlib import Path 
from src.preprocessing.preprocessing import load_raw_data, prepare_and_split_data

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_config(PROJECT_ROOT / "configs/config.yaml")
CONFIG["data"]["train_path"] = PROJECT_ROOT / CONFIG["data"]["train_path"]
CONFIG["data"]["test_path"] = PROJECT_ROOT / CONFIG["data"]["test_path"]
CONFIG["data"]["data_dir"] = PROJECT_ROOT / CONFIG["data"]["data_dir"]
  
def get_latest_forecast_run():
    tracking_config = CONFIG['tracking']
    model_name = CONFIG['model']['name']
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


@app.post('/forecast')
def forecast(request: Request):
    model = request.app.state.model 
    train_df, test_df = load_raw_data(CONFIG['data']['train_path'],CONFIG['data']['test_path'])
    _, _, _, _, X_test, test_ids = prepare_and_split_data(train_df, test_df, CONFIG)
    predictions = np.expm1(model.predict(X_test))
    predictions = np.clip(predictions, 0, None)
    results = pd.DataFrame({
        'id' : test_ids, 
        'predicted_sales' : predictions
    })
    return {"predictions" : results.to_dict(orient="records")}