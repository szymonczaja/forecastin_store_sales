import os
from contextlib import asynccontextmanager
import pandas as pd 
from fastapi import FastAPI, Request
from pathlib import Path 
import datetime
from src.serving.schemas import HealthResponse, PredictionsResponse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_PRED_COLS = ["id", "date", "store_nbr", "family", "predicted_sales"]
DEFAULT_PREDICTIONS_URI = PROJECT_ROOT / "outputs" / "serving_predictions.csv"

def load_predictions(uri): 
    preds = pd.read_csv(uri)
    missed_columns = [x for x in REQUIRED_PRED_COLS if x not in preds.columns]
    if missed_columns:
        raise ValueError(f"Missing columns: {missed_columns} in {uri}")
    preds["date"] = pd.to_datetime(preds["date"]).dt.date
    return preds


def filter_predictions(df, store_nbr=None, family=None, date=None):
    if store_nbr is not None:
        df = df[df["store_nbr"] == store_nbr]
    if family is not None: 
        df = df[df["family"] == family]
    if date is not None: 
        df = df[df["date"] == date]
    return df 


def create_app(predictions_uri) -> FastAPI: 
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictions = load_predictions(predictions_uri)
        yield

    app = FastAPI(title="Store Sales Forecast API", lifespan=lifespan)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request): 
        return {"status": "ok", "predictions_loaded": len(request.app.state.predictions)}
    
    @app.get("/predictions", response_model=PredictionsResponse)
    def get_predictions(
        request: Request, 
        store_nbr: int | None = None, 
        family: str | None = None, 
        date: datetime.date | None = None
    ): 
        df = filter_predictions(request.app.state.predictions, store_nbr, family, date)
        return {"count": len(df), "predictions": df.to_dict(orient="records")}
        
    return app 


app = create_app(os.environ.get("PREDICTIONS_URI", str(DEFAULT_PREDICTIONS_URI)))