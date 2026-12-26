from pydantic import BaseModel, NonNegativeFloat
from typing import Literal
import datetime


class PredictionItem(BaseModel):
    id: int 
    date: datetime.date 
    store_nbr: int 
    family: str 
    predicted_sales: NonNegativeFloat


class PredictionsResponse(BaseModel):
    count: int 
    predictions: list[PredictionItem]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    predictions_loaded: int

