import datetime
import pathlib
from typing import Literal, Annotated, Any
from pydantic import BaseModel, PositiveInt, StringConstraints, NonNegativeInt, Field, model_validator, StrictBool


NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
PositiveIntList = Annotated[list[PositiveInt], Field(min_length=1)]
NonEmptyStrList = Annotated[list[NonEmptyStr], Field(min_length=1)]


class HPOConfig(BaseModel):
    n_trials: PositiveInt 
    n_folds: PositiveInt 
    direction: Literal["minimize"]
    metric: NonEmptyStr


class BacktestConfig(BaseModel): 
    initial_train_end: datetime.date
    validation_days: PositiveInt
    n_folds: PositiveInt 


class TrainingConfig(BaseModel): 
    early_stopping_rounds: PositiveInt 
    early_stopping_days: PositiveInt
    eval_metric: NonEmptyStr


class ProjectConfig(BaseModel): 
    name: NonEmptyStr
    random_state: NonNegativeInt


class DataConfig(BaseModel):
    train_path: pathlib.Path
    test_path: pathlib.Path
    data_dir: pathlib.Path 
    validation_start: datetime.date 


class FeaturesConfig(BaseModel): 
    group_columns: NonEmptyStrList
    horizon: PositiveInt
    lags: PositiveIntList
    rolling_windows: PositiveIntList
    rolling_std_window: PositiveInt


class ModelConfig(BaseModel): 
    name: NonEmptyStr 
    params: dict[str, Any]


class TrackingConfig(BaseModel): 
    experiment_name: NonEmptyStr 
    tracking_uri: NonEmptyStr 
    log_model: StrictBool


class ForecastConfig(BaseModel): 
    output_path: pathlib.Path


class Config(BaseModel):
    project: ProjectConfig
    data: DataConfig
    features: FeaturesConfig
    model: ModelConfig 
    training: TrainingConfig
    tracking: TrackingConfig
    backtesting: BacktestConfig
    hpo: HPOConfig
    forecast: ForecastConfig

    @model_validator(mode="after")
    def check_validation_days_equals_horizon(self):
        if self.backtesting.validation_days != self.features.horizon:
            raise ValueError("backtesting.validation_days must be equal to features.horizon")
        return self


def validate_config(config: dict) -> dict: 
    return Config.model_validate(config).model_dump(mode="json")