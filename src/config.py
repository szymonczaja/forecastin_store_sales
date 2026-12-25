import datetime
import pathlib
import yaml
from typing import Literal, Annotated, Any
from pydantic import BaseModel, StringConstraints, Field, model_validator, StrictBool, StrictInt


NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
NonEmptyStrList = Annotated[list[NonEmptyStr], Field(min_length=1)]
PositiveStrictInt = Annotated[StrictInt, Field(gt=0)]
NonNegativeStrictInt = Annotated[StrictInt, Field(ge=0)]
PositiveIntList = Annotated[list[PositiveStrictInt], Field(min_length=1)]



class HPOConfig(BaseModel):
    n_trials: PositiveStrictInt 
    n_folds: PositiveStrictInt 
    direction: Literal["minimize"]
    metric: NonEmptyStr


class BacktestConfig(BaseModel): 
    initial_train_end: datetime.date
    validation_days: PositiveStrictInt
    n_folds: PositiveStrictInt 


class TrainingConfig(BaseModel): 
    early_stopping_rounds: PositiveStrictInt 
    early_stopping_days: PositiveStrictInt
    eval_metric: NonEmptyStr


class ProjectConfig(BaseModel): 
    name: NonEmptyStr
    random_state: NonNegativeStrictInt


class DataConfig(BaseModel):
    train_path: pathlib.Path
    test_path: pathlib.Path
    data_dir: pathlib.Path 
    validation_start: datetime.date 


class FeaturesConfig(BaseModel): 
    group_columns: NonEmptyStrList
    horizon: PositiveStrictInt
    lags: PositiveIntList
    rolling_windows: PositiveIntList
    rolling_std_window: PositiveStrictInt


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


def load_config(config_path): 
    if not config_path.exists():
        raise FileNotFoundError(f"Config path is not correct: {config_path}")
    with open(config_path, "r") as f: 
        config = yaml.safe_load(f)
    if config is None: 
        raise ValueError("Config file is empty!")
    if not isinstance(config, dict): 
        raise ValueError("Config should be dictionary!")
    return config