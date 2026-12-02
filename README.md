# Store Sales Forecasting

Daily sales forecasting for 54 stores and 33 product families of the Favorita grocery chain (Ecuador), based on the Kaggle competition [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting). The model predicts sales 16 days ahead for every store/family pair.

The project covers the full path from raw CSV files to a served model: feature engineering, walk-forward backtesting, hyperparameter search, experiment tracking in MLflow and a FastAPI service packaged with Docker.

## How it works

```mermaid
flowchart LR
    raw[("data/raw<br/>train, test, stores,<br/>oil, transactions, holidays")] --> fe["Feature engineering<br/>calendar, lags, rolling stats,<br/>promotions, external data"]
    cfg["configs/config.yaml"] -.-> fe

    fe --> bt["backtest<br/>walk-forward folds"]
    fe --> tr["train<br/>single split"]
    fe --> hpo["hpo<br/>Optuna"]
    fe --> fc["forecast<br/>fit on full history"]

    bt -- "metrics, best_iteration<br/>per fold" --> ml[("MLflow")]
    tr --> ml
    hpo --> ml
    ml -- "median best_iteration<br/>from latest backtest" --> fc
    fc -- "model + predictions" --> ml

    ml -- "latest forecast model" --> api["FastAPI<br/>/health, /forecast"]
```

A few decisions worth knowing about:

- All lag and rolling features are shifted by at least the forecast horizon (16 days), so a prediction for any day in the horizon only uses data that would be available at forecast time.
- In backtesting, features are recomputed for every fold using only data up to the end of that fold's validation window.
- The model is trained on `log1p(sales)` because the competition metric is RMSLE. Predictions are transformed back and clipped at zero.
- The final model is trained on train + validation data without early stopping. The number of trees is the median `best_iteration` across backtest folds.
- Every MLflow run is tagged with the git commit and whether the working tree had uncommitted changes.

## Project structure

```
configs/config.yaml        all paths, features, model params, backtest and HPO settings
src/main.py                CLI entry point (train / backtest / hpo / forecast)
src/preprocessing/         feature engineering and external data (oil, holidays, ...)
src/backtesting/           walk-forward splits and fold evaluation
src/tracking/              MLflow logging and selection of runs
src/serving/api.py         FastAPI app
src/train.py               LightGBM wrapper
src/forecast.py            final fit and test set predictions
src/optimization.py        Optuna objective
notebooks/                 initial EDA and simple baselines
tests/                     pytest suite
```

## Running locally

Requires Python 3.11 or newer.

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get the data

Download the competition files from Kaggle and put them in `data/raw/`:

```bash
kaggle competitions download -c store-sales-time-series-forecasting -p data/raw
unzip data/raw/store-sales-time-series-forecasting.zip -d data/raw
```

Expected files: `train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `transactions.csv`, `holidays_events.csv`.

### 3. Run the pipeline

The modes are run through `src.main`. Results go to a local MLflow database (`mlflow.db`).

```bash
# walk-forward backtest, needed before forecast
python -m src.main --config configs/config.yaml --mode backtest

# final model trained on the full history, predictions saved to outputs/
python -m src.main --config configs/config.yaml --mode forecast
```

Other modes:

```bash
# single train/validation split
python -m src.main --config configs/config.yaml --mode train

# hyperparameter search with Optuna
python -m src.main --config configs/config.yaml --mode hpo
```

`make train` runs the default training mode.

To browse the runs:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 4. Start the API

The API loads the model from the most recent `forecast` run in MLflow, so step 3 has to be done first.

```bash
uvicorn src.serving.api:app --port 8000
```

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/forecast
```

`/forecast` returns predictions for every row of `test.csv` as a list of `{"id", "predicted_sales"}`.

## Running with Docker

The image includes the data, the MLflow database and the `mlruns` directory, so the forecast run has to exist before building. The Dockerfile expects the database under the name `mlflow.docker.db`.

```bash
docker build -t store-sales-forecasting .
docker run -p 8000:8000 store-sales-forecasting
```

## Tests

```bash
pip install pytest
pytest
```

The tests run on small synthetic data and do not need the Kaggle files.
