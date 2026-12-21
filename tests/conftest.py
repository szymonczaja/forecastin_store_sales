import copy
import numpy as np
import pandas as pd
import pytest

FEATURES = {"group_columns": ["store_nbr", "family"], "horizon": 2, "lags": [2, 3],
            "rolling_windows": [3], "rolling_std_window": 3}

CONFIG = {
    "project": {"name": "test", "random_state": 42},
    "data": {"train_path": "train.csv", "test_path": "test.csv", "data_dir": "data", "validation_start": "2017-03-01"},
    "features": FEATURES,
    "model": {"name": "lightgbm", "params": {"n_estimators": 20, "verbose": -1, "min_child_samples": 2}},
    "training": {"early_stopping_rounds": 5, "eval_metric": "rmse", "early_stopping_days":2},
    "tracking": {"experiment_name": "exp", "tracking_uri": "sqlite:///x.db", "log_model": True},
    "backtesting": {"initial_train_end": "2017-02-15", "validation_days": 2, "n_folds": 2},
    "hpo": {"n_trials": 1, "direction": "minimize", "metric": "mae", "n_folds":2},
    "forecast": {"output_path": "out.csv"},
}


@pytest.fixture
def config():
    return copy.deepcopy(CONFIG)


@pytest.fixture
def feature_config():
    return copy.deepcopy(FEATURES)


def make_sales(start="2017-01-01", end="2017-03-10", seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    idx = pd.MultiIndex.from_product([dates, [1, 2], ["A", "B"]], names=["date", "store_nbr", "family"])
    df = idx.to_frame(index=False)
    df["sales"] = rng.integers(0, 50, len(df)).astype(float)
    df["onpromotion"] = rng.integers(0, 3, len(df))
    df.insert(0, "id", range(len(df)))
    return df


@pytest.fixture
def sales():
    return make_sales()


@pytest.fixture
def train_test():
    df = make_sales(end="2017-03-12")
    test = df[df["date"] > "2017-03-10"].drop(columns="sales")
    return df[df["date"] <= "2017-03-10"].reset_index(drop=True), test.reset_index(drop=True)


@pytest.fixture
def stores():
    return pd.DataFrame({"store_nbr": [1, 2], "city": ["Quito", "Cuenca"], "state": ["Pichincha", "Azuay"],
                         "type": ["A", "B"], "cluster": [1, 2]})


@pytest.fixture
def transactions():
    dates = pd.date_range("2016-12-01", "2017-03-12", freq="D")
    df = pd.DataFrame({"date": np.repeat(dates, 2), "store_nbr": [1, 2] * len(dates)})
    df["transactions"] = np.arange(len(df), dtype=float)
    return df


@pytest.fixture
def oil():
    return pd.DataFrame({"date": pd.date_range("2016-12-01", "2017-03-05", freq="D"),
                         "dcoilwtico": np.r_[np.nan, np.arange(1.0, 95.0)]})


@pytest.fixture
def holidays():
    return pd.DataFrame({
        "date": pd.to_datetime(["2017-01-01", "2017-01-02", "2017-01-03", "2017-01-04", "2017-01-01"]),
        "type": ["Holiday", "Holiday", "Holiday", "Holiday", "Event"],
        "locale": ["National", "Regional", "Local", "National", "Local"],
        "locale_name": ["Ecuador", "Pichincha", "Cuenca", "Ecuador", "Quito"],
        "description": ["a", "b", "c", "d", "e"],
        "transferred": [False, False, False, True, False],
    })


@pytest.fixture
def external_data(stores, transactions, oil, holidays):
    return {"stores": stores, "transactions": transactions, "oil": oil, "holidays": holidays}


@pytest.fixture
def data_dir(tmp_path, external_data):
    external_data["stores"].to_csv(tmp_path / "stores.csv", index=False)
    external_data["transactions"].to_csv(tmp_path / "transactions.csv", index=False)
    external_data["oil"].to_csv(tmp_path / "oil.csv", index=False)
    external_data["holidays"].to_csv(tmp_path / "holidays_events.csv", index=False)
    return tmp_path


@pytest.fixture
def xy():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    y = pd.Series(np.exp(X["a"] + 1))
    return X[:150], y[:150], X[150:].reset_index(drop=True), y[150:].reset_index(drop=True)
