from unittest.mock import MagicMock
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from src.serving import api


@pytest.fixture
def mlf(monkeypatch):
    m = MagicMock()
    monkeypatch.setattr(api, "mlflow", m)
    return m


def test_config_paths_absolute():
    for key in ["train_path", "test_path", "data_dir"]:
        assert api.CONFIG["data"][key].is_absolute()


def test_get_latest_forecast_run(mlf):
    mlf.get_experiment_by_name.return_value = MagicMock(experiment_id="1")
    mlf.search_runs.return_value = pd.DataFrame({"run_id": ["a", "b"]})
    assert api.get_latest_forecast_run()["run_id"] == "a"
    mlf.set_tracking_uri.assert_called_once_with(api.CONFIG["tracking"]["tracking_uri"])
    mlf.get_experiment_by_name.assert_called_once_with(api.CONFIG["tracking"]["experiment_name"])
    kw = mlf.search_runs.call_args.kwargs
    assert kw["experiment_ids"] == ["1"] and kw["max_results"] == 1 and kw["order_by"] == ["start_time DESC"]
    assert kw["filter_string"] == f"tags.run_type = 'forecast' AND tags.model_name = '{api.CONFIG['model']['name']}'"


def test_get_latest_forecast_run_no_experiment(mlf):
    mlf.get_experiment_by_name.return_value = None
    with pytest.raises(RuntimeError, match="experiment not found"):
        api.get_latest_forecast_run()


def test_get_latest_forecast_run_no_runs(mlf):
    mlf.search_runs.return_value = pd.DataFrame()
    with pytest.raises(RuntimeError, match="No forecast run"):
        api.get_latest_forecast_run()


def test_load_model(mlf, monkeypatch):
    monkeypatch.setattr(api, "get_latest_forecast_run", lambda: {"run_id": "xyz"})
    assert api.load_model() is mlf.lightgbm.load_model.return_value
    mlf.lightgbm.load_model.assert_called_once_with("runs:/xyz/lightgbm-model")


@pytest.fixture
def client(monkeypatch):
    model = MagicMock(predict=MagicMock(return_value=np.array([0.0, 1.0, -3.0])))
    monkeypatch.setattr(api, "load_model", lambda: model)
    monkeypatch.setattr(api, "load_raw_data", MagicMock(return_value=("tr", "te")))
    monkeypatch.setattr(api, "prepare_and_split_data", MagicMock(return_value=(0, 0, 0, 0, "X", pd.Series([7, 8, 9]))))
    with TestClient(api.app) as c:
        yield c, model


def test_lifespan_loads_model(client):
    c, model = client
    assert c.app.state.model is model


def test_health(client):
    assert client[0].get("/health").json() == {"status": "ok"}


def test_forecast(client):
    c, model = client
    r = c.post("/forecast")
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert [p["id"] for p in preds] == [7, 8, 9]
    np.testing.assert_allclose([p["predicted_sales"] for p in preds], [0, np.e - 1, 0])
    model.predict.assert_called_once_with("X")
    api.load_raw_data.assert_called_once_with(api.CONFIG["data"]["train_path"], api.CONFIG["data"]["test_path"])
    api.prepare_and_split_data.assert_called_once_with("tr", "te", api.CONFIG)
