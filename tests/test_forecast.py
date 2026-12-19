from unittest.mock import MagicMock
import numpy as np
import pandas as pd
import pytest
from src import forecast as fc


@pytest.fixture
def selector(monkeypatch):
    cls = MagicMock()
    cls.return_value.get_best_iteration.return_value = 10
    monkeypatch.setattr(fc, "ExperimentSelector", cls)
    return cls


@pytest.fixture
def forecaster(selector, config, xy):
    X_tr, y_tr, X_val, y_val = xy
    return fc.Forecast(config, config["model"]["params"], X_tr, y_tr, X_val, y_val, X_val.head(5), pd.Series(range(100, 105)))


def test_init(forecaster, selector, xy, config):
    assert len(forecaster.X_train_full) == len(forecaster.y_train_full) == 200
    assert forecaster.X_train_full.index.equals(pd.RangeIndex(200))
    assert forecaster.trainer is None and forecaster.predictions is None
    selector.assert_called_once_with(
        tracking_uri=config["tracking"]["tracking_uri"], 
        experiment_name=config["tracking"]["experiment_name"], 
        model_name=config["model"]["name"], 
        run_type="backtest"
    )
    assert forecaster.config is not config


def test_fit_predict_save(forecaster, tmp_path):
    with pytest.raises(RuntimeError):
        forecaster.predict()
    with pytest.raises(RuntimeError):
        forecaster.save_predictions(tmp_path / "x.csv")
    assert forecaster.fit() is forecaster
    assert forecaster.trainer.model.n_estimators == 10
    assert forecaster.trainer.early_stopping_rounds == 5 and forecaster.trainer.eval_metric == "rmse"
    pred = forecaster.predict()
    assert pred is forecaster.predictions and pred.shape == (5,) and (pred >= 0).all()
    out = tmp_path / "sub" / "pred.csv"
    df = forecaster.save_predictions(out)
    assert df["id"].tolist() == list(range(100, 105))
    np.testing.assert_allclose(df["predicted_sales"], pred)
    pd.testing.assert_frame_equal(pd.read_csv(out), df)


def test_predict_trainer_without_model(forecaster):
    forecaster._initialize_trainer()
    with pytest.raises(RuntimeError):
        forecaster.predict()


def test_save_predictions_length_mismatch(forecaster, tmp_path):
    forecaster.predictions = np.zeros(3)
    with pytest.raises(ValueError, match="does not match"):
        forecaster.save_predictions(tmp_path / "x.csv")
