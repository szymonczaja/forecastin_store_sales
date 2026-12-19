from unittest.mock import MagicMock
import numpy as np
import pytest
from src.evaluate import calc_mae, calc_rmsle
from src.optimization import objective
from src.train import ModelTrainer
from src.backtesting.backtesting import generate_time_splits

PARAMS = {"n_estimators": 200, "learning_rate": 0.1, "verbose": -1, "min_child_samples": 5}


def test_metrics():
    assert calc_mae([1, 2, 3], [2, 2, 5]) == pytest.approx(1.0)
    assert calc_rmsle([0, np.e - 1], [0, np.e - 1]) == 0
    assert calc_rmsle([0], [np.e - 1]) == pytest.approx(1.0)


def test_init_copies_params():
    params = dict(PARAMS)
    t = ModelTrainer(params, 5, "rmse")
    params["n_estimators"] = 1
    assert t.model_params["n_estimators"] == 200 and t.model is None
    assert t.early_stopping_rounds == 5 and t.eval_metric == "rmse"


def test_transform_targets():
    np.testing.assert_allclose(ModelTrainer._transform_targets(np.array([0, np.e - 1])), [0, 1])
    a, b = ModelTrainer._transform_targets(np.array([0.0]), np.array([np.e - 1]))
    np.testing.assert_allclose([a[0], b[0]], [0, 1])


def test_not_fitted():
    t = ModelTrainer(PARAMS, 5, "rmse")
    with pytest.raises(RuntimeError):
        t.best_iteration
    with pytest.raises(RuntimeError):
        t.predict(np.zeros((1, 2)))


def test_fit_predict(xy):
    X_tr, y_tr, X_val, y_val = xy
    t = ModelTrainer(PARAMS, 5, "rmse")
    assert t.fit(X_tr, y_tr, X_val, y_val) is t
    assert 0 < t.best_iteration <= 200
    pred = t.predict(X_val)
    assert isinstance(pred, np.ndarray) and pred.shape == (len(X_val),) and (pred >= 0).all()
    assert calc_mae(y_val, pred) < calc_mae(y_val, np.full(len(y_val), y_tr.mean()))


def test_predict_inverse_transform_and_clip():
    t = ModelTrainer(PARAMS, 5, "rmse")
    t.model = MagicMock(predict=lambda X: np.array([-5.0, 0.0, 1.0]))
    np.testing.assert_allclose(t.predict(None), [0, 0, np.e - 1])


def test_final_fit(xy):
    X_tr, y_tr, X_val, _ = xy
    t = ModelTrainer(PARAMS, 5, "rmse")
    assert t.final_fit(X_tr, y_tr, 7) is t
    assert t.model.n_estimators == 7 and t.model_params["n_estimators"] == 200
    assert t.predict(X_val).shape == (len(X_val),)


@pytest.mark.parametrize("n", [None, 0, -1])
def test_final_fit_invalid(xy, n):
    with pytest.raises(ValueError):
        ModelTrainer(PARAMS, 5, "rmse").final_fit(xy[0], xy[1], n)


def test_objective(sales, external_data, feature_config):
    trial = MagicMock()
    trial.suggest_float.side_effect = lambda name, low, high, log=False: low
    trial.suggest_int.side_effect = lambda name, low, high: low
    params = dict(PARAMS)
    folds = generate_time_splits(sales, "2017-02-15", 2, 2)
    result = objective(
        trial, 
        df=sales, 
        folds=folds, 
        params_config=params, 
        early_stopping_rounds=5, 
        early_stopping_days=2, 
        eval_metric="rmse",  #RMSE on log1p(target) = RMSLE
        feature_config=feature_config, 
        external_data=external_data
    )
    assert isinstance(result, float) and result >= 0
    assert params == PARAMS
    assert {c.args[0] for c in trial.suggest_float.call_args_list} == {
        "learning_rate", "colsample_bytree"}
    assert {c.args[0] for c in trial.suggest_int.call_args_list} == {"num_leaves", "min_child_samples"}
    attrs = dict(c.args for c in trial.set_user_attr.call_args_list)
    assert set(attrs) == {"mean_rmsle", "mean_best_iteration"} and attrs["mean_best_iteration"] > 0
    assert attrs["mean_rmsle"] == result
