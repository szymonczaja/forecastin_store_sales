from unittest.mock import MagicMock, call
import numpy as np
import pandas as pd
import pytest
from src.tracking import experiment_selector as es, mlflow_tracker as mt


@pytest.fixture
def mlf(monkeypatch):
    m = MagicMock()
    monkeypatch.setattr(mt, "mlflow", m)
    return m


def test_serialize_config_params():
    assert mt._serialize_config_params({"a": [1, 2], "b": 3, "c": "x"}, "p") == {"p.a": "[1, 2]", "p.b": 3, "p.c": "x"}


def test_setup_tracking(mlf):
    mt.setup_tracking({"tracking_uri": "u", "experiment_name": "e"})
    mlf.set_tracking_uri.assert_called_once_with("u")
    mlf.set_experiment.assert_called_once_with("e")


def test_log_run_metadata(mlf):
    mt.log_run_metadata("abc", True, "lgbm", "train")
    assert mlf.set_tag.call_args_list == [call("git_commit", "abc"), call("git_dirty", "true"),
                                          call("model_name", "lgbm"), call("run_type", "train")]


def test_log_training_results(mlf):
    mt.log_training_results({"lr": 0.1}, {"lags": [1]}, {"es": 5}, {"rmsle": 1, "mae": 2, "best_iteration": 3})
    assert mlf.log_metric.call_args_list == [call("RMSLE", 1), call("MAE", 2), call("best_iteration", 3)]
    assert mlf.log_params.call_args_list == [call({"model.lr": 0.1}), call({"features.lags": "[1]"}),
                                             call({"training.es": 5})]


def test_log_model_artifact(mlf):
    model, config = object(), {"a": 1}
    mt.log_model_artifact(model, config)
    mlf.lightgbm.log_model.assert_called_once_with(model, name="lightgbm-model")
    mlf.log_dict.assert_called_once_with(config, "config.json")


def test_log_backtesting_results(mlf, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = pd.DataFrame({"rmsle": [1.0, 3.0], "mae": [2.0, 4.0], "best_iteration": [10, 20]})
    summary = df[["rmsle", "mae"]].describe()
    mt.log_backtesting_results({"m": 1}, {"f": [1]}, {"t": 1}, {"b": 1}, df, summary)
    assert mlf.log_params.call_args_list == [call({"model.m": 1}), call({"features.f": "[1]"}),
                                             call({"training.t": 1}), call({"backtesting.b": 1})]
    metrics = {c.args[0]: c.args[1] for c in mlf.log_metric.call_args_list}
    assert metrics == {"mean_rmsle": 2.0, "mean_mae": 3.0, "std_rmsle": pytest.approx(np.sqrt(2)),
                       "std_mae": pytest.approx(np.sqrt(2)), "fold_1_rmsle": 1.0, "fold_1_mae": 2.0,
                       "fold_1_best_iteration": 10, "fold_2_rmsle": 3.0, "fold_2_mae": 4.0, "fold_2_best_iteration": 20}
    mlf.log_dict.assert_called_once_with(summary.to_dict(), "backtesting_summary.json")
    pd.testing.assert_frame_equal(pd.read_csv("backtesting_results.csv"), df)
    mlf.log_artifact.assert_called_once_with("backtesting_results.csv")


def test_mlflow_run(mlf):
    config = {"tracking": {"tracking_uri": "u", "experiment_name": "e"}}
    f = mt.mlflow_run(lambda config, x: x * 2)
    assert f(config, 2) == 4 and f(config=config, x=3) == 6
    mlf.set_tracking_uri.assert_called_with("u")
    assert mlf.start_run.call_count == 2
    with pytest.raises(ValueError):
        f(x=1)


def test_mlflow_run_keeps_name():
    def my_func(config): ...
    assert mt.mlflow_run(my_func).__name__ == "my_func"


def test_log_hpo_trial(mlf):
    trial = MagicMock(number=3, params={"a": 1}, user_attrs={"mean_rmsle": 0.1, "mean_best_iteration": 7})
    mt.log_hpo_trial(None, trial)
    mlf.start_run.assert_called_once_with(run_name="trial_3", nested=True)
    mlf.log_params.assert_called_once_with({"a": 1})
    assert mlf.log_metric.call_args_list == [call("mean_rmsle", 0.1), call("mean_best_iteration", 7)]


@pytest.fixture
def es_mlf(monkeypatch):
    m = MagicMock()
    monkeypatch.setattr(es, "mlflow", m)
    return m


def test_selector_init(es_mlf):
    s = es.ExperimentSelector("u", "e", "lgbm", run_type="backtest")
    es_mlf.set_tracking_uri.assert_called_once_with("u")
    assert (s.experiment_name, s.model_name, s.run_type) == ("e", "lgbm", "backtest")


def test_selector_experiment_not_found(es_mlf):
    es_mlf.get_experiment_by_name.return_value = None
    with pytest.raises(ValueError, match="not found"):
        es.ExperimentSelector("u", "e", "m", run_type="backtest").get_best_iteration()


def test_selector_run_not_found(es_mlf):
    es_mlf.search_runs.return_value = pd.DataFrame()
    with pytest.raises(ValueError, match="Run not found"):
        es.ExperimentSelector("u", "e", "m", run_type="backtest").get_best_iteration()


def test_selector_search_args(es_mlf):
    es_mlf.get_experiment_by_name.return_value = MagicMock(experiment_id="7")
    es_mlf.search_runs.return_value = pd.DataFrame([{"metrics.fold_1_best_iteration": 5.0}])
    es.ExperimentSelector("u", "e", "m", run_type="backtest").get_best_iteration()
    es_mlf.search_runs.assert_called_once_with(
        experiment_ids=["7"], filter_string="tags.run_type = 'backtest' AND tags.model_name = 'm'",
        order_by=["attributes.start_time DESC"], max_results=1)


@pytest.mark.parametrize("row, expected", [
    ({"metrics.fold_1_best_iteration": 10.0, "metrics.fold_2_best_iteration": 30.0,
      "metrics.fold_3_best_iteration": 21.0}, 21),
    ({"metrics.fold_1_best_iteration": 10.0, "metrics.fold_2_best_iteration": 15.0}, 12),
    ({"metrics.fold_1_best_iteration": 10.0, "metrics.fold_2_best_iteration": np.nan,
      "metrics.fold_3_best_iteration": 0.0, "metrics.fold_1_mae": 999.0, "metrics.best_iteration": 999.0}, 10)])
def test_get_best_iteration(es_mlf, row, expected):
    es_mlf.search_runs.return_value = pd.DataFrame([row])
    result = es.ExperimentSelector("u", "e", "m", run_type="backtest").get_best_iteration()
    assert result == expected and isinstance(result, int)


def test_get_best_iteration_no_data(es_mlf):
    es_mlf.search_runs.return_value = pd.DataFrame([{"metrics.fold_1_best_iteration": np.nan, "metrics.mae": 1.0}])
    with pytest.raises(ValueError, match="Data not found"):
        es.ExperimentSelector("u", "e", "m", run_type="backtest").get_best_iteration()


def test_hpo_run_type_get_best_iteration(es_mlf): 
    with pytest.raises(ValueError, match="get_best_iteration only for backtest"):
        es.ExperimentSelector("u", "e", "m", run_type="hpo").get_best_iteration()


def test_not_valid_run_type(es_mlf): 
    with pytest.raises(ValueError, match="not valid run_type"):
        es.ExperimentSelector("u", "e", "m", run_type="train")


def test_get_best_params(es_mlf):
    es_mlf.search_runs.return_value = pd.DataFrame([{"run_id":"r1"}])
    es_mlf.artifacts.load_dict.return_value = {"num_leaves": 40}
    result = es.ExperimentSelector("u", "e", "m", run_type="hpo").get_best_params()
    assert result == {"num_leaves": 40} 
    es_mlf.artifacts.load_dict.assert_called_once_with("runs:/r1/best_params.json")