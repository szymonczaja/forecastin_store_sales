import sys
from unittest.mock import MagicMock
import pandas as pd
import pytest
from src import main
from src.tracking import mlflow_tracker
from src.backtesting.backtesting import generate_time_splits


@pytest.fixture
def mocks(monkeypatch):
    m = MagicMock()
    for name in ["mlflow", "log_run_metadata", "log_training_results", "log_model_artifact",
                 "log_backtesting_results"]:
        monkeypatch.setattr(main, name, getattr(m, name))
    monkeypatch.setattr(mlflow_tracker, "mlflow", m.tracker_mlflow)
    return m


def test_get_git_info(monkeypatch):
    run = MagicMock(side_effect=[MagicMock(stdout="abc\n"), MagicMock(stdout=" M x.py\n")])
    monkeypatch.setattr(main.subprocess, "run", run)
    assert main.get_git_info() == ("abc", True)
    assert run.call_args_list[0].args[0] == ["git", "rev-parse", "HEAD"]
    assert run.call_args_list[1].args[0] == ["git", "status", "--porcelain"]
    assert run.call_args.kwargs["cwd"] == main.PROJECT_ROOT
    run.side_effect = [MagicMock(stdout="abc"), MagicMock(stdout="")]
    assert main.get_git_info() == ("abc", False)


def test_run_training(mocks, config, xy):
    metrics = main.run_training(config, "c", False, *xy)
    assert set(metrics) == {"rmsle", "mae", "best_iteration"} and metrics["best_iteration"] > 0
    mocks.log_run_metadata.assert_called_once_with("c", False, "lightgbm", run_type="train")
    mocks.log_training_results.assert_called_once_with(config["model"]["params"], config["features"],
                                                       config["training"], metrics)
    assert mocks.log_model_artifact.call_args.args[1] is config
    mocks.tracker_mlflow.start_run.assert_called_once()


@pytest.fixture
def selector(monkeypatch):
    cls = MagicMock() 
    cls.return_value.get_best_params.return_value = {"num_leaves": 7}
    monkeypatch.setattr(main, "ExperimentSelector", cls)
    return cls 


def test_run_forecast(mocks, config, xy, monkeypatch, tmp_path, selector):
    config["forecast"]["output_path"] = str(tmp_path / "out.csv")
    forecaster = MagicMock()
    forecaster.save_predictions.return_value = "df"
    cls = MagicMock(return_value=forecaster)
    monkeypatch.setattr(main, "Forecast", cls)
    X_tr, y_tr, X_val, y_val = xy
    expected_params = {**config["model"]["params"], "num_leaves": 7}
    assert main.run_forecast(config, "c", True, X_tr, y_tr, X_val, y_val, X_val, [1]) == "df"
    cls.assert_called_once_with(config, expected_params, X_tr, y_tr, X_val, y_val, X_val, [1])
    forecaster.fit.assert_called_once()
    forecaster.predict.assert_called_once()
    forecaster.save_predictions.assert_called_once_with(config["forecast"]["output_path"])
    mocks.mlflow.log_artifact.assert_called_once_with(config["forecast"]["output_path"], artifact_path="forecast_predictions")
    mocks.log_model_artifact.assert_called_once_with(forecaster.trainer.model, config)
    mocks.log_run_metadata.assert_called_once_with("c", True, "lightgbm", run_type="forecast")


def test_run_backtest(mocks, config, sales, data_dir, selector):
    config["data"]["data_dir"] = data_dir
    folds = generate_time_splits(sales, config["backtesting"]["initial_train_end"], config["backtesting"]["validation_days"], n_folds=2)
    results_df, summary = main.run_backtest(config, "c", False, sales, folds)
    expected_params = {**config["model"]["params"], "num_leaves" : 7}
    assert len(results_df) == 2 and list(summary.columns) == ["rmsle", "mae"]
    mocks.log_run_metadata.assert_called_once_with("c", False, "lightgbm", run_type="backtest")
    args = mocks.log_backtesting_results.call_args.args
    assert args[:4] == (expected_params, config["features"], config["training"], config["backtesting"])
    assert args[4] is results_df and args[5] is summary


def test_run_hpo(mocks, config, sales, data_dir, monkeypatch):
    log_trial = MagicMock()
    monkeypatch.setattr(main, "log_hpo_trial", log_trial)
    config["data"]["data_dir"] = data_dir
    config["hpo"]["n_trials"] = 2
    folds = generate_time_splits(sales, config["backtesting"]["initial_train_end"], config["backtesting"]["validation_days"], n_folds=2)
    result = main.run_hpo(config, "c", False, sales, folds)
    assert result["n_trials"] == 2 and result["best_rmsle"] >= 0
    assert set(result["best_params"]) == {"learning_rate", "num_leaves", "min_child_samples", "colsample_bytree"}
    assert log_trial.call_count == 2
    mocks.mlflow.set_tracking_uri.assert_called_once_with("sqlite:///x.db")
    mocks.mlflow.set_experiment.assert_called_once_with("exp")
    mocks.mlflow.start_run.assert_called_once_with(run_name="hpo")
    mocks.mlflow.log_metric.assert_called_once_with("best_rmsle", result["best_rmsle"])
    mocks.mlflow.log_dict.assert_called_once_with(result["best_params"], "best_params.json")
    mocks.log_run_metadata.assert_called_once_with("c", False, "lightgbm", run_type="hpo")


@pytest.fixture
def main_mocks(monkeypatch, config):
    m = MagicMock()
    m.prepare_and_split_data.return_value = tuple(range(6))
    m.split_hpo_and_backtest_folds.return_value = (["h"], ["b"])
    m.load_raw_data.side_effect = lambda train, test=None: ("tr", "te") if test else "tr"
    m.get_git_info.return_value = ("c", False)
    m.load_config.return_value = config
    m.validate_config.return_value = config
    for name in ["load_config", "validate_config", "get_git_info", "load_raw_data", "prepare_and_split_data",
                 "run_training", "run_hpo", "run_forecast", "run_backtest", "split_hpo_and_backtest_folds"]:
        monkeypatch.setattr(main, name, getattr(m, name))
    return m


@pytest.mark.parametrize("mode, func, args", [
    ("train", "run_training", (0, 1, 2, 3)), ("hpo", "run_hpo", ("tr", ["h"])),
    ("forecast", "run_forecast", (0, 1, 2, 3, 4, 5)), ("backtest", "run_backtest", ("tr", ["b"]))])
def test_main_modes(main_mocks, monkeypatch, config, mode, func, args):
    monkeypatch.setattr(sys, "argv", ["main", "--config", "c.yaml", "--mode", mode])
    main.main()
    main_mocks.validate_config.assert_called_once_with(config)
    getattr(main_mocks, func).assert_called_once_with(config, "c", False, *args)
    others = {"run_training", "run_hpo", "run_forecast", "run_backtest"} - {func}
    assert all(not getattr(main_mocks, o).called for o in others)
    train_path = main.PROJECT_ROOT / "train.csv"
    if mode in ["hpo", "backtest"]:
        main_mocks.load_raw_data.assert_called_once_with(train_path)
        main_mocks.prepare_and_split_data.assert_not_called()
    else:
        main_mocks.load_raw_data.assert_called_once_with(train_path, main.PROJECT_ROOT / "test.csv")
        main_mocks.prepare_and_split_data.assert_called_once_with("tr", "te", config)


def test_main_default_mode_is_train(main_mocks, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main", "--config", "c.yaml"])
    main.main()
    main_mocks.run_training.assert_called_once()
    assert str(main_mocks.load_config.call_args.args[0]) == "c.yaml"


@pytest.mark.parametrize("argv", [["main"], ["main", "--config", "c", "--mode", "bad"]])
def test_main_invalid_args(main_mocks, monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        main.main()