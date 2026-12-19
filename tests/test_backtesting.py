import pandas as pd
import pytest
from src.backtesting.backtesting import Backtester, aggregate_results, generate_time_splits

PARAMS = {"n_estimators": 20, "verbose": -1, "min_child_samples": 2}
ES_DAYS = 2


@pytest.fixture
def backtester(feature_config, external_data):
    return Backtester(PARAMS, 5, ES_DAYS, "rmse", feature_config, external_data)


def test_init_copies(feature_config, external_data):
    params = dict(PARAMS)
    b = Backtester(params, 5, ES_DAYS, "rmse", feature_config, external_data)
    params["x"], feature_config["horizon"] = 1, 99
    assert "x" not in b.model_params and b.feature_config["horizon"] == 2
    assert b.early_stopping_rounds == 5 and b.eval_metric == "rmse" and b.external_data is external_data and b.early_stopping_days == ES_DAYS


def test_run(backtester, sales):
    folds = generate_time_splits(sales, "2017-02-15", 2, 2)
    results = backtester.run(sales, folds)
    assert len(results) == 2
    for fold, res in zip(folds, results):
        assert {k: res[k] for k in fold} == fold
        assert res["rmsle"] >= 0 and res["mae"] >= 0 and res["best_iteration"] > 0


def test_run_no_folds(backtester, sales):
    assert backtester.run(sales, []) == []


def test_aggregate_results():
    results = [{"rmsle": 1.0, "mae": 2.0, "best_iteration": 3}, {"rmsle": 3.0, "mae": 4.0, "best_iteration": 5}]
    df, summary = aggregate_results(results)
    pd.testing.assert_frame_equal(df, pd.DataFrame(results))
    assert list(summary.columns) == ["rmsle", "mae"]
    assert summary.loc["mean", "rmsle"] == 2.0 and summary.loc["count", "mae"] == 2


def test_aggregate_results_empty():
    with pytest.raises(ValueError):
        aggregate_results([])
