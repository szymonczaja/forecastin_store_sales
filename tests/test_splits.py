import pandas as pd
import pytest
from src.backtesting.backtesting import generate_time_splits, prepare_fold_data, split_fold_data, split_hpo_and_backtest_folds

T = pd.Timestamp
ES_DAYS = 2 


def test_generate_time_splits(sales):
    folds = generate_time_splits(sales, "2017-02-15", 2, 3)
    assert folds == [
        {"train_start": T("2017-01-01"), "train_end": T(f"2017-03-0{d - 1}"),
         "val_start": T(f"2017-03-0{d}"), "val_end": T(f"2017-03-0{d + 1}")} for d in (4, 6, 8)]


def test_generate_time_splits_all_folds(sales):
    folds = generate_time_splits(sales, "2017-02-15", 2, 11)
    assert folds[0]["val_start"] == T("2017-02-16") and folds[0]["train_end"] == T("2017-02-15")
    assert folds[-1]["val_end"] <= sales["date"].max()
    for prev, cur in zip(folds, folds[1:]):
        assert cur["train_end"] == prev["val_end"]
        assert cur["val_start"] == cur["train_end"] + pd.Timedelta(days=1)
        assert cur["val_end"] - cur["val_start"] == pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="only 11 could be generated"):
        generate_time_splits(sales, "2017-02-15", 2, 12)


@pytest.mark.parametrize("days, folds, msg", [(0, 1, "Validation days"), (1, 0, "n_folds")])
def test_generate_time_splits_invalid_args(sales, days, folds, msg):
    with pytest.raises(ValueError, match=msg):
        generate_time_splits(sales, "2017-02-15", days, folds)


def test_generate_time_splits_non_datetime(sales):
    with pytest.raises(TypeError):
        generate_time_splits(sales.assign(date=sales["date"].astype(str)), "2017-02-15", 2, 1)


def test_generate_time_splits_empty(sales):
    with pytest.raises(ValueError, match="empty"):
        generate_time_splits(sales.iloc[:0], "2017-02-15", 2, 1)


def test_prepare_fold_data(sales, external_data, feature_config):
    out = prepare_fold_data(sales, external_data, feature_config)
    assert len(out) == len(sales)
    assert out["family"].dtype == "category" and out["city"].dtype == "category"
    for col in ["transactions_lag_2", "oil_roll_mean_3", "is_holiday", "lag_3", "rolling_mean_3", "promotion_lag_2"]:
        assert col in out


def test_split_fold_data(sales, external_data, feature_config):
    fold = generate_time_splits(sales, "2017-02-15", 2, 1)[0]
    X_tr, y_tr, X_es, y_es, X_val, y_val = split_fold_data(sales, fold, external_data, feature_config, ES_DAYS)
    n_dates = lambda a, b: sales["date"].between(a, b).sum()
    es_start = fold["val_start"] - pd.Timedelta(days=ES_DAYS)
    one_day = pd.Timedelta(days=1) 
    assert len(X_tr) == len(y_tr) == n_dates(fold["train_start"], es_start - one_day)
    assert len(X_es) == len(y_es) == n_dates(es_start, fold["val_start"] - one_day)
    assert len(X_val) == len(y_val) == n_dates(fold["val_start"], fold["val_end"])
    assert not {"id", "sales", "date"} & set(X_tr.columns)
    assert list(X_tr.columns) == list(X_val.columns) == list(X_es.columns)


def test_split_fold_data_no_future_leakage(sales, external_data, feature_config):
    fold = generate_time_splits(sales, "2017-02-15", 2, 2)[0]
    base = split_fold_data(sales, fold, external_data, feature_config, ES_DAYS)
    future = sales.copy()
    future.loc[future["date"] > fold["val_end"], "sales"] = 1e9
    changed = split_fold_data(future, fold, external_data, feature_config, ES_DAYS)
    for a, b in zip(base, changed):
        pd.testing.assert_frame_equal(pd.DataFrame(a), pd.DataFrame(b))


def test_split_hpo_and_backtest_folds(sales, config): 
    bt = config["backtesting"]
    n_hpo, n_backtest = 2, 3 
    hpo_folds, backtest_folds = split_hpo_and_backtest_folds(sales, bt["initial_train_end"], bt["validation_days"], n_backtest, n_hpo) 
    assert len(hpo_folds) == n_hpo
    assert len(backtest_folds) == n_backtest 
    assert hpo_folds[-1]["val_end"] < backtest_folds[0]["val_start"]
    assert backtest_folds == generate_time_splits(
        sales, bt["initial_train_end"], bt["validation_days"], n_backtest
    )