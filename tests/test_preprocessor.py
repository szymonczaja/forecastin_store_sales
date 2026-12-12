import pandas as pd
import pytest
from src.preprocessing import preprocessing as pp


def test_preprocessor(sales, feature_config):
    out = pp.preprocessor(sales.sample(frac=1, random_state=0), feature_config)
    assert len(out) == len(sales)
    assert out[["store_nbr", "family", "date"]].equals(
        sales.sort_values(["store_nbr", "family", "date"])[["store_nbr", "family", "date"]])
    for col in ["year", "is_payday", "lag_2", "lag_3", "rolling_mean_3", "rolling_std_3",
                "sales_trend_28_84", "is_promotion", "promotion_lag_2", "promotion_rolling_mean_28"]:
        assert col in out


def test_combine_train_test(train_test):
    train, test = train_test
    out = pp.combine_train_test(train, test)
    assert len(out) == len(train) + len(test)
    assert out["is_test"].tolist() == [0] * len(train) + [1] * len(test)
    assert out.index.equals(pd.RangeIndex(len(out)))
    assert out["sales"].iloc[len(train):].isna().all()
    assert "is_test" not in train


def test_split_data(train_test):
    df = pp.combine_train_test(*train_test)
    X_tr, y_tr, X_val, y_val, X_te, ids = pp.split_data(df, "2017-03-01")
    known = df[df["is_test"] == 0]
    assert len(X_tr) == (known["date"] < "2017-03-01").sum() == len(y_tr)
    assert len(X_val) == (known["date"] >= "2017-03-01").sum() == len(y_val)
    assert len(X_te) == len(ids) == (df["is_test"] == 1).sum()
    for X in (X_tr, X_val, X_te):
        assert not {"id", "date", "sales", "is_test"} & set(X.columns)
    assert ids.tolist() == train_test[1]["id"].tolist()
    assert y_val.tolist() == known.loc[known["date"] >= "2017-03-01", "sales"].tolist()


def test_load_raw_data(tmp_path, train_test):
    train, test = train_test
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    only_train = pp.load_raw_data(tmp_path / "train.csv")
    assert isinstance(only_train, pd.DataFrame) and pd.api.types.is_datetime64_any_dtype(only_train["date"])
    tr, te = pp.load_raw_data(tmp_path / "train.csv", tmp_path / "test.csv")
    assert len(tr) == len(train) and len(te) == len(test)
    assert pd.api.types.is_datetime64_any_dtype(te["date"])


def test_prepare_and_split_data(train_test, config, data_dir):
    config["data"]["data_dir"] = data_dir
    X_tr, y_tr, X_val, y_val, X_te, ids = pp.prepare_and_split_data(*train_test, config)
    assert len(X_te) == len(train_test[1]) and sorted(ids) == sorted(train_test[1]["id"])
    assert len(X_tr) + len(X_val) == len(train_test[0])
    assert list(X_tr.columns) == list(X_val.columns) == list(X_te.columns)
    assert X_tr["family"].dtype == "category" and X_tr["city"].dtype == "category"
    for col in ["transactions_lag_2", "oil_lag_2", "is_holiday", "lag_2", "rolling_mean_3", "year"]:
        assert col in X_tr
    assert y_tr.notna().all() and y_val.notna().all()


def test_lag_364_is_364_days_back_when_dates_are_missing(feature_config):
    config = {**feature_config, "lags": [16, 364], "horizon": 16}
    dates = pd.date_range("2015-12-01", "2017-02-28")
    is_christmas = ((dates.month == 12) & (dates.day == 25))
    dates = dates[~is_christmas]
    df = pd.DataFrame({
        "id": range(len(dates)), 
        "date": dates, 
        "store_nbr": 1, 
        "family": "A", 
        "onpromotion": 0, 
    })
    df["sales"] = (df["date"] - pd.Timestamp("2015-01-01")).dt.days.astype(float)
    out = pp.preprocessor(df, config) 
    rows = out.dropna(subset=["lag_364"])
    diff = rows["sales"] - rows['lag_364']  
    lag_date = rows["date"] - pd.Timedelta(days=364)
    lag_on_christmas = (lag_date.dt.month == 12) & (lag_date.dt.day == 25)
    assert lag_on_christmas.any() 
    assert (diff[~lag_on_christmas] == 364).all(), diff.value_counts().to_dict()
    assert (rows.loc[lag_on_christmas, "lag_364"] == 0).all()
    assert (out[df.columns].dtypes == df.dtypes).all()