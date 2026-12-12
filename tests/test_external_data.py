import numpy as np
import pandas as pd
import pytest
from src.preprocessing.external_data import (
    add_holidays_features, add_oil_features, add_transactions_features, load_external_data,
    merge_external_data, prepare_holidays, prepare_oil, prepare_stores, prepare_transactions)


def test_load_external_data(data_dir):
    data = load_external_data(str(data_dir))
    assert set(data) == {"stores", "transactions", "oil", "holidays"}
    assert data["stores"]["city"].dtype == "category"
    for key in ["transactions", "oil", "holidays"]:
        assert pd.api.types.is_datetime64_any_dtype(data[key]["date"])


def test_prepare_stores(stores):
    out = prepare_stores(stores)
    assert all(out[c].dtype == "category" for c in ["city", "state", "type"])
    assert stores["city"].dtype == object


@pytest.mark.parametrize("mutate, msg", [
    (lambda d: d.assign(store_nbr=[1, 1]), "Duplicate store_nbr"),
    (lambda d: d.assign(city=["Quito", None]), "Missing values")])
def test_prepare_stores_errors(stores, mutate, msg):
    with pytest.raises(ValueError, match=msg):
        prepare_stores(mutate(stores))


def test_prepare_transactions(transactions):
    pd.testing.assert_frame_equal(prepare_transactions(transactions), transactions)


@pytest.mark.parametrize("mutate, msg", [
    (lambda d: d.drop(columns="transactions"), "Missing cols"),
    (lambda d: pd.concat([d, d.head(1)]), "Duplicate combination"),
    (lambda d: d.assign(transactions=np.r_[np.nan, d["transactions"][1:]]), "Missing values"),
    (lambda d: d.assign(transactions="x"), "must be numeric"),
    (lambda d: d.assign(transactions=-1.0), "grater or equal to zero")])
def test_prepare_transactions_errors(transactions, mutate, msg):
    with pytest.raises(ValueError, match=msg):
        prepare_transactions(mutate(transactions))


def test_prepare_oil(oil):
    pd.testing.assert_frame_equal(prepare_oil(oil), oil)


@pytest.mark.parametrize("mutate, msg", [
    (lambda d: d.drop(columns="dcoilwtico"), "Missing cols"),
    (lambda d: pd.concat([d, d.head(1)]), "Duplicated date"),
    (lambda d: d.assign(date=d["date"].astype(str)), "must be datetime"),
    (lambda d: d.assign(dcoilwtico="x"), "must be numeric"),
    (lambda d: d.assign(dcoilwtico=-1.0), "greater or equal to zero")])
def test_prepare_oil_errors(oil, mutate, msg):
    with pytest.raises(ValueError, match=msg):
        prepare_oil(mutate(oil))


def test_prepare_holidays(holidays):
    pd.testing.assert_frame_equal(prepare_holidays(holidays), holidays)


@pytest.mark.parametrize("mutate, msg", [
    (lambda d: d.drop(columns="locale"), "Missing cols"),
    (lambda d: pd.concat([d, d.head(1)]), "Duplicated records"),
    (lambda d: d.assign(date=d["date"].astype(str)), "must be datetime"),
    (lambda d: d.assign(description=[None, "b", "c", "d", "e"]), "Missing values")])
def test_prepare_holidays_errors(holidays, mutate, msg):
    with pytest.raises(ValueError, match=msg):
        prepare_holidays(mutate(holidays))


def test_add_holidays_features(holidays, stores):
    out = add_holidays_features(holidays, stores).set_index(["date", "store_nbr"])
    cols = ["is_national_holiday", "is_regional_holiday", "is_local_holiday", "is_holiday"]
    expected = pd.DataFrame([
        ("2017-01-01", 1, 1, 0, 1, 1),   # national + local (Quito)
        ("2017-01-01", 2, 1, 0, 0, 1),
        ("2017-01-02", 1, 0, 1, 0, 1),   # regional Pichincha
        ("2017-01-03", 2, 0, 0, 1, 1),   # local Cuenca
    ], columns=["date", "store_nbr"] + cols).astype({"date": "datetime64[ns]"}).set_index(["date", "store_nbr"])
    pd.testing.assert_frame_equal(out[cols].astype(int), expected, check_dtype=False)


def test_work_day_is_not_a_holiday(holidays, stores):
    work_day = pd.Timestamp("2017-01-07")
    new_record = pd.DataFrame({
        "date": [work_day], 
        "type": ["Work Day"], 
        "locale": ["National"], 
        "locale_name": ["Ecuador"], 
        "description": ["f"], 
        "transferred": [False]
    })
    holidays = pd.concat([holidays, new_record], ignore_index=True)
    out = add_holidays_features(holidays, stores)
    assert work_day not in out["date"].values


def test_add_transactions_features(transactions, sales):
    out = add_transactions_features(transactions, sales, lags=[2], rolling_windows=[3], horizon=2)
    assert len(out) == len(sales[["date", "store_nbr"]].drop_duplicates())
    t = transactions.set_index(["date", "store_nbr"])["transactions"]
    row = out.set_index(["date", "store_nbr"]).loc[(pd.Timestamp("2017-01-10"), 1)]
    assert row["transactions_lag_2"] == t[(pd.Timestamp("2017-01-08"), 1)]
    expected_roll = t.loc[pd.date_range("2017-01-06", "2017-01-08"), 1].mean()
    assert row["transactions_roll_mean_3"] == pytest.approx(expected_roll)


def test_add_transactions_features_missing_history(transactions, sales):
    out = add_transactions_features(transactions[transactions["date"] >= "2017-01-01"], sales, [2], [3], 2)
    first = out[out["date"] == "2017-01-01"]
    assert first["transactions_lag_2"].isna().all() and first["transactions_roll_mean_3"].isna().all()


def test_add_oil_features(oil, sales):
    out = add_oil_features(oil, sales, lags=[2], rolling_windows=[3], horizon=2)
    assert out["date"].min() == oil["date"].min() and out["date"].max() == sales["date"].max()
    assert out["date"].diff().dropna().eq(pd.Timedelta(days=1)).all()
    assert np.isnan(out["dcoilwtico"].iloc[0])
    assert (out.loc[out["date"] > oil["date"].max(), "dcoilwtico"] == oil["dcoilwtico"].iloc[-1]).all()
    s = out["dcoilwtico"]
    pd.testing.assert_series_equal(out["oil_lag_2"], s.shift(2), check_names=False)
    pd.testing.assert_series_equal(out["oil_roll_mean_3"], s.shift(2).rolling(3).mean(), check_names=False)


def test_add_oil_features_unsorted_and_gaps(oil, sales):
    shuffled = oil.drop(index=[10, 11]).sample(frac=1, random_state=0)
    out = add_oil_features(shuffled, sales, [1], [2], 1)
    assert out.loc[out["date"] == oil["date"][11], "dcoilwtico"].item() == oil["dcoilwtico"][9]


def test_merge_external_data(sales, external_data):
    out = merge_external_data(sales, external_data, [2], [3], 2)
    assert len(out) == len(sales)
    pd.testing.assert_frame_equal(out[sales.columns], sales)
    for col in ["city", "state", "type", "cluster", "transactions_lag_2", "transactions_roll_mean_3",
                "oil_lag_2", "oil_roll_mean_3", "is_national_holiday", "is_regional_holiday",
                "is_local_holiday", "is_holiday"]:
        assert col in out
    assert "dcoilwtico" not in out
    holiday_cols = ["is_national_holiday", "is_regional_holiday", "is_local_holiday", "is_holiday"]
    assert out[holiday_cols].notna().all().all()
    assert out.loc[out["date"] == "2017-01-05", "is_holiday"].eq(0).all()
    assert out.loc[out["date"] == "2017-01-01", "is_national_holiday"].eq(1).all()
