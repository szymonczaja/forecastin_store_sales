import numpy as np
import pandas as pd
import pytest
from src.preprocessing.preprocessing import (
    add_lag_features, add_promotion_features, add_rolling_features, calendar_features,
    convert_object_to_category, sort_data)

G = ["store_nbr", "family"]


def series(n=100, **kw):
    return pd.DataFrame({"date": pd.date_range("2017-01-01", periods=n), "store_nbr": 1, "family": "A",
                         "sales": np.arange(n, dtype=float), "onpromotion": np.arange(n), **kw})


def two_groups(n=100):
    a, b = series(n), series(n)
    b["family"], b["sales"], b["onpromotion"] = "B", b["sales"] * 10, b["onpromotion"] * 10
    return pd.concat([a, b], ignore_index=True)


def test_calendar_features():
    df = pd.DataFrame({"date": pd.to_datetime(["2017-01-07", "2017-03-15", "2017-03-31", "2017-04-01"])})
    out = calendar_features(df)
    exp = {
        "year": [2017] * 4, "month": [1, 3, 3, 4], "day_of_week": [6, 3, 5, 6], "day_of_month": [7, 15, 31, 1],
        "day_of_year": [7, 74, 90, 91], "week_of_year": [1, 11, 13, 13], "quarter": [1, 1, 1, 2],
        "is_weekend": [1, 0, 0, 1], "is_month_start": [0, 0, 0, 1], "is_month_end": [0, 0, 1, 0],
        "is_quarter_start": [0, 0, 0, 1], "is_quarter_end": [0, 0, 1, 0], "is_payday": [0, 1, 1, 0],
        "days_to_month_end": [24, 16, 0, 29]}
    for col, values in exp.items():
        assert out[col].tolist() == values, col
    np.testing.assert_allclose(out["dow_sin"], np.sin(2 * np.pi * out["day_of_week"] / 7))
    np.testing.assert_allclose(out["dow_cos"], np.cos(2 * np.pi * out["day_of_week"] / 7))
    np.testing.assert_allclose(out["month_sin"], np.sin(2 * np.pi * out["month"] / 12))
    np.testing.assert_allclose(out["month_cos"], np.cos(2 * np.pi * out["month"] / 12))
    assert list(df.columns) == ["date"]


def test_add_lag_features():
    df = two_groups(10)
    out = add_lag_features(df, G, [1, 3])
    a, b = out[out["family"] == "A"], out[out["family"] == "B"]
    assert a["lag_1"].iloc[1:].tolist() == list(range(9))
    assert a["lag_1"].isna().sum() == 1 and a["lag_3"].isna().sum() == 3
    assert a["lag_3"].iloc[3:].tolist() == list(range(7))
    assert b["lag_3"].iloc[3:].tolist() == [x * 10 for x in range(7)]
    assert "lag_1" not in df


def test_add_rolling_features():
    df = two_groups(100)
    out = add_rolling_features(df, G, horizon=2, rolling_windows=[3, 5], rolling_std_window=4)
    a = out[out["family"] == "A"].reset_index(drop=True)
    s = a["sales"].shift(2)
    for name, exp in {
        "rolling_mean_3": s.rolling(3).mean(), "rolling_mean_5": s.rolling(5).mean(),
        "rolling_std_4": s.rolling(4).std(), "rolling_median_7": s.rolling(7).median(),
        "rolling_median_28": s.rolling(28).median(), "rolling_min_28": s.rolling(28).min(),
        "rolling_max_28": s.rolling(28).max(), "zero_sales_ratio_28": s.eq(0).where(s.notna()).rolling(28).mean(),
        "sales_trend_7_28": s.rolling(7).mean() / (s.rolling(28).mean() + 1e-6),
        "sales_trend_28_84": s.rolling(28).mean() / (s.rolling(84).mean() + 1e-6),
    }.items():
        pd.testing.assert_series_equal(a[name], exp, check_names=False, obj=name)
    assert a["rolling_mean_3"].isna().sum() == 2 + 2
    b = out[out["family"] == "B"].reset_index(drop=True)
    np.testing.assert_allclose(b["rolling_mean_3"], a["rolling_mean_3"] * 10)


def test_rolling_no_leakage():
    df = series(40)
    out1 = add_rolling_features(df, G, 2, [3], 3)
    df.loc[39, "sales"] = 1e9
    out2 = add_rolling_features(df, G, 2, [3], 3)
    pd.testing.assert_frame_equal(out1.drop(columns="sales"), out2.drop(columns="sales"))


def test_add_promotion_features():
    df = two_groups(40)
    df.loc[1, "onpromotion"] = np.nan
    out = add_promotion_features(df, G, horizon=2)
    a = out[out["family"] == "A"].reset_index(drop=True)
    assert a["is_promotion"].tolist() == [0, 0] + [1] * 38
    assert a["is_promotion"].dtype == "int8"
    pd.testing.assert_series_equal(a["promotion_lag_2"], a["onpromotion"].shift(2), check_names=False)
    pd.testing.assert_series_equal(a["promotion_rolling_mean_28"], a["onpromotion"].shift(2).rolling(28, min_periods=28).mean(),
                                   check_names=False)
    b = out[out["family"] == "B"].reset_index(drop=True)
    assert b["promotion_lag_2"].iloc[:2].isna().all()


def test_sort_data():
    df = two_groups(5).sample(frac=1, random_state=0)
    out = sort_data(df, G)
    assert out[G + ["date"]].equals(df.sort_values(G + ["date"])[G + ["date"]])
    assert out is not df


def test_convert_object_to_category():
    df = pd.DataFrame({"a": ["x", "y"], "b": [1, 2], "c": pd.Categorical(["p", "q"])})
    out = convert_object_to_category(df)
    assert out["a"].dtype == "category" and out["b"].dtype == "int64" and out["c"].dtype == "category"
    assert df["a"].dtype == object
