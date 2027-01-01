import pandas as pd 
from src.backtesting.baseline import mean_baseline

GROUP_COLS = ["store_nbr", "family"]

def test_mean_baseline():
    dates = pd.date_range("2017-01-01", "2017-01-10")
    train_df = pd.concat([
        pd.DataFrame({"date": dates, "store_nbr": 1, "family": "A",
                      "sales": [100.0] * 5 + [10.0] * 5}),
        pd.DataFrame({"date": dates, "store_nbr": 2, "family": "A",
                      "sales": [0.0] * 5 + [4.0] * 5}),
    ])
    val_df = pd.DataFrame(
        {"store_nbr": [1, 2, 3], "family": ["A", "A", "A"]},
        index=[10, 20, 30],       
    )
    result = mean_baseline(train_df, val_df, GROUP_COLS, n_days=5)
    assert result.tolist() == [10.0, 4.0, 0.0]
    assert result.index.equals(val_df.index)