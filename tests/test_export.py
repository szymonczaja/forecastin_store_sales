import pytest 
import pandas as pd 
from src.serving.export import build_serving_predictions

def test_build_serving_predictions(tmp_path):
    preds_path = tmp_path / "preds.csv"
    test_path = tmp_path / "test.csv"
    pd.DataFrame({
        "id": [10, 11, 12], 
        "predicted_sales": [5.0, 0.0, 12.5]
    }).to_csv(preds_path, index=False)
    pd.DataFrame({
        "id": [12, 10, 11],                                   
        "date": ["2017-08-16", "2017-08-16", "2017-08-17"],
        "store_nbr": [3, 1, 2],
        "family": ["BEVERAGES", "AUTOMOTIVE", "BOOKS"],
        "onpromotion": [0, 1, 0],
    }).to_csv(test_path, index=False) 
    result = build_serving_predictions(preds_path, test_path)
    row = result[result["id"] == 12].iloc[0]
    assert list(result.columns) == ["id", "date", "store_nbr", "family", "predicted_sales"]
    assert len(result) == 3 
    assert row["store_nbr"] == 3 and row["family"] == "BEVERAGES" and row["predicted_sales"] == 12.5


def test_build_serving_predictions_missing_id(tmp_path):
    preds_path = tmp_path / "preds.csv"
    test_path = tmp_path / "test.csv"
    pd.DataFrame({
        "id": [10, 11, 99], 
        "predicted_sales": [5.0, 6.0, 1.0]
    }).to_csv(preds_path, index=False)
    pd.DataFrame({
        "id": [10, 11], 
        "date": ["2017-08-16", "2017-08-16"], 
        "store_nbr": [3, 1], 
        "family": ["BEVERAGES", "AUTOMOTIVE"]
    }).to_csv(test_path, index=False)
    with pytest.raises(ValueError, match="not found in test data"):
        build_serving_predictions(preds_path, test_path)