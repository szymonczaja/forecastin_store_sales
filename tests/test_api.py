import datetime 
import pandas as pd 
import pytest
from fastapi.testclient import TestClient 
from src.serving import api 


def sample_predictions():
    return pd.DataFrame({
        "id": [1, 2, 3, 4],
        "date": ["2017-08-16", "2017-08-16", "2017-08-17", "2017-08-17"],
        "store_nbr": [1, 2, 1, 2],
        "family": ["BEVERAGES", "BEVERAGES", "BOOKS", "BEVERAGES"],
        "predicted_sales": [10.0, 20.0, 0.0, 5.5],
    })


@pytest.fixture 
def predictions_df():
    df = sample_predictions()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df 


@pytest.mark.parametrize("filters, expected_ids", [
    ({}, [1, 2, 3, 4]), 
    ({"store_nbr" : 1}, [1, 3]), 
    ({"family": "BEVERAGES", "date": datetime.date(2017, 8, 17)}, [4]), 
    ({"family": "AUTOMOTIVE"}, [])
    ])
def test_filter_predictions(predictions_df, filters, expected_ids):
    result = api.filter_predictions(predictions_df, **filters)
    assert result["id"].tolist() == expected_ids


@pytest.fixture 
def client(tmp_path): 
    path = tmp_path / "preds.csv"
    sample_predictions().to_csv(path, index=False)
    with TestClient(api.create_app(path)) as c:
        yield c 


def test_health(client): 
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "predictions_loaded": 4}


def test_predictions_all(client): 
    data = client.get("/predictions").json()
    assert data["count"] == 4 
    assert len(data["predictions"]) == 4


def test_predictions_filtered(client):
    data = client.get("/predictions", params={"store_nbr": 1, "date": "2017-08-16"}).json()
    assert [p["id"] for p in data["predictions"]] == [1]
    assert data["predictions"][0]["date"] == "2017-08-16"


def test_predictions_invalid_param(client):
    response = client.get("/predictions", params={"store_nbr": "abc"})
    assert response.status_code == 422


def test_missing_column_fails_on_startup(tmp_path):
    path = tmp_path / "bad.csv"
    sample_predictions().drop(columns="family").to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing columns"):
        with TestClient(api.create_app(path)):
            pass 