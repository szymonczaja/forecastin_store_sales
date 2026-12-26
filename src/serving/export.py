from pathlib import Path
import pandas as pd  
from src.config import load_config, validate_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
SERVING_PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "serving_predictions.csv"

def build_serving_predictions(predictions_path, test_path): 
    preds = pd.read_csv(predictions_path)
    test = pd.read_csv(test_path, usecols=["id", "date", "store_nbr", "family"])
    full_preds_df = pd.merge(preds, test, on="id", how="left", validate="one_to_one")
    missing_ids = full_preds_df.loc[full_preds_df["date"].isna(), "id"]
    if not missing_ids.empty:
        raise ValueError(f"{len(missing_ids)} prediction ids not found in test data, e.g. {missing_ids.head().tolist()}")
    return full_preds_df[["id", "date", "store_nbr", "family", "predicted_sales"]]


if __name__ == "__main__": 
    config = validate_config(load_config(CONFIG_PATH))
    predictions_path = PROJECT_ROOT / config["forecast"]["output_path"]
    test_path = PROJECT_ROOT / config["data"]["test_path"]
    preds = build_serving_predictions(predictions_path, test_path)
    SERVING_PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(SERVING_PREDICTIONS_PATH, index=False)
    print(f"Saved {len(preds)} predictions to {SERVING_PREDICTIONS_PATH}")