import pandas as pd 

def build_serving_predictions(predictions_path, test_path): 
    preds = pd.read_csv(predictions_path)
    test = pd.read_csv(test_path, usecols=["id", "date", "store_nbr", "family"])
    full_preds_df = pd.merge(preds, test, on="id", how="left", validate="one_to_one")
    missing_ids = full_preds_df.loc[full_preds_df["date"].isna(), "id"]
    if not missing_ids.empty:
        raise ValueError(f"{len(missing_ids)} prediction ids not found in test data, e.g. {missing_ids.head().tolist()}")
    return full_preds_df[["id", "date", "store_nbr", "family", "predicted_sales"]]