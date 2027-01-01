import pandas as pd 

def mean_baseline(train_df, val_df, group_cols, n_days=28): 
    tr_df = train_df[train_df["date"] > train_df["date"].max() - pd.Timedelta(days=n_days)]
    means = tr_df.groupby(group_cols)["sales"].mean().rename("mean_sales").reset_index()
    df = pd.merge(val_df, means, on=group_cols, how="left", validate="many_to_one")
    return df["mean_sales"].fillna(0).set_axis(val_df.index)