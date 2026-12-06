import numpy as np 
from src.backtesting.backtesting import Backtester


def objective(trial, df, folds, params_config, 
              early_stopping_rounds, early_stopping_days, 
              eval_metric, feature_config, external_data) -> float:
    base_params = params_config.copy()
    base_params.update({
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True), 
        "num_leaves": trial.suggest_int("num_leaves", 20, 150), 
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 100), 
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0)
    })
    backtester = Backtester(base_params, early_stopping_rounds, early_stopping_days, 
                            eval_metric, feature_config, external_data)
    results = backtester.run(df, folds) 
    mean_rmsle = np.mean([fold['rmsle'] for fold in results])
    mean_best_iteration = np.mean([fold['best_iteration'] for fold in results])
    trial.set_user_attr("mean_rmsle", mean_rmsle)
    trial.set_user_attr("mean_best_iteration", mean_best_iteration)
    return mean_rmsle