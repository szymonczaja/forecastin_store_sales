import argparse 
import subprocess
from pathlib import Path
import optuna
import mlflow
import time
import logging
from functools import partial
from src.config import load_config, validate_config
from src.preprocessing.preprocessing import load_raw_data, prepare_and_split_data
from src.train import ModelTrainer
from src.evaluate import calc_mae, calc_rmsle
from src.optimization import objective
from src.forecast import Forecast
from src.tracking.experiment_selector import ExperimentSelector
from src.tracking.mlflow_tracker import log_run_metadata, log_training_results, log_model_artifact, mlflow_run, log_backtesting_results, log_hpo_trial
from src.backtesting.backtesting import Backtester, generate_time_splits, aggregate_results
from src.preprocessing.external_data import load_external_data 

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

def get_git_info() -> tuple[str, bool]: 
    commit = subprocess.run(
        ['git', 'rev-parse', 'HEAD'], 
        cwd=PROJECT_ROOT, 
        capture_output=True, 
        text=True, 
        check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ['git', 'status', '--porcelain'], 
        cwd=PROJECT_ROOT, 
        capture_output=True, 
        text=True, 
        check=True, 
    ).stdout.strip() != ""
    return commit, dirty 


@mlflow_run
def run_training(config, git_commit, git_dirty, X_train, y_train, X_val, y_val): 
    params_config = config['model']['params']
    features_config = config['features']
    training_config = config['training']
    model_config = config['model']
    early_stopping_rounds = training_config['early_stopping_rounds']
    eval_metric = training_config['eval_metric']
    logger.info(
        "Model training start %s: %d train rows, %d val rows, %d features", 
        model_config['name'], len(X_train), len(X_val), X_train.shape[1]
    )
    logger.info("MLflow run_id: %s", mlflow.active_run().info.run_id)
    log_run_metadata(git_commit, git_dirty, model_config['name'], run_type="train")
    trainer = ModelTrainer(params_config, early_stopping_rounds, eval_metric)
    start = time.perf_counter()
    trainer.fit(X_train, y_train, X_val, y_val)
    fit_seconds = time.perf_counter() - start 
    logger.info(
        "Training ends with %.1f s, best_iteration=%s", 
        fit_seconds, trainer.best_iteration
    )
    y_pred = trainer.predict(X_val)
    rmsle = calc_rmsle(y_val, y_pred) 
    mae = calc_mae(y_val, y_pred)
    best_iteration = trainer.best_iteration
    metrics = {'rmsle':rmsle, 'mae':mae, 'best_iteration':best_iteration}
    logger.info("Validation: RMSLE=%.4f, MAE=%.2f", rmsle, mae)
    log_training_results(params_config, features_config, training_config, metrics)
    log_model_artifact(trainer.model, config)   
    logger.info("Metrics and model saved in MLflow") 
    return metrics 

@mlflow_run
def run_forecast(config, git_commit, git_dirty, X_train, y_train, X_val, y_val, X_test, test_ids):
    log_run_metadata(git_commit, git_dirty, config['model']['name'], run_type="forecast")
    tracking_uri = config['tracking']['tracking_uri']
    model_name = config['model']['name']
    experiment_name = config['tracking']['experiment_name']
    experiment_selector = ExperimentSelector(tracking_uri, experiment_name, model_name, run_type="hpo")
    logger.info("Selecting best HPO experiment")
    best_params = experiment_selector.get_best_params()
    logger.info("Best params retrieved: %s", best_params) 
    params_config = config['model']['params'].copy() 
    params_config.update(best_params) 
    model_params = params_config
    logger.info("Model parameters prepared")
    forecaster = Forecast(config, model_params, X_train, y_train, X_val, y_val, X_test, test_ids)
    logger.info("Starting forecas model training")
    forecaster.fit()
    logger.info("Generating predictions for %d test samples", len(X_test))
    forecaster.predict() 
    logger.info("Saving predictions to %s", config['forecast']['output_path'])
    pred_df = forecaster.save_predictions(config['forecast']['output_path'])
    logger.info("Predictions saved: %d rows", len(pred_df))
    mlflow.log_artifact(config['forecast']['output_path'], artifact_path="forecast_predictions")
    log_model_artifact(forecaster.trainer.model, config)
    return pred_df

@mlflow_run
def run_backtest(config, git_commit, git_dirty, df):
    model_config = config['model']
    features_config = config['features']
    params_config = model_config['params'].copy() 
    training_config = config['training']
    backtesting_config = config['backtesting']
    logger.info("Starting backtesting | model=%s | rows=%d", model_config['name'], len(df))
    logger.info("Loading external datasets")
    external_data = load_external_data(config['data']['data_dir'])
    eval_metric = training_config['eval_metric']
    early_stopping_rounds = training_config['early_stopping_rounds']
    early_stopping_days = training_config['early_stopping_days']
    initial_train_end = backtesting_config['initial_train_end']
    validation_days = backtesting_config['validation_days'] 
    n_folds = backtesting_config['n_folds'] 
    tracking_uri = config['tracking']['tracking_uri']
    experiment_name = config['tracking']['experiment_name']
    model_name = model_config['name']
    logger.info(
        "Generating time splits | initial_train_end=%s | validation_days=%d | n_folds=%d",
         initial_train_end, validation_days, n_folds
        )
    folds = generate_time_splits(df, initial_train_end, validation_days, n_folds)
    logger.info("Generated %d folds", len(folds))
    logger.info("Selecting best HPO parameters | experiment=%s", experiment_name)
    experiment_selector = ExperimentSelector(tracking_uri, experiment_name, model_name, run_type="hpo")
    best_params = experiment_selector.get_best_params()
    logger.info("Best params retrieved: %s", best_params)
    params_config.update(best_params)
    model_params = params_config
    logger.info("Initializing backtester")
    backtester = Backtester(model_params, early_stopping_rounds, early_stopping_days, eval_metric, features_config, external_data)
    logger.info("Running backtest")
    backtesting_results = backtester.run(df, folds)
    logger.info("Backtest finished")
    logger.info("Aggregating backtest results")
    results_df, summary = aggregate_results(backtesting_results)
    logger.info("Backtesting summary: %s", summary)
    log_run_metadata(git_commit, git_dirty, model_config['name'], run_type="backtest")
    logger.info("Logging backtesting results to mlflow")
    log_backtesting_results(
        model_params,
        features_config,
        training_config,
        backtesting_config,
        results_df,
        summary
    )
    logger.info("Backtesting results saved to MLflow")
    return results_df, summary

def run_hpo(config, git_commit, git_dirty, df):
    params_config = config['model']['params'].copy()
    early_stopping_rounds = config['training']['early_stopping_rounds']
    early_stopping_days = config['training']['early_stopping_days']
    eval_metric_config = config['training']['eval_metric']
    hpo_config = config['hpo']
    n_trials = hpo_config['n_trials']
    direction = hpo_config['direction']
    feature_config = config['features']
    external_data = load_external_data(config['data']['data_dir'])
    initial_train_end = config['backtesting']['initial_train_end']
    validation_days = config['backtesting']['validation_days']
    n_folds = config['backtesting']['n_folds']
    logger.info(
        "Starting HPO | model=%s | rows=%d | n_trials=%d | direction=%s", 
        config['model']['name'], len(df), n_trials, direction
    )
    logger.info("Generating time splits for HPO")
    folds = generate_time_splits(df, initial_train_end, validation_days, n_folds)
    hpo_folds = folds[-3:]
    logger.info(
        "Generated %d folds; using %d folds for optimization", 
        len(folds), len(hpo_folds)
    )
    mlflow.set_tracking_uri(config['tracking']['tracking_uri'])
    mlflow.set_experiment(config['tracking']['experiment_name'])
    with mlflow.start_run(run_name="hpo"):
        logger.info("MLflow run_id: %s", mlflow.active_run().info.run_id)
        log_run_metadata(git_commit, git_dirty, config['model']['name'], run_type="hpo")
        objective_func = partial(
            objective, 
            df=df, 
            folds=hpo_folds, 
            params_config=params_config,
            early_stopping_rounds=early_stopping_rounds, 
            early_stopping_days=early_stopping_days, 
            eval_metric=eval_metric_config, 
            feature_config=feature_config, 
            external_data=external_data
        )
        study = optuna.create_study(direction=direction)
        logger.info("Starting Optuna optimization")
        start = time.perf_counter()
        study.optimize(objective_func, n_trials=n_trials, callbacks=[log_hpo_trial])
        hpo_seconds = time.perf_counter() - start
        best_params = study.best_params 
        best_score = study.best_value
        mlflow.log_param("n_trials", n_trials)
        mlflow.log_param("direction", direction)
        mlflow.log_metric("best_rmsle", best_score)
        mlflow.log_dict(best_params, "best_params.json")
        logger.info(
            "HPO finished in %.1f s | completed_trials=%d", 
            hpo_seconds, len(study.trials)
        )
        logger.info(
            "Best HPO results | RMSLE=%.5f | params=%s", 
            best_score, best_params
        )
    return {
        "best_params": best_params, 
        "best_rmsle": best_score, 
        "n_trials" : n_trials
    }


def main(): 
    logging.basicConfig(
        level=logging.INFO, 
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    parser = argparse.ArgumentParser() 
    parser.add_argument(
        "--config", 
        type=str, 
        required=True
    )
    parser.add_argument(
        "--mode",
        type=str, 
        choices=['train', 'backtest', 'hpo', 'forecast'], 
        default="train"
    )
    args = parser.parse_args()
    try:    
        config_path = Path(args.config)
        logger.info("Application started | mode=%s", args.mode)
        logger.info("Loading configuration from %s", config_path)
        config = load_config(config_path) 
        validate_config(config)
        logger.info("Configuration loaded and validated")
        git_commit, git_dirty = get_git_info()
        logger.info(
            "Git information retrieved | commit=%s | dirty=%s", 
            git_commit[:8], git_dirty
        )
        train_path = PROJECT_ROOT / config["data"]["train_path"]
        if args.mode in ["train", "forecast"]: 
            test_path = PROJECT_ROOT / config["data"]["test_path"]
            logger.info("Loading training and test datasets")
            train_df, test_df = load_raw_data(train_path, test_path)
            logger.info("Preparing and splitting datasets")
            X_train, y_train, X_val, y_val, X_test, test_ids = prepare_and_split_data(train_df, test_df, config)
            if args.mode == "train":
                run_training(config, git_commit, git_dirty, X_train, y_train, X_val, y_val)
            elif args.mode == "forecast":
                results = run_forecast(config, git_commit, git_dirty, X_train, y_train, X_val, y_val, X_test, test_ids)
                print(results)
        elif args.mode in ['backtest', 'hpo']: 
            logger.info("Loading training dataset")
            train_df = load_raw_data(train_path) 
            if args.mode == "backtest":
                run_backtest(config, git_commit, git_dirty, train_df)
            elif args.mode == "hpo": 
                results = run_hpo(config, git_commit, git_dirty, train_df)
                print(results)
        logger.info("Application finished successfully | mode=%s", args.mode)
    except Exception:
        logger.exception("Application failed")
        raise

if __name__ == "__main__": 
    main()