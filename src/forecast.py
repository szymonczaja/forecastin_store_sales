import pandas as pd 
from pathlib import Path
from src.tracking.experiment_selector import ExperimentSelector
from src.train import ModelTrainer

class Forecast: 
    def __init__(self, config, model_params, X_train, y_train, X_val, y_val, X_test, test_ids):
        self.config = config.copy() 
        self.model_params = model_params.copy() 
        self.X_train_full = pd.concat([X_train, X_val], axis=0, ignore_index=True)
        self.y_train_full = pd.concat([y_train, y_val], axis=0, ignore_index=True)
        self.X_test = X_test 
        self.test_ids = test_ids 
        self.experiment_selector = ExperimentSelector(tracking_uri=config['tracking']['tracking_uri'],
                                                      experiment_name=config['tracking']['experiment_name'], 
                                                      model_name=config['model']['name'], run_type="backtest")
        self.trainer = None
        self.predictions = None 

    def _get_best_iteration(self):
        return self.experiment_selector.get_best_iteration() 
        
    def _initialize_trainer(self): 
        self.trainer = ModelTrainer(model_params=self.model_params, 
                               early_stopping_rounds=self.config['training']['early_stopping_rounds'], 
                               eval_metric=self.config['training']['eval_metric'])
        
    def fit(self): 
        best_iteration = self._get_best_iteration() 
        self._initialize_trainer() 
        self.trainer.final_fit(self.X_train_full, self.y_train_full, n_estimators=best_iteration)
        return self 

    def predict(self): 
        if self.trainer is None or self.trainer.model is None:
            raise RuntimeError("Model is not fitted yet!")
        self.predictions  = self.trainer.predict(self.X_test)
        return self.predictions

    def save_predictions(self, output_path): 
        if self.predictions is None:
            raise RuntimeError("Predictions have not been generated yet.")
        if len(self.test_ids) != len(self.predictions): 
            raise ValueError("Number of test IDs does not match number of predictions.")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        predictions_df = pd.DataFrame({
            "id" : self.test_ids, 
            "predicted_sales" : self.predictions, 
        })
        predictions_df.to_csv(output_path, index=False)
        return predictions_df 
        
    