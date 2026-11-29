import pandas as pd 
import lightgbm 
from src.tracking.experiment_selector import ExperimentSelector

class Forecast: 
    def __init__(self, config, X_train, y_train, X_test, test_ids):
        self.config = config.copy() 
        self.X_train = X_train
        self.y_train = y_train 
        self.X_test = X_test 
        self.test_ids = test_ids 
        self.experiment_selector = None 
        self.trainer = None 
        self.predictions = None 

    def _get_best_iteration(self):
        return self 

    def _initialize_trainer(self, best_iteration): 
        return self 

    def fit(self): 
        return self 

    def predict(self): 
        return self 

    def create_submission(self, output_path): 
        return self 
    