import mlflow
import statistics
import pandas as pd

class ExperimentSelector: 
    def __init__(self, tracking_uri, experiment_name, model_name, run_type="backtest"):
        self.experiment_name = experiment_name 
        self.model_name = model_name 
        self.run_type = run_type 
        mlflow.set_tracking_uri(tracking_uri)

    def _get_experiment_id(self): 
        experiment = mlflow.get_experiment_by_name(self.experiment_name)
        if experiment is None: 
            raise ValueError(f"Experiment: {self.experiment_name} not found.")
        return experiment.experiment_id
    
    def _get_backtest_run(self): 
        experiment_id = self._get_experiment_id() 
        run = mlflow.search_runs(experiment_ids=[experiment_id], filter_string=f"tags.run_type = '{self.run_type}' AND tags.model_name = '{self.model_name}'",
                                order_by=["attributes.start_time DESC"], max_results=1)
        if run.empty: 
            raise ValueError("Run not found.")
        return run.iloc[0]

    def get_best_iteration(self): 
        run = self._get_backtest_run() 
        iterations = []
        for key, value in run.items(): 
            if key.startswith("metrics.fold_") and key.endswith("_best_iteration"):
                if pd.notna(value) and value > 0:
                    iterations.append(value)
        if len(iterations) == 0: 
            raise ValueError("Data not found")
        median = statistics.median(iterations) 
        return int(median) 
    