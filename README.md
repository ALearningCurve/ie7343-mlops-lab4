# ie7343-mlops-lab4

- Original lab: `Labs/Experiment_Tracking_Labs/Mlflow_Labs/Lab2`
- Original lab implementation: this was defined in a jupyter notebook and trained an untuned random forest regressor and a tuned xgboost regressor, but did not have logic for choosing the best of the two (i.e. between the two different models). I thougt adding that could be a fun thing to do.

## What changed

- Replaced workflow to just use mlflow (rather than spark) for simplicity
- Trains 4 different regression models with cross-validation + hyperparameter search (`RandomForestRegressor`, `GradientBoostingRegressor`, `ElasticNet`, `XGBRegressor`) rather than just `XGBRegressor` and `RandomForestRegressor` as in the starter code.
- Compares between models (not just HP tuning) to find the best
- Publishes a single "best" module under `lab4-regressor-model` rather than multiple
- The run details in the airflow UI allow easy comparison of models (even for HP tuning) and allow download of the actual model
- We swtiched the training dataset to be sklearn's `load_diabetes`


### Post Training

![training output](assets/training-output.png)

### Post releasing
![model registry](assets/model-registry.png)

## Repo layout

Important files:
```
src/
   ├── __init__.py           # package marker
   ├── config.py             # shared paths/defaults
   ├── models.py             # model + search-space specs
   ├── train.py              # train/tune + log to MLflow; writes best_run.json
   ├── promote.py            # register best model; set Production stage
   └── latest_production.py  # print latest Production model metadata
assets/...                   # screen captures for this readme
pyproject.toml               # project dependencides
uv.lock                      # lockfile for dependencies
.gitignore
```

Important scripts:

- `src.train`: train + tune + choose best run.
    - Outputs: MLflow runs/artifacts (model, metrics, etc.) and `artifacts/best_run.json` for the best model
- `src.promote`: register best model and set stage to Production.
    - Outputs: new registered model version in MLflow; JSON printout with model name/version/stage/run_id
- `src.latest_production`: print current Production model metadata.


## Run steps

- Prereqs:
  - Python `3.11+`
  - `uv`
- Install deps:
  - `uv sync`
- Train:
  - `uv run python -m src.train`
  - this command takes ~20 seconds to run
- Promote:
  - `uv run python -m src.promote`
- Verify production model:
  - `uv run python -m src.latest_production`
- Open MLflow UI:
  - `uv run mlflow ui --port 5000`
  - Open `http://localhost:5000`

### Example output

```
(lab4-mlflow-training) willw@A51-WILLWS:~/mlops-labs/lab4$ uv sync
Resolved 89 packages in 0.74ms
Audited 86 packages in 0.05ms


(lab4-mlflow-training) willw@A51-WILLWS:~/mlops-labs/lab4$ uv run python -m src.train
{
  "parent_run_id": "7cc4f1df8d9f49f99554416e81f14c19",
  "run_id": "9095ca0cea0042588a9f10beffcfc4c5",
  "model_name": "random_forest",
  "metrics": {
    "test_mae": 43.35578523092031,
    "test_rmse": 53.16067571167086,
    "test_r2": 0.46659560234138564,
    "cv_best_rmse": 56.303814670617214
  },
  "best_params": {
    "max_depth": 9,
    "max_features": 0.8,
    "min_samples_leaf": 5,
    "min_samples_split": 9,
    "n_estimators": 288
  },
  "experiment_name": "lab4-regression-experiment",
  "tracking_uri": "sqlite:////home/willw/mlops-labs/lab4/mlflow.db",
  "runs_model_uri": "runs:/9095ca0cea0042588a9f10beffcfc4c5/model"
}


(lab4-mlflow-training) willw@A51-WILLWS:~/mlops-labs/lab4$ uv run python -m src.promote
Registered model 'lab4-regressor-model' already exists. Creating a new version of this model...
2026/03/14 17:33:38 WARNING mlflow.tracking._model_registry.fluent: Run with id 9095ca0cea0042588a9f10beffcfc4c5 has no artifacts at artifact path 'model', registering model based on models:/m-c6ce7767ef6241dbba0b70ccf71274cd instead
Created version '6' of model 'lab4-regressor-model'.
/home/willw/mlops-labs/lab4/src/promote.py:36: FutureWarning: ``mlflow.tracking.client.MlflowClient.transition_model_version_stage`` is deprecated since 2.9.0. Model registry stages will be removed in a future major release. To learn more about the deprecation of model registry stages, see our migration guide here: https://mlflow.org/docs/latest/model-registry.html#migrating-from-stages
  client.transition_model_version_stage(
{"registered_model_name": "lab4-regressor-model", "version": "6", "stage": "Production", "run_id": "9095ca0cea0042588a9f10beffcfc4c5"}


(lab4-mlflow-training) willw@A51-WILLWS:~/mlops-labs/lab4$ uv run python -m src.latest_production
{
  "registered_model_name": "lab4-regressor-model",
  "version": "6",
  "current_stage": "Production",
  "run_id": "9095ca0cea0042588a9f10beffcfc4c5",
  "status": "READY",
  "source": "models:/m-c6ce7767ef6241dbba0b70ccf71274cd"
}
```
