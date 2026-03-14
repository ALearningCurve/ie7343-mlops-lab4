import json
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
from pydantic import BaseModel
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split

from src.config import (
    BEST_RUN_PATH,
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_TRACKING_URI,
)
from src.models import get_model_specs


def _to_param_value(value: Any) -> str | float | int | bool:
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (str, float, int, bool)):
        return value
    return str(value)


def _create_search(spec: Any, args: "Configuration", cv: KFold) -> RandomizedSearchCV:
    return RandomizedSearchCV(
        estimator=spec.estimator,
        param_distributions=spec.param_distributions,
        n_iter=args.n_iter,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=args.seed,
        n_jobs=-1,
        refit=True,
        error_score="raise",
    )


def _compute_test_metrics(
    search: RandomizedSearchCV, X_test: Any, y_test: Any
) -> dict[str, float]:
    preds = search.best_estimator_.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    return {
        "test_mae": float(mean_absolute_error(y_test, preds)),
        "test_rmse": rmse,
        "test_r2": float(r2_score(y_test, preds)),
        "cv_best_rmse": float(-search.best_score_),
    }


def _enable_autolog(max_tuning_runs: int) -> None:
    mlflow.sklearn.autolog(
        log_models=True,
        max_tuning_runs=max_tuning_runs,
        exclusive=False,
        silent=True,
    )


def run_training(args: "Configuration") -> dict[str, object]:
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)
    _enable_autolog(max_tuning_runs=args.n_iter)

    X, y = load_diabetes(return_X_y=True, as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.seed
    )

    model_specs = get_model_specs(seed=args.seed)
    cv = KFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)

    best_summary: dict[str, object] | None = None
    model_rows: list[dict[str, Any]] = []

    with mlflow.start_run(run_name="multi_model_search") as parent_run:
        mlflow.log_params(
            {
                "dataset": "diabetes",
                "n_iter": args.n_iter,
                "cv_folds": args.cv_folds,
                "seed": args.seed,
                "candidate_models": ",".join(spec.name for spec in model_specs),
            }
        )
        mlflow.set_tag("run_level", "parent")

        for spec in model_specs:
            with mlflow.start_run(run_name=f"search_{spec.name}", nested=True) as run:
                mlflow.set_tag("run_level", "model")
                mlflow.set_tag("model_name", spec.name)
                search = _create_search(spec, args, cv)
                search.fit(X_train, y_train)

                metrics = _compute_test_metrics(search, X_test, y_test)
                best_params = search.best_params_
                mlflow.log_param("model_name", spec.name)
                mlflow.log_params(
                    {f"best_{k}": _to_param_value(v) for k, v in best_params.items()}
                )
                mlflow.log_metrics(metrics)

                summary = {
                    "parent_run_id": parent_run.info.run_id,
                    "run_id": run.info.run_id,
                    "model_name": spec.name,
                    "metrics": metrics,
                    "best_params": best_params,
                    "experiment_name": args.experiment_name,
                    "tracking_uri": args.tracking_uri,
                    "runs_model_uri": f"runs:/{run.info.run_id}/model",
                }
                model_rows.append(
                    {
                        "model_name": spec.name,
                        "run_id": run.info.run_id,
                        "test_rmse": metrics["test_rmse"],
                        "test_mae": metrics["test_mae"],
                        "test_r2": metrics["test_r2"],
                        "cv_best_rmse": metrics["cv_best_rmse"],
                        "best_params": {
                            k: _to_param_value(v) for k, v in best_params.items()
                        },
                        "runs_model_uri": f"runs:/{run.info.run_id}/model",
                    }
                )
                mlflow.log_metric(f"{spec.name}_rmse", metrics["test_rmse"])
                mlflow.log_metric(f"{spec.name}_r2", metrics["test_r2"])
                mlflow.log_param(f"{spec.name}_best_run_id", run.info.run_id)

                if (
                    best_summary is None
                    or metrics["test_rmse"] < best_summary["metrics"]["test_rmse"]
                ):
                    best_summary = summary

        assert best_summary is not None
        model_rows.sort(key=lambda row: row["test_rmse"])
        mlflow.log_dict({"models": model_rows}, "model_comparison.json")
        mlflow.log_metric("best_model_test_rmse", best_summary["metrics"]["test_rmse"])
        mlflow.log_param("best_model_name", best_summary["model_name"])
        mlflow.set_tag("best_model_run_id", best_summary["run_id"])

    args.best_run_path.parent.mkdir(parents=True, exist_ok=True)
    args.best_run_path.write_text(json.dumps(best_summary, indent=2))
    return best_summary


class Configuration(BaseModel):
    tracking_uri: str = DEFAULT_TRACKING_URI
    experiment_name: str = DEFAULT_EXPERIMENT_NAME
    best_run_path: Path = BEST_RUN_PATH
    # hyper-param cfg
    n_iter: int = 5
    cv_folds: int = 3
    seed: int = 42


def main() -> None:
    best = run_training(Configuration())
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
