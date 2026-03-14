import json
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from src.config import (
    BEST_RUN_PATH,
    DEFAULT_REGISTERED_MODEL_NAME,
    DEFAULT_TRACKING_URI,
)


def promote_best_model(
    *,
    tracking_uri: str,
    best_run_path: Path,
    registered_model_name: str,
) -> dict[str, str]:
    mlflow.set_tracking_uri(tracking_uri)

    if not best_run_path.exists():
        raise FileNotFoundError(f"Best run file not found: {best_run_path}")

    best_summary = json.loads(best_run_path.read_text())
    run_id = best_summary["run_id"]
    model_uri = best_summary.get(
        "runs_model_uri",
        best_summary.get("model_uri", f"runs:/{run_id}/model"),
    )

    registration = mlflow.register_model(
        model_uri=model_uri, name=registered_model_name
    )
    client = MlflowClient()
    client.transition_model_version_stage(
        name=registered_model_name,
        version=registration.version,
        stage="Production",
        archive_existing_versions=True,
    )

    return {
        "registered_model_name": registered_model_name,
        "version": str(registration.version),
        "stage": "Production",
        "run_id": run_id,
    }


def main() -> None:
    result = promote_best_model(
        tracking_uri=DEFAULT_TRACKING_URI,
        best_run_path=BEST_RUN_PATH,
        registered_model_name=DEFAULT_REGISTERED_MODEL_NAME,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
