import json

import mlflow
from mlflow.tracking import MlflowClient

from src.config import DEFAULT_TRACKING_URI, DEFAULT_REGISTERED_MODEL_NAME


def get_latest_production_model(
    *,
    tracking_uri: str,
    registered_model_name: str,
) -> dict[str, str]:
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    registered_model = client.get_registered_model(name=registered_model_name)
    versions = [
        version
        for version in (registered_model.latest_versions or [])
        if version.current_stage == "Production"
    ]

    if not versions:
        raise RuntimeError("No Production model versions found in MLflow registry.")

    latest = max(
        versions,
        key=lambda v: (int(getattr(v, "creation_timestamp", 0)), int(v.version)),
    )
    return {
        "registered_model_name": latest.name,
        "version": str(latest.version),
        "current_stage": latest.current_stage,
        "run_id": latest.run_id,
        "status": latest.status,
        "source": latest.source,
    }


def main() -> None:
    result = get_latest_production_model(
        tracking_uri=DEFAULT_TRACKING_URI,
        registered_model_name=DEFAULT_REGISTERED_MODEL_NAME,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
