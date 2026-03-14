from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
BEST_RUN_PATH = ARTIFACT_DIR / "best_run.json"

DEFAULT_TRACKING_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
DEFAULT_EXPERIMENT_NAME = "lab4-regression-experiment"
DEFAULT_REGISTERED_MODEL_NAME = "lab4-regressor-model"
