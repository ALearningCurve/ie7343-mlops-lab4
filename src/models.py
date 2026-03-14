from typing import Any

from scipy.stats import randint, uniform
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from pydantic import BaseModel, ConfigDict


class ModelSpec(BaseModel):
    name: str
    estimator: Any
    param_distributions: dict[str, Any]

    model_config = ConfigDict(frozen=True)


def get_model_specs(seed: int) -> list[ModelSpec]:
    specs = [
        ModelSpec(
            name="random_forest",
            estimator=RandomForestRegressor(random_state=seed, n_jobs=-1),
            param_distributions={
                "n_estimators": randint(100, 500),
                "max_depth": randint(3, 20),
                "min_samples_split": randint(2, 12),
                "min_samples_leaf": randint(1, 8),
                "max_features": ["sqrt", "log2", 0.5, 0.8],
            },
        ),
        ModelSpec(
            name="gradient_boosting",
            estimator=GradientBoostingRegressor(random_state=seed),
            param_distributions={
                "n_estimators": randint(100, 500),
                "learning_rate": uniform(0.01, 0.29),
                "max_depth": randint(2, 8),
                "subsample": uniform(0.6, 0.4),
                "min_samples_split": randint(2, 12),
            },
        ),
        ModelSpec(
            name="elasticnet",
            estimator=make_pipeline(
                StandardScaler(),
                ElasticNet(random_state=seed, max_iter=10000),
            ),
            param_distributions={
                "elasticnet__alpha": uniform(0.0001, 2.0),
                "elasticnet__l1_ratio": uniform(0.0, 1.0),
            },
        ),
        ModelSpec(
            name="xgboost",
            estimator=XGBRegressor(
                random_state=seed,
                n_jobs=-1,
                tree_method="hist",
                verbosity=0,
            ),
            param_distributions={
                "n_estimators": randint(100, 500),
                "max_depth": randint(3, 12),
                "learning_rate": uniform(0.01, 0.25),
                "subsample": uniform(0.6, 0.4),
                "colsample_bytree": uniform(0.6, 0.4),
                "reg_alpha": uniform(0.0, 1.0),
                "reg_lambda": uniform(0.5, 1.5),
            },
        ),
    ]

    return specs
