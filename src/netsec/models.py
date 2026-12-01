from pathlib import Path
import json

import yaml
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]


def parameter_metadata(model):
    """Describe non-finite library sentinels without allowing NaN result metrics."""
    return json.loads(json.dumps(model.get_params(deep=True), default=str),
                      parse_constant=lambda token: {"nonfinite_parameter_sentinel": token})


def make_model(name: str, seed: int = 42):
    settings = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["models"][name].copy()
    if name == "dummy":
        return DummyClassifier(**settings)
    settings["random_state"] = seed
    if name == "lr":
        return Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(**settings))])
    if name == "dt":
        return DecisionTreeClassifier(**settings)
    if name == "rf":
        return RandomForestClassifier(**settings)
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(**settings)
    raise ValueError(f"Unknown model {name}")
