
import json
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FEATURE_PATH = BASE_DIR / "models" / "feature_columns.json"


def load_feature_columns():
    with open(FEATURE_PATH, "r") as file:
        return json.load(file)


def preprocess_permissions(permissions):
    feature_columns = load_feature_columns()

    permissions = set(permissions)

    features = {
        column: 1 if column in permissions else 0
        for column in feature_columns
    }

    data = pd.DataFrame(
        [features],
        columns=feature_columns
    )

    return data
