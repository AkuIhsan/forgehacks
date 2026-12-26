import sys

import joblib

from .text_utils import clean
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "message_model.joblib"

model = joblib.load(MODEL_PATH)


def check_message(text):
    """The backend calls this function."""
    score = float(model.predict_proba([clean(text)])[0][1])
    level = "high" if score >= 0.75 else "medium" if score >= 0.4 else "low"
    return {"scam_score": round(score, 3), "risk_level": level}


