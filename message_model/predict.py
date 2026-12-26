import sys

import joblib

from .text_utils import clean

model = joblib.load("message_model.joblib")


def check_message(text):
    """The backend calls this function."""
    score = float(model.predict_proba([clean(text)])[0][1])
    level = "high" if score >= 0.75 else "medium" if score >= 0.4 else "low"
    return {"scam_score": round(score, 3), "risk_level": level}


if __name__ == "__main__":
    print(check_message(" ".join(sys.argv[1:])))
