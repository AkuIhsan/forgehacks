
from androguard.core.apk import APK
from pathlib import Path
import joblib

from .preprocessing import preprocess_permissions

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "xgboost_apk_model.pkl"

model = joblib.load(MODEL_PATH)


def analyze_apk(apk_path):
    apk_path = Path(apk_path)

    if not apk_path.is_file():
        raise FileNotFoundError("APK file not found")

    if apk_path.suffix.lower() != ".apk":
        raise ValueError("File must be in APK format")

    apk = APK(str(apk_path))
    permissions = apk.get_permissions()

    features = preprocess_permissions(permissions)

    prediction = int(model.predict(features)[0])

    result = "Malware" if prediction == 1 else "Benign"

    return {
        "status": "success",
        "filename": apk_path.name,
        "result": result,
        "total_permissions": len(permissions),
        "permissions": permissions
    }

# apk_path = BASE_DIR / "src" / "app-debug.apk"
# print(analyze_apk(apk_path))
