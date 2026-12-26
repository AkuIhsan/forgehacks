from flask import Flask, jsonify, request
from pathlib import Path
import tempfile
import os

print("Starting SafeChecker Backend...", flush=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

print("Loading Message Model...", flush=True)
from message_model.predict import check_message
print("Message Model Loaded!", flush=True)

print("Loading APK Model...", flush=True)
from apk_model.src.apk_analyzer import analyze_apk
print("APK Model Loaded!", flush=True)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "message": "SafeChecker API is running"
    })


@app.route("/check-message", methods=["POST"])
def check_message_api():
    data = request.get_json(silent=True)

    if not data or not isinstance(data.get("text"), str):
        return jsonify({
            "status": "error",
            "message": "Message text is required"
        }), 400

    try:
        result = check_message(data["text"])

        return jsonify({
            "status": "success",
            **result
        })

    except ValueError as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 400

    except Exception:
        app.logger.exception("Message analysis error")
        return jsonify({
            "status": "error",
            "message": "Failed to analyze message"
        }), 500


@app.route("/check-apk", methods=["POST"])
def check_apk_api():
    if "file" not in request.files:
        return jsonify({
            "status": "error",
            "message": "APK file is required"
        }), 400

    file = request.files["file"]

    if not file.filename:
        return jsonify({
            "status": "error",
            "message": "No file selected"
        }), 400

    if Path(file.filename).suffix.lower() != ".apk":
        return jsonify({
            "status": "error",
            "message": "File must be APK"
        }), 400

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".apk"
        ) as temp_file:
            file.save(temp_file)
            temp_path = temp_file.name

        if os.path.getsize(temp_path) == 0:
            return jsonify({
                "status": "error",
                "message": "APK file is empty"
            }), 400

        result = analyze_apk(temp_path)

        return jsonify({
            "status": "success",
            **result
        })

    except (ValueError, FileNotFoundError) as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 400

    except Exception:
        app.logger.exception("APK analysis error")
        return jsonify({
            "status": "error",
            "message": "Failed to analyze APK"
        }), 500

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    print("Starting Flask Server...", flush=True)
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )