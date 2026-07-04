"""Small Flask front end for the spam classifier.

Endpoints:
    GET  /            single-page form to try the classifier (mobile friendly)
    POST /api/predict JSON {"message": "..."} -> {"label": ..., "confidence": ...}

Run from the project root:  python app.py   (then open http://localhost:5000)
"""

from flask import Flask, jsonify, render_template, request

from src.predict import predict_message

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True)
    # The body may be any JSON value and 'message' any type; only accept a
    # JSON object with a non-empty string message, everything else is a 400.
    message = data.get("message") if isinstance(data, dict) else None
    if not isinstance(message, str) or not message.strip():
        return jsonify({"error": "Request body must be JSON with a non-empty 'message' field."}), 400

    label, confidence = predict_message(message.strip())
    return jsonify({"label": label, "confidence": round(confidence, 4)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
