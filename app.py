from __future__ import annotations

import json
import os
from pathlib import Path

from flask import Flask, flash, jsonify, redirect, render_template, request, url_for

from src.model import DATA_PATH, FraudModel


app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "local-development-key")
fraud_model = FraudModel()
# Veri setinin test bölümünden alınmış, modelin eğitimde görmediği gerçek işlemler.
SAMPLES = json.loads(
    (Path(__file__).parent / "src" / "samples.json").read_text(encoding="utf-8")
)


def initialize_model() -> None:
    if fraud_model.load():
        return
    if DATA_PATH.exists():
        fraud_model.train()


initialize_model()


@app.get("/")
def dashboard():
    return render_template(
        "index.html",
        model_ready=fraud_model.pipeline is not None,
        metrics=fraud_model.metrics,
        class_distribution=fraud_model.class_distribution,
        features=fraud_model.feature_names,
        samples=SAMPLES,
        model_path=str(fraud_model.model_path),
    )


@app.post("/train")
def train():
    try:
        fraud_model.train()
        flash("Model başarıyla eğitildi ve yerel olarak kaydedildi.", "success")
    except (FileNotFoundError, ValueError) as error:
        flash(str(error), "error")
    return redirect(url_for("dashboard"))


@app.post("/predict")
def predict():
    if fraud_model.pipeline is None:
        flash("Önce data/creditcard.csv dosyasını ekleyip modeli eğitin.", "error")
        return redirect(url_for("dashboard"))

    try:
        # Hazır örnek seçildiyse yalnızca adı gelir; aksi hâlde alanlar tek tek okunur.
        sample = SAMPLES.get(request.form.get("sample", ""))
        own_values = sample is None
        if own_values:
            values = {
                key: float(value)
                for key, value in request.form.items()
                if key in fraud_model.feature_names and value.strip()
            }
            sample = next((s for s in SAMPLES.values() if s["values"] == values), None)
        else:
            values = sample["values"]
        result = fraud_model.predict(values)
        return render_template(
            "index.html",
            model_ready=True,
            metrics=fraud_model.metrics,
            class_distribution=fraud_model.class_distribution,
            features=fraud_model.feature_names,
            samples=SAMPLES,
            sample=sample,
            prediction=result,
            submitted_values=values if own_values else None,
            own_values=own_values,
            model_path=str(fraud_model.model_path),
        )
    except (TypeError, ValueError) as error:
        flash(f"İşlem verileri geçersiz: {error}", "error")
        return redirect(url_for("dashboard"))


@app.get("/api/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "model_ready": fraud_model.pipeline is not None,
            "feature_count": len(fraud_model.feature_names),
            "dataset": DATA_PATH.name if DATA_PATH.exists() else None,
            "dataset_required": fraud_model.pipeline is None,
        }
    )


@app.post("/api/predict")
def api_predict():
    if fraud_model.pipeline is None:
        return jsonify({"error": "Model hazır değil."}), 503

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "JSON nesnesi gönderilmelidir."}), 400

    try:
        values = {
            key: float(value)
            for key, value in payload.items()
            if key in fraud_model.feature_names
        }
        result = fraud_model.predict(values)
    except (TypeError, ValueError) as error:
        return jsonify({"error": f"Geçersiz işlem verisi: {error}"}), 400
    return jsonify(result)


if __name__ == "__main__":
    app.run(
        debug=os.environ.get("FLASK_DEBUG", "0") == "1",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
    )
