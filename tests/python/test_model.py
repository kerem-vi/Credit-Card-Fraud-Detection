"""Model testleri: eğitim küçük bir yapay veriyle, geçici klasörde yapılır."""

import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE

from src import model as model_module
from src.model import FraudModel, build_threshold_curve

NORMAL, FRAUD = 400, 40


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Modeli eğitir ve SMOTE'a verilen her verinin kaydını tutar."""
    folder = tmp_path_factory.mktemp("model")
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        np.vstack([rng.normal(0, 1, (NORMAL, 3)), rng.normal(2, 1, (FRAUD, 3))]),
        columns=["Time", "V1", "Amount"],
    )
    frame["Class"] = [0] * NORMAL + [1] * FRAUD
    frame.to_csv(folder / "creditcard.csv", index=False)

    calls = []
    original = SMOTE.fit_resample

    def recording_fit_resample(self, x, y, **params):
        x_new, y_new = original(self, x, y, **params)
        calls.append({"before": np.bincount(y), "after": np.bincount(y_new)})
        return x_new, y_new

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model_module, "MODEL_DIR", folder)
        patch.setattr(model_module, "MODEL_PATH", folder / "fraud_model.joblib")
        patch.setattr(model_module, "METRICS_PATH", folder / "metrics.json")
        patch.setattr(SMOTE, "fit_resample", recording_fit_resample)
        model = FraudModel()
        model.train(folder / "creditcard.csv")
        yield model, calls


def test_smote_sees_only_the_training_split(trained):
    _, calls = trained
    assert len(calls) == 3
    for call in calls:
        assert call["before"].tolist() == [NORMAL * 0.8, FRAUD * 0.8]
        assert call["after"].tolist() == [NORMAL * 0.8, NORMAL * 0.8]


def test_metrics_use_the_original_test_distribution(trained):
    model, _ = trained
    assert model.metrics["test_size"] == (NORMAL + FRAUD) * 0.2
    for row in model.metrics["thresholds"]:
        assert row["caught"] + row["missed"] == FRAUD * 0.2


def test_scaler_is_fitted_on_training_data_only(trained):
    model, _ = trained
    for pipeline in model.pipelines.values():
        numeric = pipeline.named_steps["preprocessor"].named_transformers_["numeric"]
        assert numeric.named_steps["scaler"].n_samples_seen_ == (NORMAL + FRAUD) * 0.8


def test_prediction_never_resamples(trained):
    model, calls = trained
    before = len(calls)
    model.predict({"Time": 0, "V1": 0, "Amount": 0})
    assert len(calls) == before


def test_every_model_returns_a_probability(trained):
    model, _ = trained
    result = model.predict({"Time": 2, "V1": 2, "Amount": 2})
    assert set(result["models"]) == {"logistic_regression", "decision_tree", "random_forest"}
    assert all(0 <= item["probability"] <= 100 for item in result["models"].values())
    assert result["probability"] == result["models"]["random_forest"]["probability"]


def test_saved_model_gives_the_same_result(trained):
    model, _ = trained
    loaded = FraudModel()
    assert loaded.load()
    values = {"Time": 1, "V1": 1.5, "Amount": 1}
    assert loaded.predict(values) == model.predict(values)
    assert loaded.metrics == model.metrics


@pytest.mark.parametrize(
    ("probability", "is_fraud"), [(0.49, False), (0.5, True), (0.51, True)]
)
def test_decision_threshold_is_fifty_percent(probability, is_fraud):
    class FixedPipeline:
        def predict_proba(self, row):
            return np.array([[1 - probability, probability]])

    model = FraudModel()
    model.pipeline = FixedPipeline()
    model.pipelines = {"random_forest": model.pipeline}
    model.feature_names = ["Amount"]
    result = model.predict({"Amount": 1})
    assert result["is_fraud"] is is_fraud
    assert result["models"]["random_forest"]["is_fraud"] is is_fraud
    assert result["label"] == ("Şüpheli işlem" if is_fraud else "Normal işlem")


def test_threshold_curve_counts():
    curve = build_threshold_curve([0, 0, 1, 1], [0.1, 0.5, 0.49, 0.9])
    row = next(item for item in curve if item["threshold"] == 50)
    assert row == {"threshold": 50, "caught": 1, "missed": 1, "false_alarms": 1}


def test_missing_dataset_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        FraudModel().train(tmp_path / "yok.csv")


def test_dataset_without_class_column_is_rejected(tmp_path):
    path = tmp_path / "veri.csv"
    path.write_text("Time,Amount\n1,2\n")
    with pytest.raises(ValueError):
        FraudModel().train(path)
