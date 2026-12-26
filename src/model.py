from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "fraud_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
RANDOM_STATE = 42
THRESHOLDS = range(5, 100, 5)


def build_candidates() -> dict[str, Any]:
    """Return the three classifiers compared in the project."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=12, random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=120, n_jobs=-1, random_state=RANDOM_STATE
        ),
    }


def build_pipeline(numeric_features: list[str], classifier: Any) -> ImbalancedPipeline:
    """Build preprocessing, SMOTE and classifier steps.

    The imblearn pipeline applies SMOTE only while fitting, so the test set and
    the transactions scored in production are never resampled.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        ]
    )
    return ImbalancedPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("classifier", classifier),
        ]
    )


def build_threshold_curve(target: Any, probabilities: Any) -> list[dict[str, int]]:
    """Count caught frauds and false alarms at each decision threshold (percent)."""
    actual = pd.Series(target).to_numpy() == 1
    scores = (pd.Series(probabilities) * 100).round(2).to_numpy()
    curve = []
    for threshold in THRESHOLDS:
        flagged = scores >= threshold
        curve.append(
            {
                "threshold": threshold,
                "caught": int((flagged & actual).sum()),
                "missed": int((~flagged & actual).sum()),
                "false_alarms": int((flagged & ~actual).sum()),
            }
        )
    return curve


class FraudModel:
    def __init__(self) -> None:
        self.pipeline: Pipeline | None = None
        self.pipelines: dict[str, Pipeline] = {}
        self.feature_names: list[str] = []
        self.metrics: dict[str, Any] = {}
        self.class_distribution: dict[str, int] = {}
        self.model_path = MODEL_PATH

    def load(self) -> bool:
        if not MODEL_PATH.exists():
            return False

        payload = joblib.load(MODEL_PATH)
        self.pipeline = payload["pipeline"]
        self.pipelines = payload.get("pipelines", {"random_forest": self.pipeline})
        self.feature_names = payload["feature_names"]
        self.class_distribution = payload.get("class_distribution", {})
        if METRICS_PATH.exists():
            self.metrics = json.loads(METRICS_PATH.read_text())
        return True

    def train(self, data_path: Path = DATA_PATH) -> dict[str, Any]:
        if not data_path.exists():
            raise FileNotFoundError(
                f"Veri seti bulunamadı: {data_path}. "
                "Kaggle creditcard.csv dosyasını data/ klasörüne ekleyin."
            )

        frame = pd.read_csv(data_path)
        if "Class" not in frame.columns:
            raise ValueError("Veri setinde hedef sütunu olarak 'Class' bulunamadı.")

        frame = frame.dropna(subset=["Class"])
        features = frame.drop(columns=["Class"])
        target = frame["Class"].astype(int)
        self.feature_names = list(features.columns)
        self.class_distribution = {
            "normal": int((target == 0).sum()),
            "fraud": int((target == 1).sum()),
        }

        numeric_features = list(features.columns)
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=0.2,
            stratify=target,
            random_state=RANDOM_STATE,
        )
        self.pipelines = {}
        comparison: dict[str, dict[str, Any]] = {}
        for name, classifier in build_candidates().items():
            pipeline = build_pipeline(numeric_features, classifier)
            pipeline.fit(x_train, y_train)
            probabilities = pipeline.predict_proba(x_test)[:, 1]
            predictions = (probabilities >= 0.5).astype(int)
            comparison[name] = self._metrics(
                y_test, predictions, probabilities
            )
            self.pipelines[name] = pipeline
            if name == "random_forest":
                threshold_curve = build_threshold_curve(y_test, probabilities)

        self.pipeline = self.pipelines["random_forest"]
        selected_metrics = comparison["random_forest"].copy()
        selected_metrics["test_size"] = int(len(y_test))
        self.metrics = {
            **selected_metrics,
            "selected_model": "random_forest",
            "models": comparison,
            "thresholds": threshold_curve,
        }

        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "pipelines": self.pipelines,
                "feature_names": self.feature_names,
                "class_distribution": self.class_distribution,
            },
            MODEL_PATH,
        )
        METRICS_PATH.write_text(json.dumps(self.metrics, indent=2))
        return self.metrics

    @staticmethod
    def _metrics(
        target: pd.Series,
        predictions: Any,
        probabilities: Any,
    ) -> dict[str, float]:
        return {
            "accuracy": round(float(accuracy_score(target, predictions)), 4),
            "precision": round(
                float(precision_score(target, predictions, zero_division=0)), 4
            ),
            "recall": round(
                float(recall_score(target, predictions, zero_division=0)), 4
            ),
            "f1": round(float(f1_score(target, predictions, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(target, probabilities)), 4),
        }

    def predict(self, values: dict[str, float]) -> dict[str, Any]:
        if self.pipeline is None:
            raise RuntimeError("Model henüz yüklenmedi veya eğitilmedi.")

        row = pd.DataFrame(
            [{name: float(values.get(name, 0)) for name in self.feature_names}],
            columns=self.feature_names,
        )
        probability = float(self.pipeline.predict_proba(row)[0, 1])
        is_fraud = probability >= 0.5
        model_results: dict[str, dict[str, Any]] = {}
        for name, pipeline in self.pipelines.items():
            model_probability = float(pipeline.predict_proba(row)[0, 1])
            model_results[name] = {
                "is_fraud": model_probability >= 0.5,
                "probability": round(model_probability * 100, 2),
            }
        return {
            "is_fraud": is_fraud,
            "label": "Şüpheli işlem" if is_fraud else "Normal işlem",
            "probability": round(probability * 100, 2),
            "models": model_results,
        }


def build_comparison(data_path: Path = DATA_PATH) -> dict[str, Any]:
    """Train and compare all three models described in the project scope."""
    frame = pd.read_csv(data_path)
    features = frame.drop(columns=["Class"])
    target = frame["Class"].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=RANDOM_STATE,
    )
    results: dict[str, Any] = {}
    for name, classifier in build_candidates().items():
        pipeline = build_pipeline(list(features.columns), classifier)
        pipeline.fit(x_train, y_train)
        probabilities = pipeline.predict_proba(x_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        results[name] = {
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "precision": round(
                float(precision_score(y_test, predictions, zero_division=0)), 4
            ),
            "recall": round(
                float(recall_score(y_test, predictions, zero_division=0)), 4
            ),
            "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        }
    return results
