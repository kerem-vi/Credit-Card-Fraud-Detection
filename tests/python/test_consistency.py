"""Tutarlılık testleri: kayıtlı metrikler, README ve örnekler birbirini tutmalı."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
METRICS = json.loads((ROOT / "models" / "metrics.json").read_text())
SAMPLES = json.loads((ROOT / "src" / "samples.json").read_text(encoding="utf-8"))
MODELS = {
    "Logistic Regression": "logistic_regression",
    "Decision Tree": "decision_tree",
    "Random Forest": "random_forest",
}


@pytest.mark.parametrize(("label", "key"), MODELS.items())
def test_readme_table_matches_saved_metrics(label, key):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    row = next(
        line for line in readme.splitlines() if line.startswith("|") and label in line
    )
    shown = [float(value.replace(",", ".")) for value in re.findall(r"%(\d+,\d+)", row)]
    names = ("accuracy", "precision", "recall", "f1", "roc_auc")
    assert shown == [round(METRICS["models"][key][name] * 100, 2) for name in names]


def test_fifty_percent_threshold_matches_model_metrics():
    row = next(item for item in METRICS["thresholds"] if item["threshold"] == 50)
    caught, missed, false_alarms = row["caught"], row["missed"], row["false_alarms"]
    forest = METRICS["models"]["random_forest"]
    assert round(caught / (caught + missed), 4) == forest["recall"]
    assert round(caught / (caught + false_alarms), 4) == forest["precision"]


def test_raising_the_threshold_never_flags_more():
    rows = METRICS["thresholds"]
    for lower, higher in zip(rows, rows[1:]):
        assert higher["caught"] <= lower["caught"]
        assert higher["false_alarms"] <= lower["false_alarms"]


def test_samples_contain_every_feature():
    expected = {"Time", "Amount", *(f"V{index}" for index in range(1, 29))}
    for sample in SAMPLES.values():
        assert set(sample["values"]) == expected
