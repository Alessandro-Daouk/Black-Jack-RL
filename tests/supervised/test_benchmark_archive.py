"""Vérifier l'archive scientifique B2 en lecture seule, sans répéter la campagne."""
import hashlib
import json
from pathlib import Path

from src.supervised import benchmark as b


ARCHIVE = b.ROOT / "results/7_conformite_supervisee/b2_developpement"


def test_b2_archive_integrity_without_training_or_generation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Le contrôle de l'archive ne doit ni générer ni entraîner")

    monkeypatch.setattr(b, "dealer_dataset", forbidden)
    monkeypatch.setattr(b, "GridSearchCV", forbidden)
    raw = (ARCHIVE / "benchmark.json").read_bytes()
    expected, filename = (ARCHIVE / "benchmark.sha256").read_text(encoding="utf-8").split()
    assert filename == "benchmark.json"
    assert hashlib.sha256(raw).hexdigest() == expected
    report = json.loads(raw)
    b.validate_report(report)
    assert len(report["candidates"]) == 19
    assert report["cv_fit_count"] == 95
    assert sum(len(row["fold_log_losses"]) for row in report["candidates"]) == 95
    assert sum(len(row["fold_train_log_losses"]) for row in report["candidates"]) == 95
    assert report["code"]["benchmark_sha256"] == hashlib.sha256(Path(b.__file__).read_bytes()).hexdigest()
    assert report["final_test_accessed"] is False
    assert report["final_models_refitted"] is False


def test_b2_actual_selections_do_not_depend_on_candidate_enumeration():
    report = json.loads((ARCHIVE / "benchmark.json").read_text(encoding="utf-8"))
    plan = b.load_protocol()
    rows = report["candidates"]
    for order in (list(reversed(rows)), rows[7:] + rows[:7]):
        assert b.select_models(order, plan) == report["selection"]
