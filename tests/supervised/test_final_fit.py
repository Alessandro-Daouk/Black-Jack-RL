"""B3 technique : données artificielles seulement ; archive réelle en lecture seule."""
from copy import deepcopy
import json
import subprocess
import warnings

import joblib
import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from src.supervised import benchmark as b
from src.supervised import final_fit as f


def forbidden(*args, **kwargs):
    raise AssertionError("Aucune campagne réelle, aucun générateur ni GridSearchCV dans les tests B3")


@pytest.fixture(autouse=True)
def no_real_campaign(monkeypatch):
    monkeypatch.setattr(b, "dealer_dataset", forbidden)
    monkeypatch.setattr(b, "GridSearchCV", forbidden)


@pytest.fixture
def references():
    return f.load_references()


def test_real_references_and_selected_parameters(references):
    plan, report = references
    models = f.selected_estimators(plan, report)
    assert models["baseline"].named_steps["classifier"].strategy == "prior"
    assert models["naive_bayes"].named_steps["classifier"].alpha == 1
    logistic = models["logistic"].named_steps["classifier"]
    assert (logistic.C, logistic.max_iter, logistic.tol, logistic.solver) == (10, 5000, 1e-8, "lbfgs")
    boosting = models["boosting"].named_steps["classifier"]
    assert (boosting.max_iter, boosting.max_leaf_nodes, boosting.l2_regularization) == (60, 15, 1)
    assert boosting.random_state == 2026120704


def test_changed_selection_rejected(references):
    plan, report = references
    report["selection"]["configurations"]["logistic"]["params"]["C"] = 100
    with pytest.raises(ValueError, match="sélections B2"):
        f.selected_estimators(plan, report)


def test_changed_b2_hash_rejected_before_parsing(monkeypatch, tmp_path):
    path = tmp_path / "benchmark.json"
    path.write_text("not JSON", encoding="utf-8")
    monkeypatch.setattr(f, "B2_PATH", path)
    with pytest.raises(ValueError, match="Empreinte B2"):
        f.load_references()


@pytest.fixture
def toy_bundle(references, monkeypatch, tmp_path):
    plan, report = deepcopy(references)
    runtime = b.verify_sources(plan)
    rng = np.random.default_rng(77)
    y = np.tile(b.CLASSES, 16)
    X = np.column_stack([rng.integers(1, 11, len(y)), rng.integers(1, 4, (len(y), 9)),
                         rng.integers(5, 13, len(y))]).astype(np.int64)
    plan["development"]["n"] = len(y)
    report["development"]["sha256_X_then_y_int64_le_C"] = b.array_digest(X, y)
    monkeypatch.setattr(f, "ROOT", tmp_path)
    # Substitutions pytest uniquement, aucun paramètre permissif dans l'API scientifique.
    monkeypatch.setattr(f, "load_references", lambda: (deepcopy(plan), deepcopy(report)))
    monkeypatch.setattr(b, "verify_sources", lambda p: deepcopy(runtime))
    monkeypatch.setattr(f, "_production_code", lambda: {"commit": "a" * 40, "tracked_tree_clean": True,
                                                      "sources_sha256": f._source_hashes()})
    calls = []

    def fake_prepare(p):
        assert p["development"]["seed"] == 2026120701
        calls.append("prepare_development")
        return X, y, ()

    monkeypatch.setattr(b, "prepare_development", fake_prepare)
    models, results = tmp_path / "models", tmp_path / "results"
    return plan, report, X, y, models, results, calls


@pytest.fixture
def saved_toy(toy_bundle):
    plan, report, X, y, models, results, calls = toy_bundle
    manifest = f.execute(models, results)
    assert calls == ["prepare_development"]
    return manifest, plan, report, models, results


def test_four_tiny_fits_once_and_reload(toy_bundle, monkeypatch):
    plan, report, X, y, models, results, calls = toy_bundle
    original = b.Pipeline.fit
    fits = []

    def spy(self, a, c, **kwargs):
        assert a is X and c is y and len(c) == 96
        fits.append(type(self.named_steps["classifier"]).__name__)
        return original(self, a, c, **kwargs)

    monkeypatch.setattr(b.Pipeline, "fit", spy)
    manifest = f.execute(models, results)
    assert len(fits) == len(set(fits)) == 4
    assert manifest["final_fit_count"] == 4
    assert manifest["campaign"] == f.STATES
    assert manifest["classes"] == list(b.CLASSES)
    for family, item in manifest["artifacts"].items():
        assert item["sha256"] == f.sha256(models / f.FILENAMES[family])
        assert item["reload_verified"] is True
        assert item["max_abs_reload_difference"] <= 1e-12
    baseline = joblib.load(models / "baseline.joblib")
    np.testing.assert_allclose(baseline.predict_proba(X)[0], [np.mean(y == k) for k in b.CLASSES])
    monkeypatch.setattr(b, "prepare_development", forbidden)
    monkeypatch.setattr(b.Pipeline, "fit", forbidden)
    f._verify_bundle(manifest, plan, report)


@pytest.mark.parametrize("defect", ["classes", "selection", "params", "fixed", "seed", "data", "test",
                                   "runtime", "fit_count", "path", "tolerance", "size"])
def test_manifest_alterations_rejected_before_loading(saved_toy, monkeypatch, defect):
    manifest, plan, report, _, _ = saved_toy
    wrong = deepcopy(manifest)
    if defect == "classes":
        wrong["classes"].reverse()
    elif defect == "selection":
        wrong["selection"]["benchmark_winner"] = "boosting"
    elif defect == "params":
        wrong["artifacts"]["logistic"]["estimator_params"]["C"] = 100
    elif defect == "fixed":
        wrong["artifacts"]["naive_bayes"]["fixed_params"]["alpha"] = .5
    elif defect == "seed":
        wrong["development"]["seed"] = 2026120702
    elif defect == "data":
        wrong["development"]["sha256"] = "0" * 64
    elif defect == "test":
        wrong["campaign"]["final_test_generated"] = True
    elif defect == "runtime":
        wrong["runtime_provenance"]["dependencies"]["numpy"] = "0"
    elif defect == "fit_count":
        wrong["artifacts"]["baseline"]["fit_count"] = 2
    elif defect == "path":
        wrong["artifacts"]["baseline"]["path"] = "../baseline.joblib"
    elif defect == "tolerance":
        wrong["verification"]["atol"] = .1
    else:
        wrong["verification"]["n"] -= 1
    monkeypatch.setattr(joblib, "load", forbidden)
    with pytest.raises(ValueError):
        f._verify_bundle(wrong, plan, report)


def test_changed_artifact_rejected_before_any_deserialization(saved_toy, monkeypatch):
    manifest, plan, report, models, _ = saved_toy
    path = models / "boosting.joblib"
    path.write_bytes(path.read_bytes() + b"changed")
    monkeypatch.setattr(joblib, "load", forbidden)
    with pytest.raises(ValueError, match="SHA256"):
        f._verify_bundle(manifest, plan, report)


def test_changed_pipeline_parameters_and_class_order_rejected(saved_toy):
    manifest, plan, report, models, _ = saved_toy
    expected = f._selected_estimators(plan, report)["logistic"]
    model = joblib.load(models / "logistic.joblib")
    with np.load(f.ROOT / manifest["verification"]["path"], allow_pickle=False) as probe:
        X = probe["X"]
        model.named_steps["classifier"].C = 100
        with pytest.raises(ValueError, match="Paramètres"):
            f._check_pipeline(model, expected, X)
        model.named_steps["classifier"].C = 10
        model.named_steps["classifier"].classes_ = model.classes_[::-1]
        with pytest.raises(ValueError, match="Ordre des classes"):
            f._check_pipeline(model, expected, X)


def test_existing_directory_refused_before_generation(toy_bundle, monkeypatch):
    _, _, _, _, models, results, _ = toy_bundle
    models.mkdir()
    monkeypatch.setattr(b, "prepare_development", forbidden)
    with pytest.raises(FileExistsError):
        f.execute(models, results)
    assert not results.exists()


def test_dirty_code_rejected_before_outputs_or_generation(monkeypatch, tmp_path):
    monkeypatch.setattr(f, "ROOT", tmp_path)
    monkeypatch.setattr(f, "_git", lambda *a: b" M src/supervised/final_fit.py")
    monkeypatch.setattr(b, "prepare_development", forbidden)
    with pytest.raises(ValueError, match="non propre"):
        f.execute(tmp_path / "models", tmp_path / "results")
    assert not (tmp_path / "models").exists()
    assert not (tmp_path / "results").exists()


def test_undeclared_code_rejected_before_training(monkeypatch):
    def fake_git(*args):
        return b"" if args[0] == "status" else b"other committed source"
    monkeypatch.setattr(f, "_git", fake_git)
    with pytest.raises(ValueError, match="doit être commité"):
        f._production_code()


def test_convergence_error_preserved_no_automatic_retry(toy_bundle, monkeypatch):
    _, _, _, _, models, results, _ = toy_bundle
    calls = []

    def failing_fit(*args, **kwargs):
        calls.append(True)
        warnings.warn("synthetic convergence failure", ConvergenceWarning)

    monkeypatch.setattr(b.Pipeline, "fit", failing_fit)
    with pytest.raises(ConvergenceWarning):
        f.execute(models, results)
    assert calls == [True]
    state = json.loads((results / "execution.json").read_bytes())
    assert state["status"] == "failed" and state["error_type"] == "ConvergenceWarning"
    assert not (results / "selection.json").exists()
    with pytest.raises(FileExistsError):
        f.execute(models, results)


def test_manifest_and_checksum_rewrite_cannot_bypass_git(saved_toy):
    manifest, _, _, _, results = saved_toy

    def git(*args):
        subprocess.run(["git", *args], cwd=f.ROOT, check=True, capture_output=True)

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=B3 test", "-c", "user.email=test@example.invalid", "commit", "-qm", "freeze toy only")
    path = results / "selection.json"
    f.verify_frozen(path)
    manifest["artifacts"]["baseline"]["fit_seconds"] += 1
    path.write_bytes(f._json_bytes(manifest))
    path.with_suffix(".sha256").write_text(f.sha256(path) + "  selection.json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="version figée dans Git"):
        f.verify_frozen(path)


def test_default_cli_never_runs(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["final_fit"])
    monkeypatch.setattr(f, "execute", forbidden)
    monkeypatch.setattr(b, "prepare_development", forbidden)
    f.main()
    assert "descriptif" in capsys.readouterr().out


def test_import_has_no_campaign_side_effect(monkeypatch):
    import importlib
    monkeypatch.setattr(b, "prepare_development", forbidden)
    importlib.reload(f)


@pytest.mark.parametrize("argv", [["--execute"], ["--models-dir", "unused"],
                                  ["--execute", "--verify"], ["--verify", "--models-dir", "unused"]])
def test_invalid_cli_does_not_run(monkeypatch, argv):
    monkeypatch.setattr("sys.argv", ["final_fit", *argv])
    monkeypatch.setattr(f, "execute", forbidden)
    with pytest.raises(SystemExit):
        f.main()


def test_published_b3_read_only(monkeypatch):
    # Avant le premier commit d'artefacts : absence explicite, aucun entraînement de remplacement.
    if not f.DEFAULT_MANIFEST.exists():
        assert not (b.ROOT / "models/supervised/b3_final").exists()
        pytest.skip("B3 : code seulement, artefacts non encore produits")
    monkeypatch.setattr(b, "prepare_development", forbidden)
    monkeypatch.setattr(b.Pipeline, "fit", forbidden)
    manifest = f.verify_frozen()
    assert manifest["development"]["n"] == 100000
    assert len(manifest["artifacts"]) == manifest["final_fit_count"] == 4
