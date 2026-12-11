"""B4 : aucune simulation réelle, aucun fit, archives publiées en lecture seule."""
from copy import deepcopy
import importlib
import json

import joblib
import numpy as np
import pytest
from sklearn.metrics import log_loss

from src.shoe import game
from src.supervised import benchmark as b
from src.supervised import final_evaluation as e
from src.supervised import final_fit as f


def forbidden(*args, **kwargs):
    raise AssertionError("Génération réelle, entraînement ou nouvel oracle interdits dans les tests B4")


@pytest.fixture(autouse=True)
def no_real_campaign(monkeypatch):
    for module, attribute in [(e, "dealer_dataset"), (game, "dealer_dataset"), (b, "dealer_dataset"),
                              (e, "exact_dealer"), (game, "exact_dealer"), (b, "GridSearchCV"),
                              (b.Pipeline, "fit"), (b.DummyClassifier, "fit"), (b.LogisticRegression, "fit"),
                              (b.CategoricalNB, "fit"), (b.HistGradientBoostingClassifier, "fit")]:
        monkeypatch.setattr(module, attribute, forbidden)


@pytest.fixture
def toy():
    X = np.tile([10, 3, 3, 3, 3, 3, 3, 3, 3, 3, 10], (12, 1)).astype(np.int64)
    X[:, 0] = np.tile(np.arange(1, 7), 2)
    y = np.tile(b.CLASSES, 2)
    p = np.full((len(y), 6), 1 / 6)
    return X, y, p


@pytest.mark.parametrize("defect", ["shape", "float", "upcard", "count", "total", "target", "classes", "n"])
def test_invalid_inputs(toy, defect):
    X, y, _ = toy
    n = len(y)
    if defect == "shape":
        X = X[:, :10]
    elif defect == "float":
        X = X.astype(float)
    elif defect == "upcard":
        X[0, 0] = 0
    elif defect == "count":
        X[0, 1] = 8
    elif defect == "total":
        X[0, 1:] = 0
    elif defect == "target":
        y[0] = 0
    elif defect == "classes":
        y[:] = 17
    else:
        n += 1
    with pytest.raises(ValueError):
        e.validate_test(X, y, n)


@pytest.mark.parametrize("defect", ["shape", "nan", "negative", "above_one", "sum"])
def test_invalid_probabilities(toy, defect):
    _, y, p = toy
    q = p.copy()
    if defect == "shape":
        p = p[:, :5]
    elif defect == "nan":
        p[0, 0] = np.nan
    elif defect == "negative":
        p[0, 0] = -.1
    elif defect == "above_one":
        p[0, 0] = 1.1
    else:
        p[0] = .2
    with pytest.raises(ValueError):
        e.metrics(y, p, q)
    with pytest.raises(ValueError):
        e.metrics(y, q, p)


def test_known_log_loss_kl_and_stand(toy):
    _, y, uniform = toy
    result = e.metrics(y, uniform, uniform)
    assert result["log_loss"] == pytest.approx(np.log(6))
    assert result["excess_kl"] == pytest.approx(0, abs=1e-14)
    assert result["stand_mae"] == result["stand_max"] == 0
    q = np.zeros_like(uniform)
    q[:, 0] = 1  # croupier 17
    p = np.zeros_like(uniform)
    p[:, 5] = 1  # BUST
    result = e.metrics(y, p, q)
    assert result["log_loss"] == pytest.approx(log_loss(y, p, labels=list(b.CLASSES)))
    assert result["excess_kl"] == pytest.approx(-np.log(e.EPS / (1 + 5 * e.EPS)))
    # Totaux 12..16 : écart 2 ; 17 : écart 1 ; 18..21 : écart 0.
    assert result["stand_mae"] == pytest.approx(1.1)
    assert result["stand_max"] == 2
    assert list(result["stand_mae_by_total"].values()) == [2] * 5 + [1] + [0] * 4
    assert result["calibration"]["22"][0]["bin"] == 9
    assert result["calibration"]["17"][0]["bin"] == 0
    assert sum(map(sum, result["confusion_counts"])) == len(y)


def test_class_order_checked(toy):
    X, _, p = toy

    class Model:
        classes_ = np.asarray(b.CLASSES)[::-1]

        def predict_proba(self, X):
            return p

    with pytest.raises(ValueError, match="Ordre des classes"):
        b.checked_probabilities(Model(), X)


def test_oracle_all_rows_and_no_subsampling(toy, monkeypatch):
    X, _, p = toy
    calls = []

    def fake(up, unseen):
        calls.append((up, unseen.copy()))
        return p[0]

    monkeypatch.setattr(e, "exact_dealer", fake)
    events = []
    np.testing.assert_array_equal(e._oracle(X, lambda *a, **k: events.append(k)), p)
    assert len(calls) == len(X) and events[-1]["rows"] == len(X)
    for i, (up, unseen) in enumerate(calls):
        assert up == X[i, 0]
        np.testing.assert_array_equal(unseen, X[i, 1:])


def test_existing_output_refused_before_any_access(monkeypatch, tmp_path):
    monkeypatch.setattr(e, "OUTPUT", tmp_path)
    monkeypatch.setattr(e, "preflight", forbidden)
    with pytest.raises(FileExistsError):
        e.execute()


def test_dirty_tree_refused(monkeypatch):
    monkeypatch.setattr(e, "_git", lambda *a: b" M tracked.py")
    with pytest.raises(ValueError, match="non propre"):
        e._production_code()


def test_changed_b3_rejected_before_loading(monkeypatch):
    monkeypatch.setattr(e, "_git", lambda *a: b"")
    monkeypatch.setattr(f, "sha256", lambda p: "0" * 64)
    monkeypatch.setattr(f, "verify_frozen", forbidden)
    with pytest.raises(ValueError, match="B3 différent"):
        e.preflight()


def test_modified_model_rejected_before_loading(toy, monkeypatch):
    X, _, _ = toy
    plan, report = f.load_references()
    manifest = json.loads(f.DEFAULT_MANIFEST.read_bytes())
    manifest["artifacts"]["baseline"]["sha256"] = "0" * 64
    monkeypatch.setattr(joblib, "load", forbidden)
    with pytest.raises(ValueError, match="modifié avant"):
        e._predict(X, manifest, plan, report, lambda *a, **k: None)


@pytest.fixture
def synthetic_run(toy, monkeypatch, tmp_path):
    X, y, p = toy
    plan, report = deepcopy(f.load_references())
    b3 = json.loads(f.DEFAULT_MANIFEST.read_bytes())
    runtime = b.verify_sources(plan)
    plan["final_test"]["n"] = len(y)
    refs = plan, report, b3, runtime
    code = {"commit": "a" * 40, "source": e.SOURCE, "sha256": f.sha256(e.ROOT / e.SOURCE), "tree_clean": True}
    monkeypatch.setattr(e, "OUTPUT", tmp_path / "b4")
    monkeypatch.setattr(e, "preflight", lambda: refs)
    monkeypatch.setattr(e, "_production_code", lambda: code)
    monkeypatch.setattr(e, "_committed", lambda *a: None)
    monkeypatch.setattr(e, "_git", lambda *a: b"")
    calls = []

    def generate(n, seed):
        assert (n, seed) == (len(y), 2026120702)
        calls.append("generate_artificial_fixture")
        return X, y

    def predict(a, *args):
        assert a is X
        calls.append("predict_artificial_fixture")
        return {name: p.copy() for name in e.FAMILIES}

    def figures(rows, output):
        for name in ("comparaison.png", "calibration.png"):
            (output / name).write_bytes(b"synthetic figure fixture")

    monkeypatch.setattr(e, "dealer_dataset", generate)
    monkeypatch.setattr(e, "_oracle", lambda a, progress: p.copy())
    monkeypatch.setattr(e, "_predict", predict)
    monkeypatch.setattr(e, "_figures", figures)
    return refs, calls


def test_synthetic_execution_once_archive_and_read_only_verification(synthetic_run, monkeypatch):
    refs, calls = synthetic_run
    result = e.execute()
    assert calls == ["generate_artificial_fixture", "predict_artificial_fixture"]
    assert result["campaign"] == e.STATES
    assert set(result["files"]) == set(e.FILES)
    monkeypatch.setattr(e, "dealer_dataset", forbidden)
    monkeypatch.setattr(e, "_oracle", forbidden)
    monkeypatch.setattr(e, "_predict", forbidden)
    assert e.verify_frozen() == result
    with pytest.raises(FileExistsError):
        e.execute()


@pytest.mark.parametrize("defect", ["metrics", "seed", "selection", "class_order", "source", "data", "file"])
def test_archive_tampering_detected(synthetic_run, defect):
    refs, _ = synthetic_run
    result = e.execute()
    if defect == "metrics":
        result["metrics"]["logistic"]["log_loss"] += .1
    elif defect == "seed":
        result["test"]["seed"] += 1
    elif defect == "selection":
        result = deepcopy(result)
        result["selection"]["benchmark_winner"] = "baseline"
    elif defect == "class_order":
        result["test"]["classes"].reverse()
    elif defect == "source":
        result["code"]["sha256"] = "0" * 64
    elif defect == "data":
        result["test"]["sha256_X_then_y_int64_le_C"] = "0" * 64
    else:
        (e.OUTPUT / "predictions.npz").write_bytes(b"modified")
    with pytest.raises(ValueError):
        e._verify_archive(e.OUTPUT, result, refs)


def test_interruption_preserves_consumption_and_never_retries(synthetic_run, monkeypatch):
    def stop(*args):
        raise KeyboardInterrupt("synthetic interruption")
    monkeypatch.setattr(e, "_oracle", stop)
    with pytest.raises(KeyboardInterrupt):
        e.execute()
    journal = json.loads((e.OUTPUT / "execution.json").read_bytes())
    assert journal["status"] == "failed" and journal["generation_count"] == 1
    assert (e.OUTPUT / "test.npz").exists()
    assert not (e.OUTPUT / "evaluation.json").exists()
    with pytest.raises(FileExistsError):
        e.execute()


def test_default_and_import_have_no_side_effects(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["final_evaluation"])
    monkeypatch.setattr(e, "execute", forbidden)
    monkeypatch.setattr(e, "verify_frozen", forbidden)
    e.main()
    assert "descriptif" in capsys.readouterr().out
    importlib.reload(e)


def test_published_results_read_only(monkeypatch):
    if not (e.OUTPUT / "evaluation.json").exists():
        assert not e.OUTPUT.exists()
        pytest.skip("B4 : implémentation seulement, test final non encore consommé")
    monkeypatch.setattr(e, "_oracle", forbidden)
    monkeypatch.setattr(e, "_predict", forbidden)
    result = e.verify_frozen()
    assert result["test"]["n"] == 20000
    assert result["campaign"]["model_fit_count"] == 0
