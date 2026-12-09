"""Contrôles techniques B1 : données artificielles, jamais le générateur réel."""
from copy import deepcopy
from itertools import permutations
import json
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import ParameterGrid

from src.shoe.models import Boosting, features
from src.supervised import benchmark as b
from src.supervised.constants import CLASSES


@pytest.fixture
def plan():
    return b.load_protocol()


@pytest.fixture(scope="module")
def small_data():
    # 252 lignes artificielles : domaines légaux, six classes déséquilibrées.
    # Aucun appel à dealer_dataset ; ces labels ne sont pas des issues simulées.
    rng = np.random.default_rng(7)
    y = np.repeat(CLASSES, [31, 37, 41, 43, 47, 53])
    X = np.column_stack([rng.integers(1, 11, len(y)), rng.integers(1, 4, (len(y), 9)),
                         rng.integers(5, 13, len(y))]).astype(np.int64)
    order = rng.permutation(len(y))
    return X[order], y[order]


def forbid(*args, **kwargs):
    raise AssertionError("Le benchmark réel et le test réservé ne doivent pas être générés en B1")


@pytest.fixture(autouse=True)
def no_real_generation(monkeypatch):
    monkeypatch.setattr(b, "dealer_dataset", forbid)


def test_parameters_come_from_frozen_protocol(plan):
    estimators = b.make_estimators(plan)
    assert set(estimators) == {"baseline", "logistic", "boosting", "naive_bayes"}
    for name in ("logistic", "boosting", "naive_bayes"):
        params = estimators[name].named_steps["classifier"].get_params()
        for key, value in plan[name]["fixed"].items():
            assert params[key] == value
    assert estimators["baseline"].named_steps["classifier"].strategy == "prior"
    assert len(ParameterGrid(plan["logistic"]["grid"])) == 5
    assert len(ParameterGrid(plan["boosting"]["grid"])) == 12
    assert plan["boosting"]["fixed"]["early_stopping"] is False
    assert plan["boosting"]["fixed"]["categorical_features"] == [0]
    assert plan["naive_bayes"]["fixed"]["min_categories"] == [10] + [5] * 9 + [17]
    assert plan["naive_bayes"]["fixed"]["alpha"] == 1


@pytest.mark.parametrize("family,columns", [("baseline", 11), ("naive_bayes", 11),
                                             ("logistic", 120), ("boosting", 12)])
def test_transformations_preserve_inputs_and_information(plan, small_data, family, columns):
    X, y = small_data
    original = X.copy()
    transform = b.make_estimators(plan)[family].named_steps["transform"]
    transformed = transform.fit_transform(X, y)
    assert transformed.shape == (len(y), columns)
    assert np.isfinite(transformed).all()
    np.testing.assert_array_equal(X, original)
    if family == "naive_bayes":
        np.testing.assert_array_equal(transformed[:, 0], X[:, 0] - 1)
        np.testing.assert_array_equal(transformed[:, 1:], X[:, 1:])
    if family == "logistic":
        np.testing.assert_array_equal(transformed, features(X))
    if family == "boosting":
        np.testing.assert_array_equal(transformed, Boosting._x(X))


@pytest.mark.parametrize("family", ["baseline", "logistic", "boosting", "naive_bayes"])
def test_estimators_accept_six_classes_and_produce_probabilities(plan, small_data, family):
    X, y = small_data
    estimator = b.make_estimators(plan)[family]
    # Premier candidat de la vraie grille, sur 252 lignes artificielles seulement.
    params = next(iter(ParameterGrid(plan.get(family, {}).get("grid", {}))))
    estimator.set_params(**{f"classifier__{k}": v for k, v in params.items()})
    estimator.fit(X, y)
    assert tuple(estimator.classes_) == CLASSES
    p = b.checked_probabilities(estimator, X[:9])
    assert p.shape == (9, 6)
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert b.negative_log_loss(estimator, X, y) <= 0


def test_naive_bayes_handles_legal_categories_absent_from_training(plan, small_data):
    X, y = small_data
    train = X.copy()
    train[:, 1] = 2
    test = train[:1].copy()
    test[:, 1] = 0
    estimator = b.make_estimators(plan)["naive_bayes"].fit(train, y)
    assert np.all(b.checked_probabilities(estimator, test) > 0)
    np.testing.assert_allclose(estimator.named_steps["classifier"].class_log_prior_,
                               np.log([np.mean(y == k) for k in CLASSES]))


def test_baseline_uses_only_training_fold_class_proportions(plan, small_data):
    X, y = small_data
    global_prior = np.array([np.mean(y == k) for k in CLASSES])
    differs_from_global = False
    for train, validation in b.make_folds(X, y, plan):
        estimator = b.make_estimators(plan)["baseline"].fit(X[train], y[train])
        prior = np.array([np.mean(y[train] == k) for k in CLASSES])
        expected = np.tile(prior, (len(validation), 1))
        np.testing.assert_allclose(b.checked_probabilities(estimator, X[validation]), expected)
        differs_from_global |= not np.allclose(prior, global_prior)
    assert differs_from_global, "Les données de test doivent exposer la fuite via les proportions globales"


def test_fold_partition_is_reproducible_stratified_and_disjoint(plan, small_data):
    X, y = small_data
    first, second = b.make_folds(X, y, plan), b.make_folds(X, y, plan)
    assert len(first) == 5
    coverage = np.zeros(len(y), dtype=int)
    for (train, validation), (t2, v2) in zip(first, second, strict=True):
        np.testing.assert_array_equal(train, t2)
        np.testing.assert_array_equal(validation, v2)
        assert not train.flags.writeable and not validation.flags.writeable
        assert not set(train).intersection(validation)
        assert set(train).union(validation) == set(range(len(y)))
        coverage[validation] += 1
    np.testing.assert_array_equal(coverage, 1)
    assert np.max(np.ptp([[np.sum(y[v] == k) for k in CLASSES] for _, v in first], axis=0)) <= 1


@pytest.mark.parametrize("defect", ["overlap", "duplicate", "missing_validation", "out_of_range"])
def test_bad_folds_fail_before_any_fit(plan, small_data, monkeypatch, defect):
    X, y = small_data
    folds = [(t.copy(), v.copy()) for t, v in b.make_folds(X, y, plan)]
    if defect == "overlap":
        folds[0][0][0] = folds[0][1][0]
    elif defect == "duplicate":
        folds[0][1][0] = folds[0][1][1]
    elif defect == "missing_validation":
        folds[1] = folds[0]
    else:
        folds[0][1][0] = len(y)
    monkeypatch.setattr(b, "GridSearchCV", forbid)
    with pytest.raises(ValueError):
        b.run_development_cv(X, y, plan, folds)


def test_missing_class_fails_before_fit(plan, small_data):
    X, y = small_data
    keep = y != 22
    with pytest.raises(ValueError):
        b.make_folds(X[keep], y[keep], plan)


def test_wrong_class_order_rejected():
    fake = SimpleNamespace(classes_=list(reversed(CLASSES)), predict_proba=forbid)
    with pytest.raises(ValueError, match="Ordre des classes"):
        b.checked_probabilities(fake, np.ones((3, 11)))


@pytest.mark.parametrize("p", [np.full((2, 6), np.nan), np.ones((2, 6)),
                              np.ones((2, 5)), np.tile([-1, 1, 1, 0, 0, 0], (2, 1))])
def test_invalid_probabilities_rejected(p):
    fake = SimpleNamespace(classes_=CLASSES, predict_proba=lambda X: p)
    with pytest.raises(ValueError):
        b.checked_probabilities(fake, np.ones((2, 11)))


def candidate(family, loss, **params):
    return {"family": family, "mean_log_loss": loss, "params": params}


def test_tolerance_is_anchored_to_global_minimum_not_pairwise(plan):
    rows = [candidate("logistic", 1, C=100), candidate("logistic", 1 + .75e-12, C=1),
            candidate("logistic", 1 + 1.5e-12, C=.01)]
    for order in permutations(rows):
        assert b.select_configuration("logistic", order, plan)["params"] == {"C": 1}


def test_tolerance_boundary_inclusive_and_outside_excluded(plan):
    eps = plan["selection"]["tie_absolute_tolerance"]
    rows = [candidate("logistic", 0, C=100), candidate("logistic", eps, C=1),
            candidate("logistic", np.nextafter(eps, np.inf), C=.01)]
    for order in permutations(rows):
        assert b.select_configuration("logistic", order, plan)["params"] == {"C": 1}


def test_boosting_tie_breaks_by_numeric_tuple_not_grid_enumeration(plan):
    expected = dict(max_iter=20, max_leaf_nodes=31, l2_regularization=1.)
    rows = [candidate("boosting", 1, **expected),
            candidate("boosting", 1, max_iter=60, max_leaf_nodes=15, l2_regularization=0.)]
    for order in permutations(rows):
        assert b.select_configuration("boosting", order, plan)["params"] == expected


def representatives(losses):
    return [candidate("baseline", losses[0]), candidate("naive_bayes", losses[1]),
            candidate("logistic", losses[2], C=1.),
            candidate("boosting", losses[3], max_iter=20, max_leaf_nodes=15, l2_regularization=0.)]


@pytest.mark.parametrize("losses,global_winner,shap", [
    ([1., 1.1, 1.2, 1.3], "baseline", "naive_bayes"),
    ([1., 1., 1., 1.], "baseline", "naive_bayes"),
    ([1.2, 1.1, 1., 1.3], "logistic", "logistic"),
])
def test_two_selections_are_permutation_invariant(plan, losses, global_winner, shap):
    for rows in permutations(representatives(losses)):
        result = b.select_models(rows, plan)
        assert result["benchmark_winner"] == global_winner
        assert result["shap_model"] == shap
        assert result["baseline_won"] == (global_winner == "baseline")
        assert result["selection_source"] == "development_cv_only"


@pytest.mark.parametrize("loss", [np.nan, np.inf, -np.inf])
def test_nonfinite_loss_is_not_silently_excluded(plan, loss):
    with pytest.raises(ValueError):
        b.select_configuration("logistic", [candidate("logistic", 1, C=1),
                                            candidate("logistic", loss, C=10)], plan)


def test_incomplete_candidates_rejected(plan):
    with pytest.raises(ValueError):
        b.select_configuration("baseline", [], plan)
    with pytest.raises(ValueError):
        b.select_models(representatives([1., 1., 1., 1.])[:3], plan)


def test_toy_search_uses_identical_folds_and_records_scores_and_times(plan, small_data, monkeypatch):
    X, y = small_data
    # Réductions uniquement en mémoire pour le test technique, jamais dans le JSON.
    toy = deepcopy(plan)
    toy["logistic"]["grid"] = {"C": [.01, 1.]}
    toy["logistic"]["candidates"] = 2
    toy["boosting"]["grid"] = {"max_iter": [1, 2], "max_leaf_nodes": [3], "l2_regularization": [0.]}
    toy["boosting"]["candidates"] = 2
    folds = b.make_folds(X, y, toy)
    real_search = b.GridSearchCV
    seen = []

    def spy(estimator, grid, **kwargs):
        assert kwargs["cv"] is folds
        assert kwargs["refit"] is False
        seen.append(kwargs["cv"])
        return real_search(estimator, grid, **kwargs)

    monkeypatch.setattr(b, "GridSearchCV", spy)
    rows, elapsed = b._search_candidates(X, y, toy, folds)
    assert len(seen) == 4
    assert len(rows) == 6 and elapsed >= 0
    assert "benchmark_winner" in b.select_models(rows, toy)
    for row in rows:
        assert "final_test_accessed" not in row and "provenance_verified" not in row
        assert len(row["fold_log_losses"]) == len(row["fold_train_log_losses"]) == 5
        assert row["mean_log_loss"] == pytest.approx(np.mean(row["fold_log_losses"]))
        assert row["std_log_loss"] == pytest.approx(np.std(row["fold_log_losses"]))
        assert row["mean_fit_time"] >= 0 and row["mean_score_time"] >= 0
    baseline = next(r for r in rows if r["family"] == "baseline")
    for i, (train, validation) in enumerate(folds):
        prior = np.array([np.mean(y[train] == k) for k in CLASSES])
        assert baseline["fold_log_losses"][i] == pytest.approx(-np.log(prior[y[validation] - 17]).mean())
    assert b.load_protocol() == plan, "Le protocole figé doit rester intact"


def test_convergence_warning_stops_selection(plan, small_data, monkeypatch):
    X, y = small_data

    class WarningSearch:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self, X, y):
            warnings.warn("non-convergence de test", ConvergenceWarning)

    monkeypatch.setattr(b, "GridSearchCV", WarningSearch)
    with pytest.raises(ConvergenceWarning):
        b._search_candidates(X, y, plan, b.make_folds(X, y, plan))


@pytest.mark.parametrize("bad_hash", [None, "data", "folds"])
def test_prepare_development_never_requests_reserved_test(plan, small_data, monkeypatch, bad_hash):
    X, y = small_data
    toy = deepcopy(plan)
    toy["development"]["n"] = len(y)
    folds = b.make_folds(X, y, toy)
    profile = toy["data_audit"]["profile"]
    profile["sha256_X_then_y_int64_le_C"] = b.array_digest(X, y) if bad_hash != "data" else "stale"
    profile["fold_ids_sha256_int64_le_C"] = b.array_digest(b.validate_folds(X, y, folds, toy))
    if bad_hash == "folds":
        profile["fold_ids_sha256_int64_le_C"] = "stale"
    calls = []

    def fake_generator(n, seed):
        assert n == len(y) and seed == toy["development"]["seed"]
        assert seed != toy["final_test"]["seed"]
        calls.append((n, seed))
        return X, y

    monkeypatch.setattr(b, "dealer_dataset", fake_generator)
    # Substitution de la lecture de référence limitée au test, aucune option du benchmark.
    monkeypatch.setattr(b, "load_protocol", lambda: deepcopy(toy))
    if bad_hash:
        with pytest.raises(ValueError, match="Empreinte"):
            b.prepare_development(toy)
    else:
        a, c, _ = b.prepare_development(toy)
        np.testing.assert_array_equal(a, X)
        np.testing.assert_array_equal(c, y)
    assert calls == [(len(y), toy["development"]["seed"])]


def test_cli_is_description_only(plan, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["benchmark"])
    monkeypatch.setattr(b, "GridSearchCV", forbid)
    monkeypatch.setattr(b, "make_folds", forbid)
    monkeypatch.setattr(b, "archive_development", forbid)
    b.main()
    output = json.loads(capsys.readouterr().out)
    assert output["mode"] == "description_only_no_execution"
    assert output["budget"] == plan["execution_budget"]


def test_reused_test_seed_rejected(plan):
    plan["development"]["seed"] = plan["final_test"]["seed"]
    with pytest.raises(ValueError, match="Graines"):
        b.make_estimators(plan)


def test_invalid_data_rejected_before_search(plan, small_data, monkeypatch):
    X, y = small_data
    folds = b.make_folds(X, y, plan)
    wrong = X.copy()
    wrong[0, 1:] = 0
    monkeypatch.setattr(b, "GridSearchCV", forbid)
    with pytest.raises(ValueError):
        b.run_development_cv(wrong, y, plan, folds)


@pytest.mark.parametrize("rewrite_profile", [False, True])
def test_public_benchmark_rejects_synthetic_data_even_with_forged_plan(
        plan, small_data, monkeypatch, rewrite_profile):
    X, y = small_data
    folds = b.make_folds(X, y, plan)
    if rewrite_profile:
        plan["development"]["n"] = len(y)
        profile = plan["data_audit"]["profile"]
        profile["sha256_X_then_y_int64_le_C"] = b.array_digest(X, y)
        profile["fold_ids_sha256_int64_le_C"] = b.array_digest(b.validate_folds(X, y, folds, plan))
    monkeypatch.setattr(b, "_search_candidates", forbid)
    monkeypatch.setattr(b, "GridSearchCV", forbid)
    with pytest.raises(ValueError, match="Phase A"):
        b.run_development_cv(X, y, plan, folds)
    if rewrite_profile:
        with pytest.raises(ValueError, match="Phase A"):
            b.prepare_development(plan)


@pytest.fixture
def reference_stub(plan, small_data, monkeypatch):
    """Remplacer l'I/O de référence dans le test seulement, sans désactiver les contrôles.

    Aucun flag, argument ou chemin alternatif dans run_development_cv/archive_development.
    Les vrais SHA256 des tableaux artificiels et des plis restent effectivement vérifiés.
    """
    X, y = small_data
    reference = deepcopy(plan)
    reference["development"]["n"] = len(y)
    folds = b.make_folds(X, y, reference)
    profile = reference["data_audit"]["profile"]
    profile["sha256_X_then_y_int64_le_C"] = b.array_digest(X, y)
    profile["fold_ids_sha256_int64_le_C"] = b.array_digest(b.validate_folds(X, y, folds, reference))
    monkeypatch.setattr(b, "load_protocol", lambda: deepcopy(reference))
    return reference, folds


@pytest.mark.parametrize("defect", ["X", "y", "row_order", "folds", "plan"])
def test_reference_mismatch_rejected_before_search(reference_stub, small_data, monkeypatch, defect):
    reference, folds = reference_stub
    plan = deepcopy(reference)
    X, y = (a.copy() for a in small_data)
    if defect == "X":
        X[0, -1] += 1
    elif defect == "y":
        # Échanger deux labels différents en conservant toutes les classes dans chaque pli.
        i, j = folds[0][1][:2]
        j = next(k for k in folds[0][1] if y[k] != y[i])
        y[i], y[j] = y[j], y[i]
    elif defect == "row_order":
        X, y = X[::-1], y[::-1]
        folds = b.make_folds(X, y, plan)
    elif defect == "folds":
        folds = tuple(reversed(folds))
    else:
        plan["logistic"]["grid"]["C"][0] = .02
    monkeypatch.setattr(b, "_search_candidates", forbid)
    monkeypatch.setattr(b, "GridSearchCV", forbid)
    with pytest.raises(ValueError, match="Phase A"):
        b.run_development_cv(X, y, plan, folds)


@pytest.fixture
def verified_report(reference_stub, small_data, monkeypatch):
    plan, folds = reference_stub
    calls = []

    def fake_search(X, y, plan, folds):
        calls.append(True)
        return representatives([1., 1.1, 1.2, 1.3]), 0.

    # Le test de l'enveloppe publique ne lance aucun fit : le moteur est testé séparément.
    monkeypatch.setattr(b, "_search_candidates", fake_search)
    report = b.run_development_cv(*small_data, plan, folds)
    assert calls == [True]
    assert report["provenance_verified"] is True
    assert report["development"]["matches_phase_a"] is True
    assert report["final_test_accessed"] is False
    assert report["final_models_refitted"] is False
    return report


def test_verified_report_archived_once(verified_report, tmp_path):
    output = tmp_path / "reference-stub-results"
    b.archive_development(verified_report, output)
    assert json.loads((output / "benchmark.json").read_text(encoding="utf-8")) == verified_report
    with pytest.raises(FileExistsError):
        b.archive_development(verified_report, output)


@pytest.mark.parametrize("defect", ["flag", "provenance", "missing_provenance", "n", "data_hash",
                                   "fold_hash", "fold_ids", "fractional_ids", "protocol", "settings", "test"])
def test_archive_rechecks_reference_before_creating_directory(verified_report, tmp_path, defect):
    report = deepcopy(verified_report)
    if defect == "flag":
        report["development"]["matches_phase_a"] = False
    elif defect == "provenance":
        report["provenance_verified"] = False
    elif defect == "missing_provenance":
        del report["provenance_verified"]
    elif defect == "n":
        report["development"]["n"] -= 1
    elif defect == "data_hash":
        report["development"]["sha256_X_then_y_int64_le_C"] = "forged"
    elif defect == "fold_hash":
        report["splits"]["sha256_int64_le_C"] = "forged"
    elif defect == "fold_ids":
        report["splits"]["fold_ids"][0] = (report["splits"]["fold_ids"][0] + 1) % 5
    elif defect == "fractional_ids":
        report["splits"]["fold_ids"][0] += .1
    elif defect == "protocol":
        report["protocol_sha256_canonical_json"] = "forged"
    elif defect == "settings":
        report["splits"]["settings"]["random_state"] += 1
    else:
        report["final_test_accessed"] = True
    output = tmp_path / "invalid-results"
    with pytest.raises(ValueError, match="archivage refusé"):
        b.archive_development(report, output)
    assert not output.exists()


def test_synthetic_report_cannot_be_archived_against_real_reference(verified_report, plan, monkeypatch, tmp_path):
    # Rétablir la vraie référence : même les drapeaux True du rapport ne suffisent pas.
    monkeypatch.setattr(b, "load_protocol", lambda: deepcopy(plan))
    output = tmp_path / "not-scientific"
    with pytest.raises(ValueError, match="archivage refusé"):
        b.archive_development(verified_report, output)
    assert not output.exists()
