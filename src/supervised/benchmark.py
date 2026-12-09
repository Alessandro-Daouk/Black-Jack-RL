"""Benchmark supervisé en sabot fini, piloté par le protocole figé de Phase A.

Exécuter ce module décrit seulement le plan : aucune simulation, aucun fit, aucune
écriture. Après autorisation B2, l'appel explicite à prepare_development(plan),
puis run_development_cv(X, y, plan, folds) prépare les mesures de développement.
archive_development(report, output) peut ensuite les archiver dans un dossier neuf.
Ces fonctions ne génèrent jamais le test réservé, ne réajustent pas de modèle final
et ne chargent pas les agents RL. Le point d'entrée scientifique refuse toute donnée
ou tout plan différent de la référence de Phase A, avant tout entraînement.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import warnings

import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from src.shoe.game import DECK, dealer_dataset
from src.shoe.models import Boosting, features
from .constants import CLASSES
from .values import validate_probabilities

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "results/7_conformite_supervisee/protocole.json"
# Ordres sémantiques de départage, pas les valeurs des grilles (lues dans le JSON).
PARAMETER_ORDER = {"baseline": (), "naive_bayes": (), "logistic": ("C",),
                   "boosting": ("max_iter", "max_leaf_nodes", "l2_regularization")}


def load_protocol(path=DEFAULT_PROTOCOL):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_protocol(plan)
    return plan


def validate_protocol(plan):
    """Refuser les changements incompatibles plutôt que les ignorer silencieusement."""
    if plan["classes"] != list(CLASSES) or plan["primary_metric"] != "log_loss":
        raise ValueError("Classes ou métrique incompatibles avec le benchmark.")
    if plan["cv"]["method"] != "StratifiedKFold" or not plan["cv"]["shuffle"]:
        raise ValueError("Validation stratifiée mélangée requise.")
    if plan["search"]["refit"] is not False or plan["search"]["scoring"] != "neg_log_loss":
        raise ValueError("La recherche requiert refit=False et neg_log_loss.")
    if plan["search"]["error_score"] != "raise" or plan["search"]["n_jobs"] != 1:
        raise ValueError("Recherche séquentielle avec arrêt sur erreur requise.")
    selection = plan["selection"]
    if (set(selection["benchmark_winner_candidates"]) != set(PARAMETER_ORDER)
            or set(selection["shap_model_candidates"]) != set(PARAMETER_ORDER) - {"baseline"}
            or sorted(selection["family_tie_order"]) != sorted(PARAMETER_ORDER)
            or sorted(selection["shap_family_tie_order"]) != sorted(set(PARAMETER_ORDER) - {"baseline"})):
        raise ValueError("Familles de sélection incompatibles.")
    tolerance = selection["tie_absolute_tolerance"]
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolérance de départage invalide.")
    seeds = [plan["development"]["seed"], plan["final_test"]["seed"],
             plan["cv"]["random_state"], plan["estimator_seed"]]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Graines de développement, test, plis et estimateurs distinctes requises.")
    for family in ("logistic", "boosting"):
        if (set(plan[family]["grid"]) != set(PARAMETER_ORDER[family])
                or len(ParameterGrid(plan[family]["grid"])) != plan[family]["candidates"]):
            raise ValueError("Grille incompatible avec le protocole.")


def validate_inputs(X, y=None):
    """Domaines du générateur à un jeu ; les états répétés sont autorisés."""
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != len(DECK) + 1 or not len(X) or X.dtype.kind not in "iu":
        raise ValueError("X doit être une matrice entière non vide à onze colonnes.")
    up, unseen = X[:, 0], X[:, 1:]
    if np.any((up < 1) | (up > len(DECK))) or np.any((unseen < 0) | (unseen > DECK)):
        raise ValueError("Carte visible ou comptes hors domaine.")
    n = unseen.sum(axis=1)
    if np.any((n < 14) | (n > 49)) or np.any(unseen[np.arange(len(X)), up - 1] > DECK[up - 1] - 1):
        raise ValueError("Composition incompatible avec le générateur et la carte retirée.")
    if y is not None:
        y = np.asarray(y)
        if y.shape != (len(X),) or y.dtype.kind not in "iu" or not np.all(np.isin(y, CLASSES)):
            raise ValueError("Cibles entières 17..22 requises.")
    return X


def categorical_inputs(X):
    """Domaines finis connus : décaler seulement upcard, sans modifier l'appelant.

    Le lissage alpha et min_categories viennent du JSON : alpha=1 évite les zéros
    pour les modalités légales absentes d'un train. Aucun apprentissage global de
    catégories ; les comptes et les a priori de CategoricalNB sont ajustés par pli.
    """
    out = validate_inputs(X).copy()
    out[:, 0] -= 1
    return out


def make_estimators(plan):
    validate_protocol(plan)
    transforms = {"baseline": validate_inputs, "logistic": features,
                  "boosting": Boosting._x, "naive_bayes": categorical_inputs}
    classifiers = {
        "baseline": DummyClassifier(strategy=plan["baseline"]["strategy"]),
        "logistic": LogisticRegression(**plan["logistic"]["fixed"]),
        "boosting": HistGradientBoostingClassifier(**plan["boosting"]["fixed"]),
        "naive_bayes": CategoricalNB(**plan["naive_bayes"]["fixed"]),
    }
    return {name: Pipeline([("transform", FunctionTransformer(transforms[name])),
                            ("classifier", classifiers[name])])
            for name in plan["selection"]["benchmark_winner_candidates"]}


def array_digest(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.asarray(array, dtype="<i8").tobytes(order="C"))
    return digest.hexdigest()


def _protocol_digest(plan):
    return hashlib.sha256(json.dumps(
        plan, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _require_reference_plan(plan):
    # La référence vient du fichier figé, jamais des empreintes fournies par l'appelant.
    reference = load_protocol()
    if plan != reference:
        raise ValueError("Plan différent du protocole figé de Phase A.")
    return reference


def _verify_development(X, y, folds, plan):
    reference = _require_reference_plan(plan)
    fold_ids = validate_folds(X, y, folds, reference)
    profile = reference["data_audit"]["profile"]
    if (len(y) != reference["development"]["n"]
            or array_digest(X, y) != profile["sha256_X_then_y_int64_le_C"]):
        raise ValueError("Empreinte du développement différente de la Phase A.")
    if array_digest(fold_ids) != profile["fold_ids_sha256_int64_le_C"]:
        raise ValueError("Empreinte des plis différente de la Phase A.")
    return fold_ids


def validate_folds(X, y, folds, plan):
    """Chaque validation partitionne les lignes ; le train est son complément exact."""
    validate_inputs(X, y)
    if len(folds) != plan["cv"]["n_splits"]:
        raise ValueError("Nombre de plis incorrect.")
    coverage = np.zeros(len(y), dtype=int)
    fold_ids = np.full(len(y), -1, dtype=np.int64)
    class_counts = []
    for i, (train, validation) in enumerate(folds):
        for indices in (train, validation):
            if (indices.ndim != 1 or indices.dtype.kind not in "iu" or len(indices) == 0
                    or np.any(indices < 0) or np.any(indices >= len(y))
                    or len(np.unique(indices)) != len(indices)):
                raise ValueError("Indices de pli invalides ou dupliqués.")
            if not np.array_equal(np.unique(y[indices]), CLASSES):
                raise ValueError("Chaque train et validation doit couvrir les six classes.")
        if np.intersect1d(train, validation).size or len(train) + len(validation) != len(y):
            raise ValueError("Fuite train/validation ou complément incomplet.")
        coverage[validation] += 1
        fold_ids[validation] = i
        class_counts.append([int(np.sum(y[validation] == k)) for k in CLASSES])
    if not np.all(coverage == 1):
        raise ValueError("Les validations doivent former une partition complète des lignes.")
    if np.any(np.ptp(class_counts, axis=0) > 1):
        raise ValueError("Proportions de classes incompatibles avec une stratification.")
    return fold_ids


def make_folds(X, y, plan):
    validate_inputs(X, y)
    settings = plan["cv"]
    if min(np.sum(y == k) for k in CLASSES) < settings["n_splits"]:
        raise ValueError("Pas assez d'observations par classe pour les plis.")
    splitter = StratifiedKFold(**{k: settings[k] for k in ("n_splits", "shuffle", "random_state")})
    folds = tuple(splitter.split(X, y))
    validate_folds(X, y, folds, plan)
    for train, validation in folds:
        train.setflags(write=False)
        validation.setflags(write=False)
    return folds


def prepare_development(plan):
    """Génération EXPLICITE réservée à B2 ; vérifie les empreintes figées de Phase A.

    Aucun appel depuis le point d'entrée CLI. Ne génère jamais final_test.
    Les tests de cette fonction substituent un petit jeu synthétique au générateur.
    """
    _require_reference_plan(plan)
    profile = plan["data_audit"]["profile"]
    for name in ("src/shoe/game.py", "src/shoe/models.py", "uv.lock"):
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != profile["provenance"]["sources_sha256"][name]:
            raise ValueError(f"Source modifiée depuis la Phase A : {name}")
    settings = plan["development"]
    X, y = dealer_dataset(settings["n"], settings["seed"])
    folds = make_folds(X, y, plan)
    _verify_development(X, y, folds, plan)
    return X, y, folds


def checked_probabilities(estimator, X):
    if not np.array_equal(estimator.classes_, CLASSES):
        raise ValueError("Ordre des classes incompatible : 17,18,19,20,21,22 requis.")
    return validate_probabilities(estimator.predict_proba(X), (len(X), len(CLASSES)))


def negative_log_loss(estimator, X, y):
    """Même métrique que neg_log_loss, avec contrôles explicites de la sortie."""
    return -float(log_loss(y, checked_probabilities(estimator, X), labels=list(CLASSES)))


def _choose(candidates, tolerance, key):
    if not candidates or not all(np.isfinite(c["mean_log_loss"]) for c in candidates):
        raise ValueError("Candidats absents ou pertes non finies.")
    minimum = min(c["mean_log_loss"] for c in candidates)
    eligible = [c for c in candidates if c["mean_log_loss"] <= minimum + tolerance]
    return min(eligible, key=key)


def select_configuration(family, candidates, plan):
    """Comparer au minimum global avant le tri ; aucune dépendance à best_index_."""
    order = PARAMETER_ORDER[family]
    for candidate in candidates:
        if candidate["family"] != family or set(candidate["params"]) != set(order):
            raise ValueError("Famille ou paramètres incompatibles pour la sélection.")
        if not all(np.isfinite(v) for v in candidate["params"].values()):
            raise ValueError("Hyperparamètres numériques finis requis.")
    return _choose(candidates, plan["selection"]["tie_absolute_tolerance"],
                   lambda c: tuple(c["params"][k] for k in order))


def select_models(rows, plan):
    selection = plan["selection"]
    families = selection["benchmark_winner_candidates"]
    if set(r["family"] for r in rows) != set(families):
        raise ValueError("Les quatre familles sont requises pour la comparaison.")
    chosen = {name: select_configuration(name, [r for r in rows if r["family"] == name], plan)
              for name in families}

    def winner(names, order):
        return _choose([chosen[name] for name in names], selection["tie_absolute_tolerance"],
                       lambda c: order.index(c["family"]))["family"]

    global_winner = winner(families, selection["family_tie_order"])
    return {"configurations": chosen, "benchmark_winner": global_winner,
            "shap_model": winner(selection["shap_model_candidates"], selection["shap_family_tie_order"]),
            "baseline_won": global_winner == "baseline",
            "reporting_rule": selection["baseline_winner_reporting"], "selection_source": "development_cv_only"}


def _candidate_rows(family, results, n_splits):
    rows = []
    for i, params in enumerate(results["params"]):
        losses = [-float(results[f"split{k}_test_score"][i]) for k in range(n_splits)]
        train_losses = [-float(results[f"split{k}_train_score"][i]) for k in range(n_splits)]
        if not np.all(np.isfinite(losses + train_losses)):
            raise ValueError("Score non fini ; aucune sélection autorisée.")
        rows.append({"family": family, "params": {k.removeprefix("classifier__"): v for k, v in params.items()},
                     "fold_log_losses": losses, "mean_log_loss": float(np.mean(losses)),
                     "std_log_loss": float(np.std(losses, ddof=0)), "fold_train_log_losses": train_losses,
                     **{k: float(results[k][i]) for k in ("mean_fit_time", "std_fit_time",
                                                        "mean_score_time", "std_score_time")}})
    return rows


def _search_candidates(X, y, plan, folds):
    """Moteur technique privé : scores uniquement, aucune attestation de provenance.

    Les tests synthétiques appellent ce moteur sans produire de rapport scientifique.
    """
    validate_protocol(plan)
    validate_folds(X, y, folds, plan)
    estimators = make_estimators(plan)
    rows = []
    started = time.perf_counter()
    with threadpool_limits(limits=plan["execution_budget"]["threads_per_process"]), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for name, estimator in estimators.items():
            grid = {f"classifier__{k}": v for k, v in plan.get(name, {}).get("grid", {}).items()}
            search = GridSearchCV(estimator, grid, cv=folds, scoring=negative_log_loss,
                                  refit=plan["search"]["refit"], n_jobs=plan["search"]["n_jobs"],
                                  error_score=plan["search"]["error_score"], return_train_score=True)
            search.fit(X, y)
            rows.extend(_candidate_rows(name, search.cv_results_, len(folds)))
    return rows, time.perf_counter() - started


def run_development_cv(X, y, plan, folds):
    """CV exclusivement sur la référence vérifiée, sans export ni refit final.

    Empreintes du développement et des plis contrôlées AVANT toute recherche.
    Aucun mode permissif : les petites données techniques restent dans les tests.
    final_test_accessed=False concerne cet appel et ses données vérifiées, pas
    l'historique d'accès au test dans d'autres processus.
    Les pertes train servent au diagnostic, jamais à la sélection ; std_log_loss
    est descriptif (ddof=0), pas un intervalle de confiance (trains recouvrants).
    """
    fold_ids = _verify_development(X, y, folds, plan)
    dataset_hash = array_digest(X, y)
    folds_hash = array_digest(fold_ids)
    rows, wall_seconds = _search_candidates(X, y, plan, folds)
    return {"schema_version": 1, "stage": "development_cv_only", "protocol_id": plan["protocol_id"],
            "protocol_sha256_canonical_json": _protocol_digest(plan),
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__},
            "development": {"n": len(y), "sha256_X_then_y_int64_le_C": dataset_hash,
                            "matches_phase_a": True},
            "provenance_verified": True,
            "splits": {"settings": plan["cv"], "fold_ids": fold_ids.tolist(),
                       "sha256_int64_le_C": folds_hash,
                       "sizes": [{"train": len(t), "validation": len(v)} for t, v in folds]},
            "candidates": rows, "selection": select_models(rows, plan),
            "wall_seconds": wall_seconds,
            "final_test_accessed": False, "final_models_refitted": False}


def archive_development(report, output):
    """Archivage explicite en B2 ; dossier neuf obligatoire, aucun modèle sauvegardé."""
    reference = load_protocol()
    profile = reference["data_audit"]["profile"]
    try:
        development, splits = report["development"], report["splits"]
        fold_ids = np.asarray(splits["fold_ids"])
        conforms = (
            report["schema_version"] == 1 and report["stage"] == "development_cv_only"
            and report["protocol_id"] == reference["protocol_id"]
            and report["protocol_sha256_canonical_json"] == _protocol_digest(reference)
            and report["provenance_verified"] is True
            and report["final_test_accessed"] is False and report["final_models_refitted"] is False
            and development["matches_phase_a"] is True
            and development["n"] == reference["development"]["n"]
            and development["sha256_X_then_y_int64_le_C"] == profile["sha256_X_then_y_int64_le_C"]
            and splits["settings"] == reference["cv"]
            and splits["sha256_int64_le_C"] == profile["fold_ids_sha256_int64_le_C"]
            and fold_ids.shape == (development["n"],) and fold_ids.dtype.kind in "iu"
            and array_digest(fold_ids) == profile["fold_ids_sha256_int64_le_C"])
    except (KeyError, TypeError, ValueError):
        conforms = False
    if not conforms:
        raise ValueError("Rapport non conforme à la référence de Phase A ; archivage refusé.")
    # Sérialiser avant mkdir : une valeur non finie ne doit pas laisser de sortie partielle.
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "benchmark.json").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    plan = load_protocol(args.protocol)
    print(json.dumps({"mode": "description_only_no_execution", "protocol_id": plan["protocol_id"],
                      "development": plan["development"], "reserved_test": plan["final_test"],
                      "cv": plan["cv"], "budget": plan["execution_budget"],
                      "selection": plan["selection"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
