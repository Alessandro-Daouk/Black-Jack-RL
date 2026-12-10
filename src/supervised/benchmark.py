"""Benchmark supervisé en sabot fini, piloté par le protocole figé de Phase A.

Par défaut ce module décrit seulement le plan, sans simulation ni fit ni écriture.
--execute --output DOSSIER lance explicitement B2. L'appel à prepare_development(plan),
puis run_development_cv(X, y, plan, folds) prépare les mesures de développement.
archive_development(report, output) peut ensuite les archiver dans un dossier neuf.
Ces fonctions ne génèrent jamais le test réservé, ne réajustent pas de modèle final
et ne chargent pas les agents RL. Le point d'entrée scientifique refuse toute donnée
ou tout plan différent de la référence de Phase A, avant tout entraînement.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import time
import tomllib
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
# Ancre indépendante du JSON, approuvé au commit 4b50c45 (fins de ligne LF).
REFERENCE_PROTOCOL_SHA256 = "ab08d1571e53226aee51bcfc7a6c0da03addde7c25bac9fed67edfe51312bc9f"
SUPPORT_SHA256 = {
    "src/supervised/constants.py": "ae5ac172011c57a8c00602a5b6e639029f2241fc845f1785bd1de86ab98f87a9",
    "src/supervised/values.py": "9367673e0bcbf07a24b95c9bedde8cae8a9330ccfc26920c11acbad165907d20",
    "pyproject.toml": "cec8de7e013563a80431b3d13e6d3750c9f435fc0b772ebc3f7c175fcd6d3d25",
}
RUNTIME_PACKAGES = ("numpy", "scikit-learn", "scipy", "joblib", "threadpoolctl")
# Ordres sémantiques de départage, pas les valeurs des grilles (lues dans le JSON).
PARAMETER_ORDER = {"baseline": (), "naive_bayes": (), "logistic": ("C",),
                   "boosting": ("max_iter", "max_leaf_nodes", "l2_regularization")}


def load_protocol(path=DEFAULT_PROTOCOL):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != REFERENCE_PROTOCOL_SHA256:
        raise ValueError("Empreinte du protocole différente de la référence indépendante de Phase A.")
    plan = json.loads(raw.decode("utf-8"))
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


def verify_sources(plan):
    """Vérifier sources, verrou de dépendances et versions réellement installées."""
    reference = _require_reference_plan(plan)
    provenance = reference["data_audit"]["profile"]["provenance"]
    expected = {name: provenance["sources_sha256"][name]
                for name in ("src/shoe/game.py", "src/shoe/models.py", "uv.lock")}
    expected.update(SUPPORT_SHA256)
    for name, digest in expected.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source modifiée depuis la référence : {name}")
    locked = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]
    versions = {name: version(name) for name in RUNTIME_PACKAGES}
    for name, actual in versions.items():
        candidates = {p["version"] for p in locked if p["name"] == name}
        if candidates != {actual}:
            raise ValueError(f"Version installée incompatible avec uv.lock : {name}={actual}")
    if platform.python_version() != provenance["python"]:
        raise ValueError("Version Python différente du profil de Phase A.")
    return {"sources_sha256": expected, "dependencies": versions, "python": platform.python_version()}


def _code_provenance():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8").strip()

    return {"commit": git("rev-parse", "HEAD"),
            "tracked_tree_clean": not bool(git("status", "--porcelain", "--untracked-files=no")),
            "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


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

    Appel CLI uniquement avec --execute. Ne génère jamais final_test.
    Les tests de cette fonction substituent un petit jeu synthétique au générateur.
    """
    verify_sources(plan)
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
                     "mean_train_log_loss": float(np.mean(train_losses)),
                     "std_train_log_loss": float(np.std(train_losses, ddof=0)),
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
    recorded_warnings = []
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.simplefilter("error", ConvergenceWarning)
        before = 0
        with threadpool_limits(limits=plan["execution_budget"]["threads_per_process"]):
            for name, estimator in estimators.items():
                print(f"CV : {name}", flush=True)
                grid = {f"classifier__{k}": v for k, v in plan.get(name, {}).get("grid", {}).items()}
                search = GridSearchCV(estimator, grid, cv=folds, scoring=negative_log_loss,
                                      refit=plan["search"]["refit"], n_jobs=plan["search"]["n_jobs"],
                                      error_score=plan["search"]["error_score"], return_train_score=True)
                search.fit(X, y)
                rows.extend(_candidate_rows(name, search.cv_results_, len(folds)))
                recorded_warnings.extend({"family": name, "category": w.category.__name__,
                                          "message": str(w.message), "filename": w.filename,
                                          "lineno": w.lineno} for w in caught[before:])
                before = len(caught)
    return rows, time.perf_counter() - started, recorded_warnings


def grid_boundaries(selection, plan):
    """Bords de grille des représentants ; diagnostic sans modifier la recherche."""
    return {family: {key: ("lower" if value == min(plan[family]["grid"][key]) else "upper")
                     for key, value in selection["configurations"][family]["params"].items()
                     if value in (min(plan[family]["grid"][key]), max(plan[family]["grid"][key]))}
            for family in ("logistic", "boosting")}


def _report_digest(report):
    return _protocol_digest({k: v for k, v in report.items() if k != "report_sha256"})


def run_development_cv(X, y, plan, folds):
    """CV exclusivement sur la référence vérifiée, sans export ni refit final.

    Empreintes du développement et des plis contrôlées AVANT toute recherche.
    Aucun mode permissif : les petites données techniques restent dans les tests.
    final_test_accessed=False concerne cet appel et ses données vérifiées, pas
    l'historique d'accès au test dans d'autres processus.
    Les pertes train servent au diagnostic, jamais à la sélection ; std_log_loss
    est descriptif (ddof=0), pas un intervalle de confiance (trains recouvrants).
    """
    provenance = verify_sources(plan)
    fold_ids = _verify_development(X, y, folds, plan)
    code = _code_provenance()
    if not code["tracked_tree_clean"]:
        raise ValueError("Le code doit être commité avant la campagne scientifique.")
    dataset_hash = array_digest(X, y)
    folds_hash = array_digest(fold_ids)
    rows, wall_seconds, recorded_warnings = _search_candidates(X, y, plan, folds)
    selection = select_models(rows, plan)
    report = {"schema_version": 2, "stage": "development_cv_only", "protocol_id": plan["protocol_id"],
            "protocol": plan, "protocol_file_sha256": REFERENCE_PROTOCOL_SHA256,
            "protocol_sha256_canonical_json": _protocol_digest(plan),
            "runtime_provenance": provenance, "code": code,
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__},
            "development": {"n": len(y), "sha256_X_then_y_int64_le_C": dataset_hash,
                            "matches_phase_a": True},
            "provenance_verified": True,
            "splits": {"settings": plan["cv"], "fold_ids": fold_ids.tolist(),
                       "sha256_int64_le_C": folds_hash,
                       "sizes": [{"train": len(t), "validation": len(v)} for t, v in folds]},
            "candidates": rows, "selection": selection,
            "grid_boundaries": grid_boundaries(selection, plan),
            "cv_fit_count": len(rows) * len(folds), "warnings": recorded_warnings,
            "wall_seconds": wall_seconds,
            "final_test_accessed": False, "final_models_refitted": False}
    report["report_sha256"] = _report_digest(report)
    return report


def _validate_candidates(report, plan):
    expected = {(family, tuple(params[k] for k in PARAMETER_ORDER[family]))
                for family in PARAMETER_ORDER
                for params in ParameterGrid(plan.get(family, {}).get("grid", {}))}
    seen = set()
    rows = report["candidates"]
    if len(rows) != len(expected):
        raise ValueError("Configurations absentes ou supplémentaires.")
    for row in rows:
        family, params = row["family"], row["params"]
        if family not in PARAMETER_ORDER or set(params) != set(PARAMETER_ORDER[family]):
            raise ValueError("Paramètres de configuration incorrects.")
        if any(type(v) not in (int, float) or not np.isfinite(v) for v in params.values()):
            raise ValueError("Paramètres non numériques.")
        key = family, tuple(params[k] for k in PARAMETER_ORDER[family])
        if key not in expected or key in seen:
            raise ValueError("Configuration hors grille ou dupliquée.")
        seen.add(key)
        for prefix, values in (("", row["fold_log_losses"]), ("train_", row["fold_train_log_losses"])):
            if len(values) != plan["cv"]["n_splits"] or not all(_nonnegative(v) for v in values):
                raise ValueError("Scores par pli incomplets ou invalides.")
            for statistic, actual in (("mean", np.mean(values)), ("std", np.std(values, ddof=0))):
                saved = row[f"{statistic}_{prefix}log_loss"]
                if not _nonnegative(saved) or not np.isclose(saved, actual, rtol=0, atol=1e-12):
                    raise ValueError("Statistiques incompatibles avec les scores par pli.")
        if not all(_nonnegative(row[k]) for k in ("mean_fit_time", "std_fit_time", "mean_score_time", "std_score_time")):
            raise ValueError("Durées invalides.")
    if report["cv_fit_count"] != len(expected) * plan["cv"]["n_splits"]:
        raise ValueError("Nombre d'ajustements incorrect.")
    selection = select_models(rows, plan)
    if report["selection"] != selection or report["grid_boundaries"] != grid_boundaries(selection, plan):
        raise ValueError("Sélections ou bords de grille incohérents.")


def _nonnegative(value):
    return type(value) in (int, float) and np.isfinite(value) and value >= 0


def validate_report(report):
    """Vérifier le contenu ET son sceau SHA256, sans créer de fichier.

    Le sceau détecte les altérations après production, même cohérentes entre elles.
    Ce contrôle d'intégrité n'est pas une signature contre un auteur malveillant
    capable de recalculer tous les SHA256 et de modifier le code de validation.
    """
    reference = load_protocol()
    profile = reference["data_audit"]["profile"]
    try:
        if report["report_sha256"] != _report_digest(report):
            raise ValueError("Sceau du rapport incorrect.")
        development, splits = report["development"], report["splits"]
        fold_ids = np.asarray(splits["fold_ids"])
        conforms = (
            report["schema_version"] == 2 and report["stage"] == "development_cv_only"
            and report["protocol"] == reference
            and report["protocol_file_sha256"] == REFERENCE_PROTOCOL_SHA256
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
        if not conforms:
            raise ValueError("Provenance des données incorrecte.")
        if report["runtime_provenance"] != verify_sources(reference):
            raise ValueError("Provenance des sources ou dépendances incorrecte.")
        runtime = report["runtime_provenance"]
        if report["versions"] != {"python": runtime["python"], "numpy": runtime["dependencies"]["numpy"],
                                   "sklearn": runtime["dependencies"]["scikit-learn"]}:
            raise ValueError("Versions incohérentes.")
        if (report["code"]["tracked_tree_clean"] is not True
                or len(report["code"]["commit"]) != 40
                or len(report["code"]["benchmark_sha256"]) != 64
                or not _nonnegative(report["wall_seconds"])):
            raise ValueError("Provenance du code ou durée incorrecte.")
        sizes = [{"train": len(fold_ids) - int(np.sum(fold_ids == i)),
                  "validation": int(np.sum(fold_ids == i))} for i in range(reference["cv"]["n_splits"])]
        if splits["sizes"] != sizes:
            raise ValueError("Tailles des plis incorrectes.")
        if not isinstance(report["warnings"], list):
            raise ValueError("Liste d'avertissements manquante.")
        for warning in report["warnings"]:
            if (not all(isinstance(warning[k], str) for k in ("family", "category", "message", "filename"))
                    or not _nonnegative(warning["lineno"])):
                raise ValueError("Avertissement invalide.")
        _validate_candidates(report, reference)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Rapport non conforme ; archivage refusé : {exc}") from exc


def archive_development(report, output):
    """Archivage explicite en B2 ; dossier neuf obligatoire, aucun modèle sauvegardé."""
    validate_report(report)
    # Sérialiser avant mkdir : une valeur non finie ne doit pas laisser de sortie partielle.
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "benchmark.json").write_bytes(text.encode("utf-8"))
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    (output / "benchmark.sha256").write_text(digest + "  benchmark.json\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--execute", action="store_true", help="Exécuter explicitement les 95 ajustements CV B2")
    parser.add_argument("--output", type=Path, help="Nouveau dossier d'archivage, obligatoire avec --execute")
    args = parser.parse_args()
    plan = load_protocol(args.protocol)
    if args.execute:
        if args.output is None:
            parser.error("--execute requiert --output")
        if args.output.exists():
            parser.error("Le dossier de sortie existe déjà ; aucun entraînement lancé")
        if not _code_provenance()["tracked_tree_clean"]:
            parser.error("Commiter le code avant l'exécution scientifique")
        verify_sources(plan)
        print("B2 : génération du développement uniquement", flush=True)
        X, y, folds = prepare_development(plan)
        report = run_development_cv(X, y, plan, folds)
        archive_development(report, args.output)
        saved = json.loads((args.output / "benchmark.json").read_text(encoding="utf-8"))
        validate_report(saved)
        print(json.dumps({"output": str(args.output), "cv_fit_count": report["cv_fit_count"],
                          "selection": report["selection"], "grid_boundaries": report["grid_boundaries"]},
                         ensure_ascii=False, indent=2))
        return
    if args.output is not None:
        parser.error("--output requiert --execute")
    print(json.dumps({"mode": "description_only_no_execution", "protocol_id": plan["protocol_id"],
                      "development": plan["development"], "reserved_test": plan["final_test"],
                      "cv": plan["cv"], "budget": plan["execution_budget"],
                      "selection": plan["selection"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
