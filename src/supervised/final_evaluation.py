"""B4 : évaluation unique des modèles B3, sans ajustement ni sélection.

Sans argument : description. --execute consomme le test dans le dossier B4 neuf.
--verify relit les archives figées sans génération, oracle ou inférence sur le test.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import time
import warnings

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from threadpoolctl import threadpool_limits

from src.shoe.game import REWARD, dealer_dataset, exact_dealer
from . import benchmark as b
from . import final_fit as f

ROOT = b.ROOT
B3_COMMIT = "f6d702bafa47b45741b64291758dc97353f09117"
B3_SHA = "cba2ec73d972606440a89ff0ebac7e30e516699179be8f601320f741b26fef82"
OUTPUT = ROOT / "results/7_conformite_supervisee/b4_test_final"
SOURCE = "src/supervised/final_evaluation.py"
FAMILIES = tuple(f.FILENAMES)
EPS = 1e-15
ATOL = 1e-12
LABELS = {"baseline": "Baseline", "naive_bayes": "CategoricalNB", "logistic": "Logistic", "boosting": "Boosting"}
STATES = {"test_generated": True, "test_evaluated": True, "test_consumed": True,
          "generation_count": 1, "model_fit_count": 0, "selection_changed": False,
          "shap_executed": False, "rl_retrained": False}
METHOD = {"primary": "log_loss", "classes": list(b.CLASSES), "log_base": "natural",
          "log_loss": "sklearn.metrics.log_loss, explicit labels, float64 machine epsilon clipping",
          "kl": "mean sum Q*log(Q/P_safe); Q=0 contributes 0; P_safe=max(P,1e-15), row-normalized",
          "kl_epsilon": EPS, "stand_totals": list(range(12, 22)),
          "stand_mae": "mean absolute error over all rows and ten equally weighted player totals",
          "stand_max": "maximum absolute error over all rows and ten player totals",
          "oracle": "src.shoe.game.exact_dealer, all test rows, no subsampling",
          "archive_metric_atol": ATOL, "archive_metric_rtol": 0}
FILES = ("test.npz", "predictions.npz", "execution.json", "rapport.md",
         "comparaison.png", "calibration.png")


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.PIPE)


def _committed(path, commit="HEAD"):
    relative = Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    if hashlib.sha256(_git("show", f"{commit}:{relative}")).hexdigest() != f.sha256(path):
        raise ValueError(f"Fichier différent de Git ({commit}) : {relative}")


def preflight():
    """B3 vérifié et ancré au commit de gel, avant toute génération/désérialisation B4."""
    _git("merge-base", "--is-ancestor", B3_COMMIT, "HEAD")
    if f.sha256(f.DEFAULT_MANIFEST) != B3_SHA:
        raise ValueError("Manifeste B3 différent du gel autorisé.")
    manifest = f.verify_frozen()
    plan, report = f.load_references()
    runtime = b.verify_sources(plan)
    paths = [f.DEFAULT_MANIFEST, f.B2_PATH, b.DEFAULT_PROTOCOL,
             *[ROOT / p for p in runtime["sources_sha256"]],
             *[ROOT / p for p in manifest["b3_code"]["sources_sha256"]],
             *[ROOT / item["path"] for item in manifest["artifacts"].values()],
             ROOT / manifest["verification"]["path"]]
    for path in paths:
        _committed(path, B3_COMMIT)
    if plan["final_test"] != {"n": 20000, "seed": 2026120702, "status": "reserved_not_generated"}:
        raise ValueError("Test réservé incompatible avec la mission B4.")
    return plan, report, manifest, runtime


def _production_code():
    if _git("status", "--porcelain").strip():
        raise ValueError("Dépôt non propre : génération interdite.")
    _committed(ROOT / SOURCE)
    return {"commit": _git("rev-parse", "HEAD").decode("ascii").strip(),
            "source": SOURCE, "sha256": f.sha256(ROOT / SOURCE), "tree_clean": True}


def validate_test(X, y, n):
    b.validate_inputs(X, y)
    if X.shape != (n, 11) or y.shape != (n,) or not np.array_equal(np.unique(y), b.CLASSES):
        raise ValueError("Test incomplet : taille, onze variables et six classes requises.")


def profile(X, y):
    return {"shape_X": list(X.shape), "shape_y": list(y.shape),
            "class_counts": {str(k): int(np.sum(y == k)) for k in b.CLASSES},
            "class_proportions": {str(k): float(np.mean(y == k)) for k in b.CLASSES},
            "column_min": X.min(axis=0).tolist(), "column_max": X.max(axis=0).tolist(),
            "unseen_total_min": int(X[:, 1:].sum(axis=1).min()),
            "unseen_total_max": int(X[:, 1:].sum(axis=1).max()),
            "unique_X": int(len(np.unique(X, axis=0))), "invalid_rows": 0,
            "source": "archived test.npz", "n": len(y), "seed": 2026120702}


def metrics(y, probabilities, oracle):
    """Calcul pur sur sorties fournies, également utilisé pour auditer l'archive."""
    y = np.asarray(y)
    if y.ndim != 1 or not len(y) or y.dtype.kind not in "iu" or not np.all(np.isin(y, b.CLASSES)):
        raise ValueError("Cibles entières 17..22 requises.")
    p = b.validate_probabilities(probabilities, (len(y), 6))
    q = b.validate_probabilities(oracle, p.shape)
    safe = np.maximum(p, EPS)
    safe /= safe.sum(axis=1, keepdims=True)
    terms = np.zeros_like(q)
    positive = q > 0
    terms[positive] = q[positive] * (np.log(q[positive]) - np.log(safe[positive]))
    kl = terms.sum(axis=1)
    if np.min(kl) < -ATOL:
        raise ValueError("KL négative au-delà de la tolérance numérique.")
    errors = np.abs((p - q) @ REWARD[12:22].T)
    predicted = np.asarray(b.CLASSES)[np.argmax(p, axis=1)]
    counts = confusion_matrix(y, predicted, labels=list(b.CLASSES))
    totals = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals != 0)
    calibration = {}
    edges = np.linspace(0, 1, 11)
    for j, label in enumerate(b.CLASSES):
        bins = np.minimum(np.searchsorted(edges, p[:, j], side="right") - 1, 9)
        calibration[str(label)] = [{"bin": i, "lower": float(edges[i]), "upper": float(edges[i + 1]),
                                     "n": int(np.sum(bins == i)),
                                     "mean_probability": float(np.mean(p[bins == i, j])),
                                     "observed_frequency": float(np.mean(y[bins == i] == label))}
                                    for i in range(10) if np.any(bins == i)]
    return {"log_loss": float(log_loss(y, p, labels=list(b.CLASSES))),
            "excess_kl": float(np.maximum(kl, 0).mean()),
            "stand_mae": float(errors.mean()), "stand_max": float(errors.max()),
            "stand_mae_by_total": dict(zip(map(str, range(12, 22)), errors.mean(axis=0).tolist())),
            "accuracy": float(accuracy_score(y, predicted)),
            "macro_f1": float(f1_score(y, predicted, labels=list(b.CLASSES), average="macro", zero_division=0)),
            "confusion_counts": counts.tolist(), "confusion_row_normalized": normalized.tolist(),
            "calibration": calibration}


def _oracle(X, progress):
    q = np.empty((len(X), 6), dtype=np.float64)
    for i, row in enumerate(X):
        q[i] = exact_dealer(row[0], row[1:])
        if (i + 1) % 500 == 0 or i + 1 == len(X):
            progress("oracle_progress", rows=i + 1)
    return b.validate_probabilities(q, (len(X), 6))


def _predict(X, manifest, plan, report, progress):
    expected = f.selected_estimators(plan, report)  # construction seule, aucun fit
    predictions = {}
    for family in FAMILIES:
        item = manifest["artifacts"][family]
        path = ROOT / item["path"]
        if f.sha256(path) != item["sha256"]:
            raise ValueError("Artefact B3 modifié avant chargement.")
        model = joblib.load(path)
        before = joblib.hash(model)
        predictions[family] = f._check_pipeline(model, expected[family], X)
        if joblib.hash(model) != before or f.sha256(path) != item["sha256"]:
            raise ValueError("Modèle modifié pendant l'inférence.")
        progress("predicted", family=family, rows=len(X), model_unchanged=True)
    return predictions


def report_text(result):
    rows = result["metrics"]
    lines = ["# B4 — Évaluation indépendante du test final", "",
             "## Objectif et protocole", "",
             "Mesurer la généralisation des quatre pipelines B3 figés, sans ajustement ni nouvelle sélection. "
             "La log-loss reste principale ; KL exacte et erreurs STAND sont secondaires.", "",
             "## Provenance et intégrité", "",
             f"Gel B3 : `{B3_COMMIT}`. Manifeste B3 : `{B3_SHA}`. "
             f"Code d'évaluation : `{result['code']['commit']}`. "
             "Sources, versions verrouillées, paramètres et empreintes des modèles vérifiés avant génération.", ""]
    for name in FAMILIES:
        lines.append(f"- {LABELS[name]} : `{result['models'][name]['sha256']}`.")
    lines += ["", "## Génération et caractéristiques du test", "",
              "Source : `src.shoe.game.dealer_dataset(20000, 2026120702)`, un seul appel. "
              "20 000 lignes indépendantes, onze variables entières, six classes. "
              "Aucun filtrage ni déduplication. Toutes les statistiques ci-dessous portent sur ce même échantillon.",
              f"Empreinte X puis y, int64 little-endian ordre C : `{result['test']['sha256_X_then_y_int64_le_C']}`.",
              "Archive : `test.npz` ; aucun défaut de domaine ni valeur manquante détecté.", "",
              "| Classe | Effectif | Proportion |", "|---|---:|---:|"]
    for label, count in result["profile"]["class_counts"].items():
        lines.append(f"| {label} | {count} | {count / result['test']['n']:.4%} |")
    lines += ["", f"États X distincts : {result['profile']['unique_X']}. Les répétitions légitimes sont conservées.",
              "", "## Méthodes", "",
              "Log-loss scikit-learn avec labels explicites [17,18,19,20,21,22] et logarithme naturel. "
              "Son écrêtage utilise l'epsilon machine float64. KL(Q||P) est calculée sur les 20 000 lois exactes "
              "fournies par exact_dealer, sans sous-échantillonnage : P est minorée à 1e-15 puis renormalisée, "
              "les termes Q=0 valent zéro. Les minuscules KL négatives d'arrondi (>=-1e-12) sont ramenées à zéro.",
              "STAND : récompense +1 si BUST, sinon signe(total joueur-total croupier), zéro à égalité. "
              "MAE sur les 20 000 × 10 couples (observation, total joueur 12..21), de poids égaux ; "
              "maximum sur ces mêmes couples. Ce n'est pas la distribution des totaux rencontrés par une politique.",
              "Accuracy, macro-F1 (six labels, zero_division=0), matrices de confusion et calibration "
              "one-vs-rest sont aussi archivées conformément à la Phase A. Les dix bins sont [0,.1), …, [.9,1] ; "
              "bins vides omis. Les sorties et lois exactes sont dans predictions.npz.", "",
              "## Résultats", "", "| Modèle | Log Loss | Excess KL | STAND MAE | STAND Max |",
              "|---|---:|---:|---:|---:|"]
    for name in FAMILIES:
        m = rows[name]
        lines.append(f"| {LABELS[name]} | {m['log_loss']:.10f} | {m['excess_kl']:.10f} | "
                     f"{m['stand_mae']:.10f} | {m['stand_max']:.10f} |")
    lines += ["", "![Comparaison des métriques](comparaison.png)", "", "## Comparaison avec B2", "",
              "| Modèle | Log-loss CV B2 | Log-loss test | Test − CV |", "|---|---:|---:|---:|"]
    for name in FAMILIES:
        cv = result["b2_comparison"][name]
        lines.append(f"| {LABELS[name]} | {cv['cv_log_loss']:.10f} | {rows[name]['log_loss']:.10f} | "
                     f"{cv['test_minus_cv']:+.10f} |")
    lines += ["", "## Généralisation, erreurs et limites", "",
              "Les écarts test−CV sont descriptifs : les modèles de chaque pli étaient ajustés sur 80 000 lignes, "
              "les pipelines B3 sur 100 000 ; les observations de validation et de test diffèrent. "
              "Aucun test de significativité ni intervalle de confiance n'est produit. Un score proche de la CV "
              "ne prouve pas l'absence d'overfitting ; un écart isolé ne suffit pas à en démontrer la présence.",
              "La log-loss porte sur des issues réalisées aléatoires ; KL compare les distributions conditionnelles "
              "et isole leur approximation. Les erreurs STAND ne mesurent ni les décisions HIT ni le gain d'un agent hybride.",
              "![Calibration descriptive](calibration.png)",
              "La calibration est descriptive, sans réajustement ; ses bins peu remplis restent incertains. "
              "Les matrices de confusion et F1 ne remplacent pas la métrique probabiliste principale.",
              "Les simulations et l'oracle partagent les mêmes hypothèses : un jeu, cartes sans remise, "
              "croupier restant sur 17 souple, états de sabots entamés tirés indépendamment. "
              "Ce test mesure la généralisation sous le même simulateur, pas un transfert au casino, "
              "à plusieurs jeux ou à des trajectoires produites par une politique. Des états identiques peuvent "
              "apparaître indépendamment dans le développement et le test ; aucune déduplication guidée par le test.",
              "CategoricalNB suppose des indépendances conditionnelles approximatives entre comptes liés. "
              "Le boosting retenu reste aux limites de sa grille (15 feuilles, l2=1), sans nouvelle recherche.", "",
              "## Conclusion et état final", ""]
    for name in FAMILIES[1:]:
        delta = rows[name]["log_loss"] - rows["baseline"]["log_loss"]
        lines.append(f"- {LABELS[name]} : écart de log-loss à la baseline {delta:+.10f} "
                     f"({'baseline meilleure' if delta > 0 else 'modèle meilleur' if delta < 0 else 'égalité observée'}).")
    lines += ["", "La régression logistique reste le gagnant global et le modèle prévu pour SHAP selon B2. "
              "Aucun score du test ne modifie ce choix. Aucun réentraînement, changement de paramètre, "
              "GridSearchCV, SHAP ou campagne RL n'a été exécuté. Le test est désormais consommé : "
              "il ne doit plus guider une sélection ou un ajustement.",
              "Les conditions de réutilisation des données, modèles et figures restent à clarifier par les auteurs. "
              "Aucune licence MIT automatique n'est attribuée aux artefacts.", "",
              "## Durées et avertissements", "", f"Durées en secondes : `{result['timings']}`.",
              f"Avertissements capturés : {len(result['warnings'])}, détaillés dans evaluation.json.", ""]
    return "\n".join(lines)


def _figures(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [LABELS[k] for k in FAMILIES]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for ax, metric in zip(axes.flat, ("log_loss", "excess_kl", "stand_mae", "stand_max")):
        values = [rows[k][metric] for k in FAMILIES]
        bars = ax.bar(names, values, color=["#8a8a8a", "#e69f00", "#0072b2", "#009e73"])
        ax.bar_label(bars, fmt="%.5f", fontsize=9, padding=3)
        ax.set_ylim(0, max(values) * 1.17 if max(values) else 1)
        ax.set_title(metric + " — plus bas = meilleur")
    fig.suptitle("Test réservé : 20 000 observations, graine 2026120702\nComparaison descriptive, sans nouvelle sélection")
    fig.savefig(output / "comparaison.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    for ax, label in zip(axes.flat, b.CLASSES):
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Identité")
        for name in FAMILIES:
            bins = rows[name]["calibration"][str(label)]
            ax.plot([p["mean_probability"] for p in bins], [p["observed_frequency"] for p in bins],
                    marker="o", markersize=3, label=LABELS[name])
        ax.set(xlim=(0, 1), ylim=(0, 1), title=f"Classe {label}",
               xlabel="Probabilité moyenne", ylabel="Fréquence observée")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Calibration descriptive — test n=20 000, graine 2026120702\nBins non vides ; effectifs détaillés dans evaluation.json")
    fig.savefig(output / "calibration.png", dpi=160)
    plt.close(fig)


def _equal(actual, expected):
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(_equal(actual[k], v) for k, v in expected.items()))
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(map(_equal, actual, expected))
    if isinstance(expected, float):
        return type(actual) in (float, int) and np.isfinite(actual) and abs(actual - expected) <= ATOL
    return type(actual) is type(expected) and actual == expected


def _verify_archive(output, result, refs):
    plan, b2, b3, runtime = refs
    if (result["stage"] != "b4_final_test" or result["schema_version"] != 1
            or result["b3_commit"] != B3_COMMIT or result["b3_manifest_sha256"] != B3_SHA
            or result["protocol_sha256"] != b.REFERENCE_PROTOCOL_SHA256
            or result["runtime_provenance"] != runtime or result["selection"] != b3["selection"]
            or result["models"] != b3["artifacts"] or result["method"] != METHOD
            or result["campaign"] != STATES or result["test"]["n"] != plan["final_test"]["n"]
            or result["test"]["seed"] != plan["final_test"]["seed"]
            or result["test"]["generator"] != plan["generator"]
            or result["test"]["classes"] != list(b.CLASSES)
            or result["code"]["source"] != SOURCE or result["code"]["tree_clean"] is not True
            or result["code"]["sha256"] != f.sha256(ROOT / SOURCE)
            or set(result["files"]) != set(FILES)):
        raise ValueError("Manifeste B4 non conforme aux références figées.")
    _git("merge-base", "--is-ancestor", result["code"]["commit"], "HEAD")
    _committed(ROOT / SOURCE, result["code"]["commit"])
    for name, digest in result["files"].items():
        if f.sha256(output / name) != digest:
            raise ValueError("Empreinte B4 incorrecte : " + name)
    with np.load(output / "test.npz", allow_pickle=False) as data:
        if set(data.files) != {"X", "y"}:
            raise ValueError("Archive du test incorrecte.")
        X, y = data["X"], data["y"]
    validate_test(X, y, plan["final_test"]["n"])
    if (b.array_digest(X, y) != result["test"]["sha256_X_then_y_int64_le_C"]
            or profile(X, y) != result["profile"]):
        raise ValueError("Données du test incompatibles avec le manifeste.")
    with np.load(output / "predictions.npz", allow_pickle=False) as arrays:
        if set(arrays.files) != {"oracle", *FAMILIES} or set(result["metrics"]) != set(FAMILIES):
            raise ValueError("Sorties incomplètes.")
        for name in FAMILIES:
            actual = metrics(y, arrays[name], arrays["oracle"])
            if not _equal(result["metrics"][name], actual):
                raise ValueError("Métriques incompatibles avec les sorties archivées : " + name)
            cv = b2["selection"]["configurations"][name]["mean_log_loss"]
            if not _equal(result["b2_comparison"][name],
                          {"cv_log_loss": cv, "test_minus_cv": actual["log_loss"] - cv}):
                raise ValueError("Comparaison B2 incorrecte.")
    journal = json.loads((output / "execution.json").read_bytes())
    if (journal["status"] != "completed" or journal["generation_count"] != 1
            or journal["model_fit_count"] != 0 or journal["code"] != result["code"]):
        raise ValueError("Journal incomplet ou incompatible.")
    if (output / "rapport.md").read_text(encoding="utf-8") != report_text(result):
        raise ValueError("Rapport différent des résultats structurés.")


def verify_frozen():
    """Lecture des résultats publiés, sans nouvel appel au générateur, oracle ou modèles sur le test."""
    refs = preflight()
    path = OUTPUT / "evaluation.json"
    _committed(path)
    if path.with_suffix(".sha256").read_text(encoding="utf-8").split() != [f.sha256(path), "evaluation.json"]:
        raise ValueError("Empreinte du manifeste B4 incorrecte.")
    result = json.loads(path.read_bytes())
    if set(result["files"]) != set(FILES):
        raise ValueError("Liste d'artefacts incorrecte.")
    for name in FILES:
        _committed(OUTPUT / name)
    _verify_archive(OUTPUT, result, refs)
    return result


def execute():
    """Point d'entrée unique : sortie canonique neuve, aucune reprise automatique."""
    if OUTPUT.exists():
        raise FileExistsError("B4 existe déjà : test consommé ou tentative interrompue ; aucune reprise automatique.")
    refs = preflight()
    plan, b2, b3, runtime = refs
    code = _production_code()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    journal = {"status": "running", "code": code, "generation_count": 0, "model_fit_count": 0, "events": []}

    def progress(event, **details):
        journal["events"].append({"at": datetime.now(timezone.utc).isoformat(), "event": event, **details})
        (OUTPUT / "execution.json").write_bytes(f._json_bytes(journal))
        print(f"B4 : {event} {details}", flush=True)

    timings = {}
    progress("started")
    try:
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
            warnings.simplefilter("always")
            journal["generation_count"] = 1  # tentative enregistrée AVANT l'appel
            progress("generation_started", **plan["final_test"])
            started = time.perf_counter()
            X, y = dealer_dataset(plan["final_test"]["n"], plan["final_test"]["seed"])
            validate_test(X, y, plan["final_test"]["n"])
            dataset_sha = b.array_digest(X, y)
            np.savez_compressed(OUTPUT / "test.npz", X=X, y=y)
            X.setflags(write=False)
            y.setflags(write=False)
            timings["generation_seconds"] = time.perf_counter() - started
            progress("test_archived", sha256_X_then_y_int64_le_C=dataset_sha)
            started = time.perf_counter()
            q = _oracle(X, progress)
            timings["oracle_seconds"] = time.perf_counter() - started
            started = time.perf_counter()
            predictions = _predict(X, b3, plan, b2, progress)
            timings["prediction_seconds"] = time.perf_counter() - started
            np.savez_compressed(OUTPUT / "predictions.npz", oracle=q, **predictions)
            rows = {name: metrics(y, predictions[name], q) for name in FAMILIES}
            _figures(rows, OUTPUT)
            result = {"schema_version": 1, "stage": "b4_final_test", "b3_commit": B3_COMMIT,
                      "b3_manifest_sha256": B3_SHA, "protocol_sha256": b.REFERENCE_PROTOCOL_SHA256,
                      "code": code, "runtime_provenance": runtime,
                      "figure_dependencies": {name: version(name) for name in ("matplotlib", "pillow")},
                      "models": b3["artifacts"], "selection": b3["selection"], "campaign": STATES.copy(),
                      "test": {"n": len(y), "seed": plan["final_test"]["seed"], "generator": plan["generator"],
                               "classes": list(b.CLASSES), "sha256_X_then_y_int64_le_C": dataset_sha},
                      "profile": profile(X, y), "method": METHOD, "metrics": rows,
                      "b2_comparison": {name: {"cv_log_loss": b2["selection"]["configurations"][name]["mean_log_loss"],
                                              "test_minus_cv": rows[name]["log_loss"] - b2["selection"]["configurations"][name]["mean_log_loss"]}
                                        for name in FAMILIES}, "timings": timings,
                      "warnings": [{"category": w.category.__name__, "message": str(w.message),
                                    "filename": w.filename, "lineno": w.lineno} for w in caught]}
        # Contrôle des références après l'inférence, aucun fit et aucun nouvel accès au test via modèle.
        preflight()
        (OUTPUT / "rapport.md").write_bytes(report_text(result).encode("utf-8"))
        progress("integrity_checked")
        journal["status"] = "completed"
        progress("completed")
        result["files"] = {name: f.sha256(OUTPUT / name) for name in FILES}
        _verify_archive(OUTPUT, result, refs)
        path = OUTPUT / "evaluation.json"
        with path.open("xb") as stream:
            stream.write(f._json_bytes(result))
        path.with_suffix(".sha256").write_bytes((f.sha256(path) + "  evaluation.json\n").encode("ascii"))
        return result
    except BaseException as exc:
        journal["status"] = "failed"
        progress("interrupted", error_type=type(exc).__name__, error=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--execute", action="store_true")
    modes.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.execute:
        result = execute()
        print(json.dumps({"status": "evaluated_awaiting_git_freeze", "metrics": result["metrics"]}, indent=2))
    elif args.verify:
        verify_frozen()
        print("B4 : archives figées vérifiées en lecture seule ; aucune nouvelle évaluation.")
    else:
        print("B4 descriptif uniquement : quatre modèles B3 ; test n=20000, graine 2026120702. "
              "--execute consomme le test une fois ; --verify relit les archives. Aucun entraînement.")


if __name__ == "__main__":
    main()
