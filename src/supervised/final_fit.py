"""B3 : quatre réajustements figés sur le développement, jamais sur le test.

Sans argument : description uniquement. --execute exige deux dossiers neufs.
--verify contrôle les artefacts déjà figés dans Git, sans génération ni fit.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import warnings

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from . import benchmark as b

ROOT = b.ROOT
B2_PATH = ROOT / "results/7_conformite_supervisee/b2_developpement/benchmark.json"
B2_FILE_SHA = "79557dc29657926fa1992b539a1cd824d0b4e601a352a14b371994ba5802b4fb"
B2_REPORT_SHA = "a0677e7cc0467dee0aed11af8e69c304b579ab115f2ece6d7c188a74407ca1a0"
B2_CODE_COMMIT = "60bdbd39fc3ec2ded787b791056ef788627894f4"
DEFAULT_MANIFEST = ROOT / "results/7_conformite_supervisee/b3_gel/selection.json"
FILENAMES = {"baseline": "baseline.joblib", "naive_bayes": "categorical_nb.joblib",
             "logistic": "logistic.joblib", "boosting": "boosting.joblib"}
STATES = {"development_fitted": True, "artifacts_verified": True, "selection_frozen": True,
          "final_test_generated": False, "final_test_accessed": False, "final_test_evaluated": False,
          "shap_executed": False, "rl_retrained": False}
RELOAD_ATOL = 1e-12
PROBE_N = 512


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def load_references():
    """Ancrage B2 indépendant, avant de faire confiance au contenu du rapport."""
    if sha256(B2_PATH) != B2_FILE_SHA:
        raise ValueError("Empreinte B2 différente de la référence autorisée.")
    sidecar = B2_PATH.with_suffix(".sha256").read_text(encoding="utf-8").split()
    if sidecar != [B2_FILE_SHA, "benchmark.json"]:
        raise ValueError("Fichier d'empreinte B2 incorrect.")
    plan = b.load_protocol()
    report = json.loads(B2_PATH.read_bytes())
    b.validate_report(report)
    if (report["report_sha256"] != B2_REPORT_SHA or report["code"]["commit"] != B2_CODE_COMMIT
            or report["code"]["benchmark_sha256"] != sha256(b.__file__)):
        raise ValueError("Provenance du code ou du rapport B2 incorrecte.")
    return plan, report


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.PIPE)


def _relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def _production_code():
    if _git("status", "--porcelain", "--untracked-files=no").strip():
        raise ValueError("Arbre Git suivi non propre : aucun ajustement autorisé.")
    sources = {}
    for path in (Path(__file__), Path(b.__file__)):
        name = _relative(path)
        digest = sha256(path)
        if hashlib.sha256(_git("show", f"HEAD:{name}")).hexdigest() != digest:
            raise ValueError("Le code exécuté doit être commité avant B3.")
        sources[name] = digest
    return {"commit": _git("rev-parse", "HEAD").decode("ascii").strip(),
            "tracked_tree_clean": True, "sources_sha256": sources}


def _source_hashes():
    return {name: sha256(b.ROOT / name) for name in ("src/supervised/final_fit.py", "src/supervised/benchmark.py")}


def _selected_estimators(plan, report):
    estimators = b.make_estimators(plan)
    for family, estimator in estimators.items():
        params = report["selection"]["configurations"][family]["params"]
        estimator.set_params(**{f"classifier__{k}": v for k, v in params.items()})
    return estimators


def selected_estimators(plan, report):
    reference, results = load_references()
    if plan != reference or report != results:
        raise ValueError("Configuration différente des sélections B2 figées.")
    return _selected_estimators(plan, report)


def _recipe(estimator, family, plan, report):
    classifier = estimator.named_steps["classifier"]
    func = estimator.named_steps["transform"].func
    return {"family": family, "estimator": type(classifier).__name__,
            "configuration": report["selection"]["configurations"][family]["params"],
            "fixed_params": {"strategy": plan["baseline"]["strategy"]} if family == "baseline" else plan[family]["fixed"],
            "estimator_params": classifier.get_params(deep=False),
            "transform": f"{func.__module__}.{func.__qualname__}",
            "cv_reference": report["selection"]["configurations"][family]}


def _check_pipeline(estimator, expected, X):
    if type(estimator) is not type(expected) or list(estimator.named_steps) != ["transform", "classifier"]:
        raise ValueError("Pipeline non conforme.")
    for name in ("transform", "classifier"):
        actual, reference = estimator.named_steps[name], expected.named_steps[name]
        if type(actual) is not type(reference) or actual.get_params(deep=False) != reference.get_params(deep=False):
            raise ValueError("Paramètres ou transformation du pipeline non conformes.")
    b.validate_inputs(X)
    return b.checked_probabilities(estimator, X)


def _probe_indices(n):
    return np.linspace(0, n - 1, num=min(PROBE_N, n), dtype=np.int64)


def _fit_save(X, y, estimators, plan, report, models_dir, manifest_dir):
    """Moteur privé testé sur données artificielles ; aucun accès à un générateur."""
    b.validate_inputs(X, y)
    if list(np.unique(y)) != list(b.CLASSES):
        raise ValueError("Les six classes sont obligatoires pour le réajustement.")
    indices = _probe_indices(len(y))
    probe = X[indices].copy()
    arrays = {"X": probe, "indices": indices}
    artifacts, captured = {}, []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.simplefilter("error", ConvergenceWarning)
        with threadpool_limits(limits=plan["execution_budget"]["threads_per_process"]):
            before = 0
            for family, estimator in estimators.items():
                print(f"B3 : ajustement unique {family}", flush=True)
                recipe = _recipe(estimator, family, plan, report)
                started = time.perf_counter()
                estimator.fit(X, y)
                elapsed = time.perf_counter() - started
                probabilities = b.checked_probabilities(estimator, probe)
                predicted = estimator.predict(probe)
                path = models_dir / FILENAMES[family]
                joblib.dump(estimator, path, compress=3)
                digest = sha256(path)
                reloaded = joblib.load(path)
                after = _check_pipeline(reloaded, estimator, probe)
                if (not np.allclose(after, probabilities, rtol=0, atol=RELOAD_ATOL)
                        or not np.array_equal(reloaded.predict(probe), predicted)):
                    raise ValueError("Prédictions différentes après rechargement.")
                if sha256(path) != digest:
                    raise ValueError("Artefact modifié pendant sa vérification.")
                arrays[family] = probabilities
                arrays[family + "_predicted"] = predicted
                artifacts[family] = {**recipe, "name": FILENAMES[family], "path": _relative(path),
                                     "sha256": digest, "saved": True, "reload_verified": True,
                                     "fit_count": 1, "training_samples": len(y), "fit_seconds": elapsed,
                                     "max_abs_reload_difference": float(np.max(np.abs(after - probabilities)))}
                captured.extend({"family": family, "category": w.category.__name__, "message": str(w.message),
                                 "filename": w.filename, "lineno": w.lineno} for w in caught[before:])
                before = len(caught)
                # Journal conservé en cas d'échec ultérieur : aucune reprise automatique.
                (manifest_dir / "execution.json").write_bytes(_json_bytes(
                    {"status": "running", "completed_families": list(artifacts)}))
    sample_path = manifest_dir / "verification_developpement.npz"
    np.savez_compressed(sample_path, **arrays)
    probe_info = {"path": _relative(sample_path), "sha256": sha256(sample_path), "n": len(indices),
                  "indices_rule": "linspace(0,n-1,min(512,n),dtype=int64)",
                  "X_sha256_int64_le_C": b.array_digest(probe), "source": "development_only",
                  "atol": RELOAD_ATOL, "rtol": 0}
    return artifacts, probe_info, captured


def validate_manifest(manifest, plan, report):
    """Conformité scientifique avant désérialisation des pipelines."""
    expected_development = {"n": plan["development"]["n"], "seed": plan["development"]["seed"],
                            "sha256": report["development"]["sha256_X_then_y_int64_le_C"],
                            "input_columns": 11}
    if (manifest["schema_version"] != 1 or manifest["stage"] != "b3_final_fit"
            or manifest["protocol_id"] != plan["protocol_id"]
            or manifest["protocol_sha256"] != b.REFERENCE_PROTOCOL_SHA256
            or manifest["b2_file_sha256"] != B2_FILE_SHA or manifest["b2_report_sha256"] != B2_REPORT_SHA
            or manifest["b2_code_commit"] != B2_CODE_COMMIT
            or manifest["development"] != expected_development
            or manifest["runtime_provenance"] != b.verify_sources(plan)
            or manifest["selection"] != report["selection"]
            or manifest["grid_boundaries"] != report["grid_boundaries"]
            or manifest["classes"] != list(b.CLASSES)
            or manifest["campaign"] != STATES or manifest["final_fit_count"] != 4
            or manifest["final_test_status"] != "reserved_requires_separate_authorization"):
        raise ValueError("Manifeste non conforme aux références B2 et au périmètre B3.")
    code = manifest["b3_code"]
    if (code["tracked_tree_clean"] is not True or len(code["commit"]) != 40
            or code["sources_sha256"] != _source_hashes()):
        raise ValueError("Provenance du code B3 incorrecte.")
    expected = _selected_estimators(plan, report)
    if set(manifest["artifacts"]) != set(FILENAMES):
        raise ValueError("Quatre artefacts distincts requis.")
    for family, item in manifest["artifacts"].items():
        recipe = _recipe(expected[family], family, plan, report)
        if (any(item[key] != value for key, value in recipe.items())
                or item["name"] != FILENAMES[family] or Path(item["path"]).name != FILENAMES[family]
                or item["saved"] is not True or item["reload_verified"] is not True
                or item["fit_count"] != 1 or item["training_samples"] != expected_development["n"]
                or not b._nonnegative(item["fit_seconds"])
                or not b._nonnegative(item["max_abs_reload_difference"])
                or item["max_abs_reload_difference"] > RELOAD_ATOL):
            raise ValueError(f"Configuration ou état d'artefact incorrect : {family}")
    probe = manifest["verification"]
    if (probe["source"] != "development_only" or probe["n"] != min(PROBE_N, expected_development["n"])
            or probe["indices_rule"] != "linspace(0,n-1,min(512,n),dtype=int64)"
            or probe["atol"] != RELOAD_ATOL or probe["rtol"] != 0):
        raise ValueError("Échantillon de vérification non conforme.")


def _artifact_path(relative):
    path = ROOT / relative
    if Path(relative).is_absolute() or _relative(path) != relative:
        raise ValueError("Chemin d'artefact non local ou non canonique.")
    return path


def _verify_bundle(manifest, plan, report):
    validate_manifest(manifest, plan, report)
    entries = [manifest["verification"], *manifest["artifacts"].values()]
    for item in entries:
        if sha256(_artifact_path(item["path"])) != item["sha256"]:
            raise ValueError("SHA256 d'artefact incorrect : " + item["path"])
    with np.load(_artifact_path(manifest["verification"]["path"]), allow_pickle=False) as probe:
        X = probe["X"]
        b.validate_inputs(X)
        if (b.array_digest(X) != manifest["verification"]["X_sha256_int64_le_C"]
                or X.shape != (manifest["verification"]["n"], 11)
                or not np.array_equal(probe["indices"], _probe_indices(manifest["development"]["n"]))):
            raise ValueError("Échantillon de contrôle modifié.")
        expected = _selected_estimators(plan, report)
        with threadpool_limits(limits=1):
            for family, item in manifest["artifacts"].items():
                model = joblib.load(_artifact_path(item["path"]))
                p = _check_pipeline(model, expected[family], X)
                reference = b.validate_probabilities(probe[family], p.shape)
                if (not np.allclose(p, reference, rtol=0, atol=RELOAD_ATOL)
                        or not np.array_equal(model.predict(X), probe[family + "_predicted"])):
                    raise ValueError("Prédictions archivées différentes : " + family)


def _assert_git_identity(path):
    name = _relative(path)
    try:
        committed = _git("show", f"HEAD:{name}")
    except subprocess.CalledProcessError as exc:
        raise ValueError("Artefact non encore figé dans Git : " + name) from exc
    if hashlib.sha256(committed).hexdigest() != sha256(path):
        raise ValueError("Fichier différent de la version figée dans Git : " + name)


def verify_frozen(manifest_path=DEFAULT_MANIFEST):
    """Lecture seule : Git + SHA256 + paramètres + prédictions, jamais de fit/génération."""
    plan, report = load_references()
    manifest_path = Path(manifest_path)
    checksum = manifest_path.with_suffix(".sha256")
    _assert_git_identity(manifest_path)
    if checksum.read_text(encoding="utf-8").split() != [sha256(manifest_path), "selection.json"]:
        raise ValueError("Empreinte du manifeste incorrecte.")
    manifest = json.loads(manifest_path.read_bytes())
    validate_manifest(manifest, plan, report)
    for item in [manifest["verification"], *manifest["artifacts"].values()]:
        _assert_git_identity(_artifact_path(item["path"]))
    _verify_bundle(manifest, plan, report)
    return manifest


def execute(models_dir, manifest_dir):
    """Une seule tentative ; tout échec reste visible, aucune reprise automatique."""
    models_dir, manifest_dir = Path(models_dir).resolve(), Path(manifest_dir).resolve()
    for path in (models_dir, manifest_dir):
        _relative(path)
        if path.exists():
            raise FileExistsError(f"Dossier existant : {path}. Aucun entraînement lancé.")
    if models_dir == manifest_dir or models_dir in manifest_dir.parents or manifest_dir in models_dir.parents:
        raise ValueError("Deux dossiers distincts et non imbriqués sont requis.")
    plan, report = load_references()
    runtime = b.verify_sources(plan)
    code = _production_code()
    estimators = selected_estimators(plan, report)
    models_dir.mkdir(parents=True, exist_ok=False)
    manifest_dir.mkdir(parents=True, exist_ok=False)
    journal = manifest_dir / "execution.json"
    journal.write_bytes(_json_bytes({"status": "started", "code": code, "completed_families": []}))
    try:
        X, y, _ = b.prepare_development(plan)
        artifacts, probe, captured = _fit_save(X, y, estimators, plan, report, models_dir, manifest_dir)
        manifest = {"schema_version": 1, "stage": "b3_final_fit", "protocol_id": plan["protocol_id"],
                    "protocol_sha256": b.REFERENCE_PROTOCOL_SHA256, "b2_file_sha256": B2_FILE_SHA,
                    "b2_report_sha256": B2_REPORT_SHA, "b2_code_commit": B2_CODE_COMMIT, "b3_code": code,
                    "development": {"n": len(y), "seed": plan["development"]["seed"],
                                    "sha256": b.array_digest(X, y), "input_columns": X.shape[1]},
                    "runtime_provenance": runtime, "selection": report["selection"],
                    "classes": list(b.CLASSES), "grid_boundaries": report["grid_boundaries"],
                    "artifacts": artifacts, "verification": probe, "warnings": captured,
                    "campaign": STATES.copy(), "final_fit_count": 4,
                    "final_test_status": "reserved_requires_separate_authorization"}
        _verify_bundle(manifest, plan, report)
        path = manifest_dir / "selection.json"
        with path.open("xb") as stream:
            stream.write(_json_bytes(manifest))
        path.with_suffix(".sha256").write_bytes((sha256(path) + "  selection.json\n").encode("ascii"))
        _verify_bundle(json.loads(path.read_bytes()), plan, report)
        journal.write_bytes(_json_bytes({"status": "completed", "completed_families": list(artifacts),
                                         "code": code, "selection_sha256": sha256(path)}))
        return manifest
    except Exception as exc:
        state = json.loads(journal.read_bytes())
        state.update(status="failed", code=code, error_type=type(exc).__name__, error=str(exc))
        journal.write_bytes(_json_bytes(state))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--manifest-dir", type=Path)
    args = parser.parse_args()
    if args.execute:
        if args.models_dir is None or args.manifest_dir is None:
            parser.error("--execute requiert --models-dir et --manifest-dir")
        manifest = execute(args.models_dir, args.manifest_dir)
        print(json.dumps({"status": "four_final_fits_verified_awaiting_git_freeze",
                          "artifacts": manifest["artifacts"]}, ensure_ascii=False, indent=2))
    elif args.verify:
        if args.models_dir or args.manifest_dir:
            parser.error("--verify utilise uniquement le manifeste figé par défaut")
        verify_frozen()
        print("B3 : manifeste et quatre artefacts figés vérifiés, sans entraînement.")
    else:
        if args.models_dir or args.manifest_dir:
            parser.error("Les dossiers exigent --execute")
        print("B3 descriptif : quatre réajustements sur le développement ; test final interdit. "
              "Exécution uniquement avec --execute --models-dir DOSSIER_NEUF --manifest-dir DOSSIER_NEUF.")


if __name__ == "__main__":
    main()
