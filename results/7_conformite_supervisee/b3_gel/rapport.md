# Rapport de campagne B3 — 11 décembre 2026

Une seule campagne, quatre ajustements définitifs, chacun sur les 100 000
observations complètes de développement. Le journal `execution.json` atteste
l'achèvement des familles baseline, naive_bayes, logistic et boosting, sans reprise.
Le manifeste `selection.json` décrit les paramètres complets et les contrôles.

## Provenance vérifiée

- Commit du code B3 : `36ed5cdf7b07e2cf79feda1c16a0fb8fda241879`, arbre suivi propre
  lors de la production ; CI Windows et Ubuntu validée avant lancement.
- Commit du code B2 : `60bdbd39fc3ec2ded787b791056ef788627894f4`.
- Protocole : `supervise-sabot-fini-v1`, SHA256
  `ab08d1571e53226aee51bcfc7a6c0da03addde7c25bac9fed67edfe51312bc9f`.
- Rapport B2, SHA256 du fichier :
  `79557dc29657926fa1992b539a1cd824d0b4e601a352a14b371994ba5802b4fb`.
- Rapport B2, SHA256 interne :
  `a0677e7cc0467dee0aed11af8e69c304b579ab115f2ece6d7c188a74407ca1a0`.
- Développement : graine **2026120701**, forme X **(100000,11)**, six classes
  **[17,18,19,20,21,22]**, SHA256 X puis y int64 LE C :
  `f085e66b8fd2a623229ed0f2809e74e8b9f42f43eb2d6a5734e266d467c803f6`.
- Sources et dépendances contrôlées par les validateurs B1/B2, sans modification
  de leurs références ni des résultats historiques.

## Artefacts et temps de fit

Les quatre pipelines sont dans `models/supervised/b3_final/` :

- `baseline.joblib` — DummyClassifier prior ; 0,008775 s ; SHA256
  `19a1f48fc1a4428483b8b9bd138828bddbbb9b0e5d70552899a9fc2eb9565c3b`.
- `categorical_nb.joblib` — alpha=1, domaines catégoriels du protocole ;
  0,054501 s ; SHA256
  `b05935ac43dfc163b98f79b55e603391e3c0c6cc3abc49a634025f505bd0a3c8`.
- `logistic.joblib` — C=10, lbfgs, max_iter=5000, tol=1e-8 ;
  51,021206 s ; SHA256
  `b0a9ead784e0df01fd3c15a0b7e3302329c59101ec2a9043ef64a8337f687030`.
- `boosting.joblib` — max_iter=60, max_leaf_nodes=15, l2_regularization=1,
  random_state=2026120704 ; 2,326295 s ; SHA256
  `d61f1d69dfbb8e874db920c58f93b520ceda41f94e4adba661fba4c08d9c443b`.

Les autres paramètres fixes restent ceux du protocole. Les temps sont mesurés
sur cette machine, hors sauvegarde et contrôles ; ils ne sont pas un critère
de choix scientifique. Aucun GridSearchCV supplémentaire n'a été exécuté.

## Intégrité et rechargement

512 lignes du développement ont été prélevées aux indices
`linspace(0,99999,512,dtype=int64)`. Le fichier `verification_developpement.npz`
contient uniquement cet échantillon, ses indices et les sorties attendues des
quatre modèles. Son SHA256 est
`c1e9da3d3acfc5ce653a894af754e528ff712521356d26f26a08f80afd9cb7d3`.

Pour chacun des quatre pipelines : ordre des six classes, forme (512,6), valeurs
finies dans [0,1], normalisation des probabilités et prédictions de classes ont
été vérifiés après rechargement. La différence absolue maximale avant/après est
**0,0**, pour une tolérance autorisée de 1e-12 (rtol=0).

Le SHA256 de `selection.json`, également contenu dans `selection.sha256`, est
`cba2ec73d972606440a89ff0ebac7e30e516699179be8f601320f741b26fef82`.
Après commit, la vérification publique compare également les octets du manifeste,
des modèles et de l'échantillon avec Git avant chargement :

```bash
uv run --locked python -m src.supervised.final_fit --verify
```

Un avertissement d'encodage provenant de threadpoolctl (`/proc/self/maps`) est
archivé ; le même avertissement tiers apparaît lors des contrôles de rechargement.
Aucune erreur ni alerte de convergence. Les versions numériques sont Python
3.12.7, NumPy 2.5.4, scikit-learn 1.9.1, SciPy 1.18.1, joblib 1.6.0 et
threadpoolctl 3.7.0.

## Gel scientifique et limites

Le gagnant global et le modèle destiné à SHAP restent la logistique. La baseline
n'est pas gagnante. Le boosting reste à deux bords de sa grille (15 feuilles,
borne inférieure ; l2=1, borne supérieure), sans élargissement de recherche.
Les contrôles sur le développement ne sont ni une évaluation indépendante ni
une preuve d'amélioration par rapport aux résultats CV de B2.

États consignés : development_fitted=true, artifacts_verified=true,
selection_frozen=true ; final_test_generated=false, final_test_accessed=false,
final_test_evaluated=false, shap_executed=false, rl_retrained=false.

Le test final est resté totalement intact : aucune génération, consultation,
empreinte ou évaluation. Son évaluation nécessite une autorisation distincte.
Les conditions de réutilisation des modèles et données restent à clarifier par
les auteurs ; aucune licence ne leur est automatiquement attribuée.
