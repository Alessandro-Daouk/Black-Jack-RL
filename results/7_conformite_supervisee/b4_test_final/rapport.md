# B4 — Évaluation indépendante du test final

## Objectif et protocole

Mesurer la généralisation des quatre pipelines B3 figés, sans ajustement ni nouvelle sélection. La log-loss reste principale ; KL exacte et erreurs STAND sont secondaires.

## Provenance et intégrité

Gel B3 : `f6d702bafa47b45741b64291758dc97353f09117`. Manifeste B3 : `cba2ec73d972606440a89ff0ebac7e30e516699179be8f601320f741b26fef82`. Code d'évaluation : `a25e8e5ac6068f393bad98266a2bd10aca6c39dd`. Sources, versions verrouillées, paramètres et empreintes des modèles vérifiés avant génération.

- Baseline : `19a1f48fc1a4428483b8b9bd138828bddbbb9b0e5d70552899a9fc2eb9565c3b`.
- CategoricalNB : `b05935ac43dfc163b98f79b55e603391e3c0c6cc3abc49a634025f505bd0a3c8`.
- Logistic : `b0a9ead784e0df01fd3c15a0b7e3302329c59101ec2a9043ef64a8337f687030`.
- Boosting : `d61f1d69dfbb8e874db920c58f93b520ceda41f94e4adba661fba4c08d9c443b`.

## Génération et caractéristiques du test

Source : `src.shoe.game.dealer_dataset(20000, 2026120702)`, un seul appel. 20 000 lignes indépendantes, onze variables entières, six classes. Aucun filtrage ni déduplication. Toutes les statistiques ci-dessous portent sur ce même échantillon.
Empreinte X puis y, int64 little-endian ordre C : `024a20f9507fff308f229d8dbe64f32d9f75b4a2f009d47e9c8882474a5c83e1`.
Archive : `test.npz` ; aucun défaut de domaine ni valeur manquante détecté.

| Classe | Effectif | Proportion |
|---|---:|---:|
| 17 | 2854 | 14.2700% |
| 18 | 2795 | 13.9750% |
| 19 | 2781 | 13.9050% |
| 20 | 3495 | 17.4750% |
| 21 | 2413 | 12.0650% |
| 22 | 5662 | 28.3100% |

États X distincts : 19445. Les répétitions légitimes sont conservées.

## Méthodes

Log-loss scikit-learn avec labels explicites [17,18,19,20,21,22] et logarithme naturel. Son écrêtage utilise l'epsilon machine float64. KL(Q||P) est calculée sur les 20 000 lois exactes fournies par exact_dealer, sans sous-échantillonnage : P est minorée à 1e-15 puis renormalisée, les termes Q=0 valent zéro. Les minuscules KL négatives d'arrondi (>=-1e-12) sont ramenées à zéro.
STAND : récompense +1 si BUST, sinon signe(total joueur-total croupier), zéro à égalité. MAE sur les 20 000 × 10 couples (observation, total joueur 12..21), de poids égaux ; maximum sur ces mêmes couples. Ce n'est pas la distribution des totaux rencontrés par une politique.
Accuracy, macro-F1 (six labels, zero_division=0), matrices de confusion et calibration one-vs-rest sont aussi archivées conformément à la Phase A. Les dix bins sont [0,.1), …, [.9,1] ; bins vides omis. Les sorties et lois exactes sont dans predictions.npz.

## Résultats

| Modèle | Log Loss | Excess KL | STAND MAE | STAND Max |
|---|---:|---:|---:|---:|
| Baseline | 1.7445420093 | 0.1146430798 | 0.1724794359 | 0.9780033333 |
| CategoricalNB | 1.6498168070 | 0.0220676229 | 0.0505050823 | 0.6073107893 |
| Logistic | 1.6305918334 | 0.0045607127 | 0.0217344454 | 0.3779657167 |
| Boosting | 1.6359927650 | 0.0093378876 | 0.0292856490 | 0.4376964730 |

![Comparaison des métriques](comparaison.png)

## Comparaison avec B2

| Modèle | Log-loss CV B2 | Log-loss test | Test − CV |
|---|---:|---:|---:|
| Baseline | 1.7444988077 | 1.7445420093 | +0.0000432016 |
| CategoricalNB | 1.6541474164 | 1.6498168070 | -0.0043306094 |
| Logistic | 1.6355044295 | 1.6305918334 | -0.0049125961 |
| Boosting | 1.6409961823 | 1.6359927650 | -0.0050034173 |

## Généralisation, erreurs et limites

Les écarts test−CV sont descriptifs : les modèles de chaque pli étaient ajustés sur 80 000 lignes, les pipelines B3 sur 100 000 ; les observations de validation et de test diffèrent. Aucun test de significativité ni intervalle de confiance n'est produit. Un score proche de la CV ne prouve pas l'absence d'overfitting ; un écart isolé ne suffit pas à en démontrer la présence.
La log-loss porte sur des issues réalisées aléatoires ; KL compare les distributions conditionnelles et isole leur approximation. Les erreurs STAND ne mesurent ni les décisions HIT ni le gain d'un agent hybride.
![Calibration descriptive](calibration.png)
La calibration est descriptive, sans réajustement ; ses bins peu remplis restent incertains. Les matrices de confusion et F1 ne remplacent pas la métrique probabiliste principale.
Les simulations et l'oracle partagent les mêmes hypothèses : un jeu, cartes sans remise, croupier restant sur 17 souple, états de sabots entamés tirés indépendamment. Ce test mesure la généralisation sous le même simulateur, pas un transfert au casino, à plusieurs jeux ou à des trajectoires produites par une politique. Des états identiques peuvent apparaître indépendamment dans le développement et le test ; aucune déduplication guidée par le test.
CategoricalNB suppose des indépendances conditionnelles approximatives entre comptes liés. Le boosting retenu reste aux limites de sa grille (15 feuilles, l2=1), sans nouvelle recherche.

## Conclusion et état final

- CategoricalNB : écart de log-loss à la baseline -0.0947252023 (modèle meilleur).
- Logistic : écart de log-loss à la baseline -0.1139501759 (modèle meilleur).
- Boosting : écart de log-loss à la baseline -0.1085492444 (modèle meilleur).

La régression logistique reste le gagnant global et le modèle prévu pour SHAP selon B2. Aucun score du test ne modifie ce choix. Aucun réentraînement, changement de paramètre, GridSearchCV, SHAP ou campagne RL n'a été exécuté. Le test est désormais consommé : il ne doit plus guider une sélection ou un ajustement.
Les conditions de réutilisation des données, modèles et figures restent à clarifier par les auteurs. Aucune licence MIT automatique n'est attribuée aux artefacts.

## Durées et avertissements

Durées en secondes : `{'generation_seconds': 0.1392469410002377, 'oracle_seconds': 20.899523938998755, 'prediction_seconds': 0.5203585689996544}`.
Avertissements capturés : 2, détaillés dans evaluation.json.
