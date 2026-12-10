# Jalon après B2 — plan uniquement, exécution non autorisée

B2 s'arrête aux scores de validation croisée, au choix d'un représentant par
famille et aux deux sélections distinctes (gagnant global, modèle pour SHAP).
Le rapport `results/7_conformite_supervisee/b2_developpement/benchmark.json` doit
être validé avant toute reprise. Les opérations suivantes nécessitent une
nouvelle autorisation explicite. Ce document ne les exécute pas.

## 1. Réajuster les quatre représentants

Relire et vérifier les empreintes du protocole et du rapport B2, puis reconstruire
les 100 000 observations de développement avec la graine 2026120701 et vérifier
leur empreinte. Prendre exactement les configurations retenues dans B2 :
baseline, CategoricalNB, régression logistique et gradient boosting.

Ajuster chaque représentant une seule fois sur tout le développement, avec les
mêmes transformations et paramètres fixes. Ne pas relancer la recherche ni
changer de famille après lecture du test. Une sélection en bord de grille est
une limite à documenter, pas une autorisation d'élargir la recherche.

## 2. Sauvegarder les modèles et leurs empreintes

Sauvegarder les quatre pipelines, leurs classes et l'environnement verrouillé.
Calculer le SHA256 de chaque fichier après écriture, puis vérifier leur relecture
et leurs probabilités sur un sous-ensemble du développement uniquement.
Tracer le commit de code et le rapport B2 source. Ne pas appeler le générateur
du test lors de ces vérifications techniques.

## 3. Créer et verrouiller `selection.json`

Le manifeste devra lier le SHA256 du rapport B2, le protocole, les paramètres
retenus, le gagnant global, le modèle classique destiné à SHAP, les quatre
artefacts et leurs empreintes. Il précisera l'ordre des classes, les graines,
les métriques et le statut « test non encore généré ni évalué ».

Valider et commiter ce manifeste avant de générer ou consulter le test. Le
verrouillage combine empreinte et historique Git : toute modification ultérieure
doit être explicite et ne peut pas être justifiée par les scores du test.

## 4. Évaluer une seule fois le test réservé

Uniquement après autorisation de cette campagne et gel du manifeste : générer
20 000 observations avec la graine 2026120702, tracer leur empreinte et évaluer
les quatre représentants gelés. Cette évaluation finale ne sélectionne aucun
hyperparamètre et ne redéfinit pas les deux gagnants fixés sur la CV.

## 5. Produire métriques, figures et rapport

Rapporter la log-loss principale, l'accuracy, le macro-F1 sur les six classes,
les matrices de confusion et la calibration selon le protocole. Distinguer les
résultats CV utilisés pour sélectionner des résultats de test utilisés pour
évaluer. Ne pas interpréter l'écart-type des cinq plis comme un intervalle de
confiance, car leurs ensembles d'entraînement se recouvrent.

Documenter les écarts train/validation/test, les erreurs, le caractère simulé des
données, les hypothèses du sabot et les limites de généralisation. La future
analyse SHAP concernera le modèle classique retenu, sans le présenter comme
supérieur à la baseline si celle-ci gagne. Son lancement relève d'une étape
ultérieure explicitement autorisée.

Les auteurs doivent encore définir les conditions de réutilisation des données
générées et des artefacts. La présence de MIT pour le code ne résout pas
automatiquement cette question.
