# B4 — Évaluation indépendante des quatre modèles figés

## Autorisation et séquence

La mission B4 autorise pour la première fois le test réservé par la Phase A :
20 000 observations, graine **2026120702**, `src.shoe.game.dealer_dataset`.
Le gel B3 de référence est `f6d702bafa47b45741b64291758dc97353f09117`.
Les quatre pipelines et leur sélection restent inchangés. La logistique demeure
le gagnant global et le modèle prévu pour SHAP, exclusivement selon la CV B2.

1. Vérifier B3 et les sources/dépendances verrouillées, sur un dépôt propre.
2. Implémenter B4 et ses tests artificiels ; commiter le code.
3. Valider Ruff, tous les tests et la CI Ubuntu/Windows avant toute génération.
4. Exécuter une seule campagne explicite dans le répertoire B4 neuf.
5. Vérifier les archives, publier les résultats dans un second commit et valider
   la CI finale en lecture seule. Le test est alors consommé.

Le protocole A et les archives B2/B3 conservent leurs états historiques : ils ne
sont pas réécrits pour refléter la consommation ultérieure enregistrée par B4.

## Commandes

```bash
uv sync --locked
uv run --locked python -m src.supervised.final_fit --verify
uv run --locked python -m src.supervised.final_evaluation
uv run --locked ruff check src tests scripts
uv run --locked pytest -q
# Uniquement après commit du code et CI validée :
uv run --locked python -m src.supervised.final_evaluation --execute
# Après publication du gel B4, vérification sans nouvelle inférence sur le test :
uv run --locked python -m src.supervised.final_evaluation --verify
```

Le mode par défaut et l'import ne génèrent rien. `--execute` refuse toute sortie
existante, même après un échec. Aucun choix de graine, de taille, de modèle ou de
répertoire alternatif n'est exposé par la CLI. Aucune reprise automatique n'est
prévue : si une tentative échoue, son journal et ses données sont préservés pour
examen avant toute nouvelle autorisation. Une suppression manuelle des traces
ou une modification volontaire du code n'est pas empêchée par ces garde-fous.

## Intégrité et provenance

Avant génération : `final_fit.verify_frozen()`, SHA256 indépendant du manifeste
B3, appartenance du commit B3 à l'historique, identité des fichiers avec ce gel,
protocole, sources et versions installées. Le module B4 doit lui-même être
commité et le dépôt propre. Les modèles sont chargés après vérification des
empreintes, leurs paramètres et classes contrôlés. Le hash de leur état mémoire
et le SHA256 du fichier doivent rester identiques après prédiction.

Le test est validé (20000×11, cibles 17..22, domaines et six classes) et sauvegardé
compressé. L'empreinte logique est celle de X puis y en **int64 little-endian,
ordre C**, distincte de l'empreinte du fichier NPZ. Le journal enregistre la
tentative de génération avant l'appel et la progression de l'oracle par 500 lignes.

## Métriques prédéfinies

- **Log-loss principale** : `sklearn.metrics.log_loss`, labels explicites
  `[17,18,19,20,21,22]`, logarithme naturel, écrêtage à l'epsilon float64 de la
  version verrouillée de scikit-learn.
- **Excess KL** : moyenne de KL(Q||P) sur toutes les 20 000 observations ; Q est
  `exact_dealer(up, unseen)`. P est minorée à `1e-15` puis renormalisée. Q=0
  contribue zéro ; un arrondi négatif compris entre -1e-12 et 0 est ramené à zéro,
  une valeur inférieure provoque un arrêt. Aucun oracle n'est sous-échantillonné.
- **STAND** : récompenses existantes `REWARD[12:22]`, victoire si BUST et sinon
  signe(total joueur−total croupier). MAE sur les 200 000 couples, poids uniforme
  aux dix totaux ; maximum global et MAE par total. Pas d'interprétation comme
  gain d'une politique ou erreur de décision HIT.
- **Secondaires de Phase A conservées** : accuracy, macro-F1 (six labels,
  zero_division=0), matrices de confusion brutes et normalisées par ligne,
  calibration one-vs-rest avec dix bins [0,.1), …, [.9,1], bins vides omis.

Toutes les métriques et figures sont descriptives. Aucun seuil, paramètre ou
choix de famille ne dépend du test. Aucun test de significativité n'est ajouté.

## Archives et vérification

Répertoire : `results/7_conformite_supervisee/b4_test_final/`.

- `test.npz` : X et y uniquement.
- `predictions.npz` : les quatre matrices de probabilités et la loi exacte Q,
  toutes de forme (20000,6).
- `evaluation.json` : manifeste B4, références B3, code de production, versions,
  modèles inchangés, métriques, profils, comparaison B2, durées et avertissements.
- `evaluation.sha256` : empreinte du manifeste ; aucun hash de son propre commit.
- `execution.json` : journal, tentative unique, étapes et éventuelles erreurs.
- `rapport.md`, `comparaison.png`, `calibration.png` : résultats scientifiques.

Le manifeste contient les SHA256 de tous les autres fichiers de la campagne.
`--verify` compare les fichiers à Git et à leurs empreintes, recalcule les métriques
uniquement depuis les sorties archivées et vérifie leur cohérence avec le rapport.
Il ne génère pas de données, ne recalcule pas l'oracle et ne réexécute pas les
modèles sur le test. La vérification B3 conserve ses contrôles sur son échantillon
de développement. La CI appelle cette voie en lecture seule une fois B4 publiée.
Le Git courant ancre les archives ; les SHA256 ne constituent pas une signature
contre un auteur capable de réécrire à la fois le code, l'historique et les hashes.

## Portée scientifique et réutilisation

Une graine distincte produit de nouvelles observations sous le même simulateur,
sans garantir des états X tous différents. Les répétitions indépendantes restent
légitimes. L'oracle partage les hypothèses du simulateur et ne valide pas celles-ci
contre des parties réelles. Le test ne mesure pas un transfert au casino, à des
sabots multi-jeux ou à la distribution des états visités par l'agent RL.

La comparaison CV/test confronte des modèles de plis entraînés sur 80 000 lignes
à des modèles finaux entraînés sur 100 000 ; un écart ne suffit pas à démontrer ou
exclure l'overfitting. Les résultats restent soumis à la variabilité du test.
Les limites de la grille du boosting sont conservées sans nouvelle recherche.
Le test consommé ne doit pas servir à un ajustement, une calibration ou une
nouvelle sélection. Aucune phase SHAP ni RL n'est incluse.

La licence MIT du code n'attribue pas automatiquement une licence aux données,
modèles ou figures ; leurs conditions de réutilisation restent à clarifier par
les auteurs.

## État au commit d'implémentation

Code et tests techniques préparés ; aucune génération du test final à ce stade.
Le second commit contiendra les résultats réellement mesurés et leur manifeste.

## Résultats de l'exécution autorisée du 11 décembre 2026

La campagne unique a été produite par le commit
`a25e8e5ac6068f393bad98266a2bd10aca6c39dd`, après validation de la
[CI d'implémentation](https://github.com/Alessandro-Daouk/Black-Jack-RL/actions/runs/48814358068)
sur Ubuntu et Windows : 300 tests réussis, un test d'archive volontairement ignoré
avant production des résultats. Ruff, installation verrouillée et démonstrations
ont également réussi. Ce test d'archive devient actif dans le commit des résultats.

Source de toutes les mesures ci-dessous :
`results/7_conformite_supervisee/b4_test_final/evaluation.json`, sur les **20 000
observations** de graine **2026120702**. La génération a pris 0,139 s, l'oracle exact
sur toutes les lignes 20,900 s et les prédictions des quatre modèles 0,520 s
(durées locales, hors figures et vérifications). Aucun ajustement n'a eu lieu.

Les log-loss observées sont 1,7445420093 (baseline), 1,6498168070 (CategoricalNB),
1,6305918334 (logistique) et 1,6359927650 (boosting). Les trois modèles classiques
font mieux que la baseline sur cet échantillon. La logistique reste le choix
défini par B2 ; le test ne sert pas à effectuer une nouvelle sélection.

Sa log-loss est inférieure de 0,0049125961 à la moyenne CV de B2. Les écarts
test−CV des autres familles sont +0,0000432016 (baseline), -0,0043306094
(CategoricalNB) et -0,0050034173 (boosting). Ces observations ne montrent pas de
dégradation sur ce test du même simulateur ; elles ne prouvent ni l'absence
d'overfitting ni une amélioration statistiquement significative.

La logistique présente aussi l'écart moyen à l'oracle le plus faible des quatre
modèles : KL=0,0045607127, contre 0,0093378876 pour le boosting, 0,0220676229 pour
CategoricalNB et 0,1146430798 pour la baseline. Son erreur STAND moyenne est
0,0217344454, mais son maximum atteint **0,3779657167** : une bonne moyenne
n'exclut donc pas des erreurs locales importantes. Les six courbes de calibration
sont descriptives ; les points extrêmes peuvent correspondre à très peu de lignes.

Le boosting obtient une accuracy légèrement supérieure (0,36880 contre 0,36715
pour la logistique), sans être meilleur sur la log-loss. Ce n'est pas une
contradiction : l'accuracy évalue seulement la classe argmax ; la log-loss et KL
évaluent les probabilités complètes, qui alimentent le calcul de STAND.

Le test contient 19 445 états X distincts, sans ligne invalide. Les effectifs des
classes 17,18,19,20,21,22 sont respectivement 2854,2795,2781,3495,2413,5662.
Les 555 répétitions excédentaires de X sont conservées conformément au protocole.

Empreinte logique X puis y :
`024a20f9507fff308f229d8dbe64f32d9f75b4a2f009d47e9c8882474a5c83e1`.
Empreinte du manifeste `evaluation.json` :
`ad5635e1a48eede1ed8fca0355b4b1529b15d246b90e61872768ad0a1cb31dd2`.
Les empreintes des six fichiers archivés, ainsi que celles des quatre modèles
B3 inchangés, sont enregistrées dans ce manifeste. Le rapport détaillé et les
deux figures ont été contrôlés ; les métriques ont été vérifiées à partir des
sorties archivées, sans seconde inférence sur le test.

Deux avertissements d'encodage tiers (`threadpoolctl`, `matplotlib`) sont archivés.
Le même avertissement `threadpoolctl` apparaît aussi lors des vérifications B3.
Aucune erreur, interruption ou reprise de la campagne scientifique.

**État final : test consommé, quatre modèles inchangés, aucune nouvelle sélection,
aucun SHAP et aucun réentraînement RL.** Les rapports et états B2/B3 historiques
restent intacts. Pour les contrôles ultérieurs, utiliser exclusivement `--verify`.
