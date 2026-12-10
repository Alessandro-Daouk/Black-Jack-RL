# Gel technique B1 et entrée explicite B2

Cette finalisation prolonge le contrôle de provenance du commit `befc34c`.
Le protocole, l'audit des données et les résultats historiques restent inchangés.
La mission du 10 décembre 2026 autorise les paramètres de B2 : 100 000 lignes,
cinq plis, cinq configurations logistiques, douze de boosting, CategoricalNB et
baseline, soit 19 configurations et 95 ajustements. Elle n'autorise ni le test
final, ni les réajustements définitifs, ni SHAP.

## Verrouillage et provenance

- `load_protocol()` contrôle les octets du JSON contre une constante indépendante
  dans le code : `ab08d1571e53226aee51bcfc7a6c0da03addde7c25bac9fed67edfe51312bc9f`.
  Un changement de contenu ou de présentation doit être explicitement revu ; le
  JSON ne peut pas redéfinir lui-même sa référence.
- `verify_sources()` contrôle le générateur, les transformations historiques et
  `uv.lock` contre les empreintes du protocole verrouillé. Les constantes, la
  validation des probabilités et `pyproject.toml` ont également des empreintes
  indépendantes. Les versions installées de NumPy, scikit-learn, SciPy, joblib et
  threadpoolctl sont comparées au verrou ; Python doit correspondre au profil.
- Avant toute recherche, le jeu de développement et les identifiants de plis
  doivent correspondre aux SHA256 de Phase A. Aucune option ne désactive cela.
- La campagne exige un arbre Git suivi propre et archive son commit ainsi que
  l'empreinte du module exécuté. Le protocole complet est inclus dans le rapport.

## Validation du rapport

Le schéma 2 contient les 19 candidats, leurs paramètres, les cinq pertes de
validation et d'entraînement, leurs moyennes et écarts-types (ddof=0), les durées
moyennes et écarts-types de fit/score fournis par GridSearchCV, la durée de la
recherche, les avertissements Python capturés et les deux sélections.
Les durées de chaque ajustement individuel ne sont pas exposées par GridSearchCV.

Avant toute création du dossier, `validate_report()` vérifie :

- la présence exacte et l'unicité des configurations des quatre grilles ;
- les paramètres, les cinq scores par type et leurs domaines (finis, non négatifs) ;
- les moyennes et écarts-types recalculés (tolérance numérique absolue 1e-12) ;
- les durées finies et non négatives et le compte de 95 ajustements ;
- les deux sélections recalculées avec `select_models()`, et les bords de grille ;
- les empreintes du protocole, des données, des plis, ainsi que les tailles de plis ;
- les informations de provenance et les versions ;
- le SHA256 canonique du rapport, calculé à sa production.

Une modification après production rompt ce dernier sceau, même si les valeurs
modifiées restent cohérentes entre elles. L'archive contient `benchmark.json`
en UTF-8/LF, identique sous Windows et Linux, et `benchmark.sha256` calculé sur
ses octets. Un dossier existant n'est jamais écrasé. Ces empreintes servent à
détecter des altérations ; elles ne constituent pas une signature contre une
falsification volontaire accompagnée d'un recalcul des empreintes.

`final_test_accessed=False` décrit uniquement cet appel sur un développement
vérifié. Il ne prouve pas l'absence d'accès au test dans d'autres programmes.
Les warnings de convergence interrompent la campagne, sans sélection ni archive.

## Contrôles techniques

Les tests utilisent 252 lignes artificielles et des grilles réduites pour le
moteur de recherche privé. Les tests de l'enveloppe scientifique substituent la
lecture de référence et le moteur dans le seul processus pytest : aucun mode
permissif n'est exposé à l'utilisateur. Ils vérifient les scores, les sélections
et le refus de rapports altérés, y compris lorsque leur sceau a été recalculé.
Les tests de mutation vérifient systématiquement l'absence de dossier créé.

Commandes de validation, avec l'environnement de `uv.lock` :

```bash
uv sync --locked
uv run --locked ruff check src tests scripts
uv run --locked pytest -q
```

La CI existante exécute ces contrôles sur Ubuntu et Windows, puis les deux
démonstrations. La campagne B2 ne doit démarrer qu'après leur réussite sur le
commit de gel B1. Les tests n'exécutent pas la campagne scientifique réelle.

## Commande B2 préparée avant le gel

Sans argument, le module reste descriptif :

```bash
uv run --locked python -m src.supervised.benchmark
```

Après validation du commit B1 sur les deux plateformes :

```bash
uv run --locked python -m src.supervised.benchmark --execute --output results/7_conformite_supervisee/b2_developpement
```

Cette commande vérifie la provenance, régénère uniquement les 100 000 lignes de
développement, vérifie données et plis, lance la CV, sélectionne et archive.
`refit=False`, `n_jobs=1` et un thread de calcul sont conservés. Le rapport est
relu et revalidé après écriture. Aucun modèle définitif n'est conservé.

Les tailles, CategoricalNB avec alpha=1 et le budget de grille sont des choix
pragmatiques approuvés pour cette campagne, pas des optima démontrés. Les
conditions de réutilisation des artefacts restent à décider par les auteurs ;
aucune extension automatique de MIT aux données générées n'est affirmée ici.
