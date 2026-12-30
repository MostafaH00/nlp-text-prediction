# Du TP NLP au projet GitHub

L’objectif est de présenter sur le CV un projet NLP reproductible, documenté et accessible en ligne, avec une démonstration sur Yelp et PubMed.

Pour la première version, suivre les phases 1 à 8 puis la phase 10. La phase 9 a été écartée pour garder le projet centré sur le NLP. Remplacer `[ ]` par `[x]` une fois la tâche terminée et vérifiée.

## Phase 1 — Préparation

- [x] Créer une copie du TP pour conserver l’original.
- [x] Choisir un nom professionnel pour le projet.
- [x] Restructurer les dossiers et les fichiers.
- [x] Créer le fichier `.gitignore`.
- [x] Vérifier les dépendances dans `requirements.txt`.

## Phase 2 — Nettoyage des notebooks

- [x] Traduire les six notebooks en anglais.
- [x] Supprimer les consignes et références inutiles au TP.
- [x] Renommer les notebooks et mettre à jour les liens.
- [x] Harmoniser les commentaires et les titres.
- [x] Améliorer la lisibilité des graphiques.
- [x] Ajouter des conclusions et des interprétations.
- [x] Vérifier la reproductibilité des expériences.

Les 152 cellules de code des six notebooks ont été exécutées sans erreur enregistrée. Les 37 graphiques sont disponibles dans les notebooks. Les principaux scores reproduisent ceux du TP initial à quatre décimales.

## Phase 3 — Organisation du code Python

- [x] Répartir les fonctions de `src/utils.py` entre les modules suivants.
- [x] Créer `src/preprocessing.py` pour le prétraitement des textes.
- [x] Créer `src/embeddings.py` pour les représentations vectorielles.
- [x] Créer `src/training.py` pour l’entraînement.
- [x] Créer `src/evaluation.py` pour le calcul des métriques.
- [x] Créer `src/prediction.py` pour les prédictions.
- [x] Ajouter des docstrings et des annotations de types.
- [x] Supprimer le code redondant.

Les graphiques sont regroupés dans `src/visualization.py`. Les modèles et historiques sont sauvegardés dans `models/`. Voir le [guide de reprise](models/README.md#resume-an-analysis).

## Phase 4 — Entraînement et évaluation

- [x] Récupérer les jeux de données originaux de Yelp et PubMed.
- [x] Vérifier le chargement et les prédictions des modèles sauvegardés.
- [x] Sauvegarder le modèle LSTM Yelp manquant.
- [x] Créer un tableau comparatif des performances par tâche.
- [x] Analyser les erreurs de prédiction.
- [ ] Valider les résultats sur des données réservées et distinguer les résultats exploratoires de PubMed.
- [x] Visualiser les performances des modèles.

Le [LSTM Yelp](reports/results/yelp_04_errors.csv) prédit exactement 61,85 % des notes. L’erreur moyenne est la plus élevée pour les avis à deux étoiles (0,978 étoile). Sur [PubMed](reports/results/pubmed_by_label.csv), la baisse du seuil de H augmente le rappel et réduit la précision. Le gain après ajustement reste exploratoire. Pour une validation indépendante après sélection des modèles et des seuils, il faudra des exemples encore inutilisés.

## Phase 5 — Application interactive Streamlit

- [x] Concevoir une interface claire et cohérente.
- [x] Créer une page d’accueil.
- [x] Permettre de prédire une note de 1 à 5 étoiles à partir d’un avis Yelp.
- [x] Permettre de classer un résumé PubMed dans plusieurs des 14 catégories.
- [x] Afficher les probabilités par catégorie.
- [x] Proposer des exemples de textes à tester.
- [x] Ajouter une page de comparaison des modèles.
- [x] Tester l’application en local.

Tests locaux réussis avec Streamlit AppTest sur le LSTM Yelp par défaut, la comparaison avec le MLP, les deux règles de décision PubMed, les classements, les courbes et les matrices de confusion. Voir le [guide de lancement](README.md#run-the-app).

## Phase 6 — Qualité du projet et MLOps

- [x] Ajouter des tests unitaires avec pytest.
- [x] Créer un `Dockerfile`.
- [x] Configurer GitHub Actions pour exécuter les tests.
- [x] Vérifier la qualité du code avec Ruff.
- [x] Tester l’installation dans un environnement vierge.

Les 15 tests ont réussi dans un nouvel environnement Python 3.12. Ruff a validé le formatage et la qualité du code Python. Le premier lancement de GitHub Actions aura lieu après publication du dépôt. Le [guide Azure](docs/azure.md) distingue l’image sans poids utilisée en CI de l’image privée de démonstration.

## Phase 7 — Documentation

- [x] Rédiger un README professionnel en anglais.
- [x] Ajouter les badges des technologies utilisées.
- [x] Créer un schéma du pipeline NLP.
- [x] Ajouter des captures d’écran de l’application.
- [x] Documenter les jeux de données et leurs sources.
- [x] Présenter les résultats et les limites méthodologiques.
- [x] Ajouter les instructions d’installation et de lancement.
- [x] Mentionner l’origine académique du projet et les contributions personnelles.
- [ ] Ajouter le profil LinkedIn et les coordonnées professionnelles à publier.

## Phase 8 — Publication et déploiement

- [ ] Vérifier les droits de publication du code, des données et des modèles.
- [ ] Créer le dépôt GitHub.
- [ ] Publier l’image avec les modèles autorisés dans un registre Azure Container Registry privé.
- [ ] Publier le code sur GitHub.
- [ ] Déployer l’application sur Azure Container Apps.
- [ ] Vérifier le fonctionnement de la démonstration en ligne.
- [ ] Ajouter une description et des mots-clés au dépôt GitHub.
- [ ] Épingler le projet sur le profil GitHub.

## Phase 10 — Valorisation sur le CV

- [ ] Rédiger une description du projet en français.
- [ ] Rédiger une description du projet en anglais.
- [ ] Ajouter les résultats chiffrés vérifiés.
- [ ] Ajouter les liens vers le dépôt GitHub et la démonstration en ligne.
- [ ] Préparer les réponses aux questions techniques possibles en entretien.
