# Projet 1 — Classification supervisée d'images par descripteurs de texture

> **Note :** Il s'agit d'une continuation du premier projet d'intelligence artificielle orienté sur la visualisation.

**Auteur :** NKONG MARC-YVAN  
**Cours :** Intelligence Artificielle 2 (IA2)

Système complet de classification supervisée d'images reposant sur l'extraction hors ligne de descripteurs de texture (et bonus couleur/fusion), l'entraînement et l'évaluation comparative de **9 algorithmes** sur **4 jeux de données** (**144 expériences principales** + **108 expériences bonus**), une API REST **FastAPI** et une interface web **Streamlit** avec vote majoritaire.

---

## Structure du projet

- `extraction.py` : extraction hors ligne des descripteurs (`glcm`, `haralick`, `lbp`, `bitdesc`, ainsi que les bonus `fusion`, `couleur`, `couleur_lbp`) dans `features/` (redimensionnement `256×256`, maximum `300` images/classe, graine `42`)
- `descriptor.py` : implémentation des extracteurs de caractéristiques (6D, 13D, 10D, 14D, 43D, 128D, 138D)
- `notebooks/entrainement.ipynb` : séparation stratifiée 80/20, validation croisée 5-fold (`GridSearchCV`), entraînement des 9 classificateurs et sauvegarde des modèles dans `models/`
- `notebooks/comparaisons.ipynb` : analyse comparative, évaluation du vote majoritaire (`df_vote`) et comparaisons avec les descripteurs bonus
- `vote.py` : logique de vote majoritaire sur les 9 modèles (départage par probabilité moyenne maximale en cas d'égalité)
- `api.py` : serveur REST FastAPI (`/health`, `/modeles`, `/resultats/{jeu}`, `/predire`)
- `app.py` : interface web cliente Streamlit (onglets **Prédire** et **Tableau de bord**)
- `resultats/` : tableaux complets des métriques (`resultats.csv` et `resultats_bonus.csv`)
- `captures/` : captures d'écran de l'interface (`interface_wildfire.png`, `interface_iris.png`, `dashboard_textures.png`)
- `rapport.pdf` : rapport d'analyse complet (6 pages)

---

## Installation et exécution

### 1. Environnement virtuel et dépendances

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Extraction des descripteurs (optionnel si `features/` est déjà généré)

```powershell
python extraction.py
```

### 3. Lancer l'API REST (FastAPI)

Dans un premier terminal (avec `.venv` activé) :

```powershell
uvicorn api:app --port 8000
```

La documentation interactive Swagger est accessible sur `http://localhost:8000/docs`.

**Routes disponibles :**
- `GET /health` : état de santé de l'API
- `GET /modeles` : liste des jeux de données, classes et descripteurs disponibles
- `GET /resultats/{jeu}` : les 36 lignes de résultats d'évaluation pour un jeu donné (`textures`, `iris`, `animals`, `wildfire`)
- `POST /predire` : prédiction d'une image téléversée via les 9 modèles + vote majoritaire

### 4. Lancer l'interface Web (Streamlit)

Dans un second terminal (avec `.venv` activé) :

```powershell
streamlit run app.py
```

L'application est accessible sur `http://localhost:8501`.

---

## Résultats chiffrés

### Jeux de données évalués

| Jeu de données | Classes | Images extraites | Entraînement (80 %) | Test (20 %) |
| :--- | :---: | :---: | :---: | :---: |
| **Textures** | 10 | 810 | 648 | 162 |
| **Wildfire** | 2 | 600 | 480 | 120 |
| **Animals** | 9 | 540 | 432 | 108 |
| **Iris** | 3 | 421 | 336 | 85 |
| **Total** | **24** | **2 371** | **1 896** | **475** |

### Meilleures configurations par jeu (4 descripteurs de texture — `resultats/resultats.csv`)

| Jeu | Meilleur descripteur | Meilleur classificateur | F1 macro (test) | Exactitude | F1 CV (5-fold) | Temps prédiction |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Textures** | `lbp` (10D) | SVM | **0.9128** | 0.9136 | 0.9194 ± 0.0264 | 0.0980 ms |
| **Wildfire** | `lbp` (10D) | SVM | **0.8666** | 0.8667 | 0.8686 ± 0.0252 | 0.0453 ms |
| **Iris** | `haralick` (13D) | XGBoost | **0.4782** | 0.6471 | 0.4248 ± 0.0532 | 0.0443 ms |
| **Animals** | `haralick` (13D) | XGBoost | **0.4129** | 0.4167 | 0.3765 ± 0.0603 | 0.0777 ms |

### Impact du vote majoritaire sur les 9 modèles (`df_vote`)

| Jeu | Descripteur | Meilleur modèle seul (F1) | Vote 9 modèles (F1) | Gain |
| :--- | :--- | :---: | :---: | :---: |
| `textures` | `lbp` | 0.9128 | 0.8760 | -0.0368 |
| `textures` | `haralick` | 0.8761 | 0.7549 | -0.1212 |
| `wildfire` | `lbp` | 0.8666 | 0.8331 | -0.0335 |
| `wildfire` | `haralick` | 0.8082 | 0.7666 | -0.0416 |
| `iris` | `haralick` | 0.4782 | **0.4807** | **+0.0025** |
| `animals` | `glcm` | 0.3415 | **0.3529** | **+0.0114** |

### Expériences bonus : Fusion (43D), Couleur HSV (128D) et Couleur + LBP (138D) (`resultats/resultats_bonus.csv`)

| Jeu | `fusion` (43D) | `couleur` (128D) | `couleur_lbp` (138D) | Meilleur algorithme (`couleur_lbp`) |
| :--- | :---: | :---: | :---: | :--- |
| **Textures** | 0.9755 | 0.9877 | **1.0000** | Forêt aléatoire / CatBoost |
| **Wildfire** | 0.9247 | 0.9750 | **0.9833** | Forêt aléatoire |
| **Animals** | 0.4668 | 0.5950 | **0.6283** | CatBoost |
| **Iris** | 0.5365 | 0.5202 | **0.5417** | SVM |
