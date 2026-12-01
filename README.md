# Projet 1 — Moteur de recherche d'images par le contenu (CBIR)

Système complet de recherche d'images par le contenu (*Content-Based Image Retrieval*) reposant sur l'extraction hors ligne de descripteurs de texture, une API REST **FastAPI** en lecture seule et une interface web **Streamlit**.

## Structure du projet

- `README.md` : documentation et instructions d'exécution
- `requirements.txt` : dépendances Python du projet
- `descriptor.py` : fonctions d'extraction des caractéristiques (Haralick, GLCM, Bitdesc)
- `extractor.py` : script d'indexation hors ligne et de normalisation
- `signatures/` : bases pré-calculées (`signature_*.npy`), normaliseurs (`scaler_*.joblib`) et métadonnées (`metadata_images.pickle`)
- `api.py` : serveur REST FastAPI (`/health`, `/options`, `/recherche`, `/images/{index}`)
- `app.py` : interface web cliente Streamlit
- `evaluation.ipynb` : notebook d'évaluation comparative des 20 configurations (Précision@10)
- `rapport.pdf` : rapport d'analyse des résultats

## Installation et configuration

1. Cloner le dépôt et ouvrir le dossier du projet :

```bash
git clone <URL_DU_DEPOT_GITHUB>
cd projet1-cbir
Créer et activer l'environnement virtuel :

Sur Windows (PowerShell) :

PowerShell
python -m venv .venv
.venv\Scripts\activate

Installer les dépendances :

Bash
pip install -r requirements.txt

Jeu de données

Les images ne sont pas versionnées dans le dépôt Git. Placez le dossier dataset/ à la racine du projet avec un sous-dossier par classe (animals/, Iris/, wildfire/ contenant fire/, nofire/, iris-setosa/, iris-versicolour/, iris-virginica/, etc.) tel que fourni dans le cadre du cours 420-IAB-TT.

Exécution

1. Indexation hors ligne
Calcule les 5 bases de signatures, les 2 normaliseurs StandardScaler et le fichier metadata_images.pickle dans le dossier signatures/ :

Bash
python extractor.py

2. Lancer l'API REST (FastAPI)
Dans un premier terminal (avec .venv activé) :

Bash
uvicorn api:app --reload --port 8000
La documentation interactive Swagger est accessible sur http://localhost:8000/docs.

3. Lancer l'interface Web (Streamlit)
Dans un second terminal (avec .venv activé) :

Bash
streamlit run app.py
L'application s'ouvre automatiquement sur http://localhost:8501.

4. Évaluation
Ouvrir et exécuter toutes les cellules du notebook evaluation.ipynb afin de reproduire le tableau des 20 configurations (P@10) et l'analyse des confusions.

Utilisation de l'IA
Conformément aux consignes du projet, un assistant d'IA générative (Gemini) a été utilisé comme soutien technique pour :

la structuration du pipeline d'indexation hors ligne (extractor.py) et la gestion des valeurs non finies lors de la standardisation ;

l'implémentation des routes FastAPI (api.py) et la validation des requêtes HTTP ;

la réalisation de l'interface cliente Streamlit ;

L'ensemble du code a été vérifié, exécuté sur le jeu de données et maîtrisé en vue de la démonstration.