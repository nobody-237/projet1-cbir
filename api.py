import pickle
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from scipy.spatial import distance

# importation des fonctions d'extraction de signatures de descriptor.py
from descriptor import fct_Bitdesc, fct_glcm, fct_haralick

DOSSIER_SIGNATURES = Path("signatures")

# dictionnaire conservant toutes les données chargées dans la RAM
ETAT_API = {
    "bases": {},          # Ex: {"glcm": np.ndarray, "bitdesc_haralick": np.ndarray, ...}
    "scalers": {},        # Ex: {"bitdesc_haralick": StandardScaler, ...}
    "metadata": {},       # Dictionnaire {index_int: {"nom": ..., "desc": ..., "chemin": ...}}
}

# Référentiel des descripteurs autorisés et de leur dimension
DESCRIPTEURS_VALIDES = {
    "glcm": 6,
    "haralick": 13,
    "bitdesc": 14,
    "bitdesc_haralick": 27,
    "bitdesc_glcm": 20,
}

# Référentiel des distances autorisées 
DISTANCES_VALIDES = ["euclidean", "cityblock", "chebyshev", "canberra"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Exécuté automatiquement une seule fois au démarrage du serveur FastAPI.
    Charge tous les fichiers du dossier 'signatures/' en mémoire pour garantir
    des requêtes ultra-rapides (< 1 seconde) sans accès disque répétitif.
    """
    chemin_meta = DOSSIER_SIGNATURES / "metadata_images.pickle"
    if not chemin_meta.exists():
        raise RuntimeError(
            "Le fichier 'signatures/metadata_images.pickle' est introuvable. "
            "Exécutez d'abord 'python extractor.py'."
        )

    # chargement du dictionnaire de métadonnées
    with open(chemin_meta, "rb") as f:
        ETAT_API["metadata"] = pickle.load(f)

    # chargement des 5 bases de signatures (.npy)
    for nom_desc in DESCRIPTEURS_VALIDES:
        chemin_npy = DOSSIER_SIGNATURES / f"signature_{nom_desc}.npy"
        if not chemin_npy.exists():
            raise RuntimeError(f"Base manquante : {chemin_npy}")
        ETAT_API["bases"][nom_desc] = np.load(chemin_npy)

    # chargement des 2 normaliseurs (.joblib) pour les bases combinées
    for nom_comb in ["bitdesc_haralick", "bitdesc_glcm"]:
        chemin_scaler = DOSSIER_SIGNATURES / f"scaler_{nom_comb}.joblib"
        if not chemin_scaler.exists():
            raise RuntimeError(f"Normaliseur manquant : {chemin_scaler}")
        ETAT_API["scalers"][nom_comb] = joblib.load(chemin_scaler)

    print(f"[API] Démarrage réussi : {len(ETAT_API['metadata'])} images chargées en mémoire.")
    yield
    # nettoyage à l'arrêt du serveur
    ETAT_API["bases"].clear()
    ETAT_API["scalers"].clear()
    ETAT_API["metadata"].clear()


# instanciation de l'application FastAPI avec documentation interactive sur /docs
app = FastAPI(
    title="API CBIR — Recherche d'images par le contenu",
    description="API REST permettant de rechercher les images les plus similaires à une image requête.",
    version="1.0.0",
    lifespan=lifespan,
)

def extraire_vecteur_requete(image_gris: np.ndarray, descripteur: str) -> np.ndarray:
    """
    Calcule le vecteur de caractéristiques d'une image requête en niveaux de gris
    selon le descripteur demandé, et applique le StandardScaler s'il s'agit
    d'une base combinée.
    """
    if descripteur == "glcm":
        vecteur = np.array([fct_glcm(image_gris)], dtype=np.float64)
    elif descripteur == "haralick":
        vecteur = np.array([fct_haralick(image_gris)], dtype=np.float64)
    elif descripteur == "bitdesc":
        vecteur = np.array([fct_Bitdesc(image_gris)], dtype=np.float64)
    elif descripteur == "bitdesc_haralick":
        # Même ordre de concaténation qu'à l'indexation : Bitdesc (14) + Haralick (13)
        brut = np.array([fct_Bitdesc(image_gris) + fct_haralick(image_gris)], dtype=np.float64)
        brut = np.nan_to_num(brut, nan=0.0, posinf=0.0, neginf=0.0)
        vecteur = ETAT_API["scalers"]["bitdesc_haralick"].transform(brut)
    elif descripteur == "bitdesc_glcm":
        # Même ordre de concaténation qu'à l'indexation : Bitdesc (14) + GLCM (6)
        brut = np.array([fct_Bitdesc(image_gris) + fct_glcm(image_gris)], dtype=np.float64)
        brut = np.nan_to_num(brut, nan=0.0, posinf=0.0, neginf=0.0)
        vecteur = ETAT_API["scalers"]["bitdesc_glcm"].transform(brut)
    else:
        raise ValueError(f"Descripteur inconnu : {descripteur}")

    # remplacement par sécurité d'éventuels NaN/inf (ex: division par zéro sur image unie)
    return np.nan_to_num(vecteur, nan=0.0, posinf=0.0, neginf=0.0)

@app.get("/health", summary="Vérifier l'état de l'API")
def health():
    """Retourne le statut du serveur et le nombre total d'images indexées."""
    return {
        "statut": "ok",
        "nb_images": len(ETAT_API["metadata"]),
    }


@app.get("/options", summary="Lister les descripteurs et distances disponibles")
def options():
    """Retourne les 5 descripteurs (avec leur dimension) et les 4 distances."""
    return {
        "descripteurs": [
            {"nom": nom, "dimension": dim}
            for nom, dim in DESCRIPTEURS_VALIDES.items()
        ],
        "distances": DISTANCES_VALIDES,
    }

@app.post("/recherche", summary="Rechercher les k images les plus similaires")
async def recherche(
    fichier: UploadFile = File(..., description="Image requête (JPG, PNG, BMP, TIFF)"),
    descripteur: str = Form("bitdesc", description="Nom du descripteur parmi les 5 bases"),
    distance_metric: str = Form("canberra", alias="distance", description="Mesure de distance cdist"),
    k: int = Form(10, description="Nombre de résultats souhaités (entre 1 et 50)"),
):
    """
    Reçoit une image en mémoire, calcule sa signature, mesure sa distance à toutes
    les images de la base choisie et retourne les k plus proches voisins.
    """
    # validation des paramètres (code HTTP 422 si invalide, conformément à la section 6.2)
    desc_clean = descripteur.strip().lower()
    dist_clean = distance_metric.strip().lower()

    if desc_clean not in DESCRIPTEURS_VALIDES:
        raise HTTPException(
            status_code=422,
            detail=f"Descripteur invalide '{descripteur}'. Choix valides : {list(DESCRIPTEURS_VALIDES.keys())}",
        )

    if dist_clean not in DISTANCES_VALIDES:
        raise HTTPException(
            status_code=422,
            detail=f"Distance invalide '{distance_metric}'. Choix valides : {DISTANCES_VALIDES}",
        )

    if not (1 <= k <= 50):
        raise HTTPException(
            status_code=422,
            detail=f"Le paramètre k={k} est invalide. Il doit être compris entre 1 et 50.",
        )

    contenu_octets = await fichier.read()
    if not contenu_octets:
        raise HTTPException(status_code=400, detail="Le fichier envoyé est vide.")

    tableau_octets = np.frombuffer(contenu_octets, dtype=np.uint8)
    image_gris = cv2.imdecode(tableau_octets, cv2.IMREAD_GRAYSCALE)

    # Si OpenCV ne parvient pas à décoder le buffer, ce n'est pas une image valide -> 400
    if image_gris is None:
        raise HTTPException(
            status_code=400,
            detail="Le fichier envoyé n'est pas une image valide ou son format n'est pas supporté.",
        )

    #  mesure du temps de traitement de la recherche (en millisecondes)
    debut = time.perf_counter()

    vecteur_requete = extraire_vecteur_requete(image_gris, desc_clean)

    base_signatures = ETAT_API["bases"][desc_clean]

    # calcul vectorisé des distances entre la requête (1, D) et toute la base (N, D)
    distances = distance.cdist(vecteur_requete, base_signatures, metric=dist_clean).flatten()

    k_effectif = min(k, len(distances))
    indices_tries = np.argsort(distances)[:k_effectif]

    temps_ms = round((time.perf_counter() - debut) * 1000, 2)

    # construction de la liste des résultats ordonnés
    resultats = []
    for rang, idx in enumerate(indices_tries, start=1):
        idx_int = int(idx)
        infos = ETAT_API["metadata"][idx_int]
        resultats.append(
            {
                "rang": rang,
                "index": idx_int,
                "nom": infos["nom"],
                "classe": infos["desc"],
                "distance": round(float(distances[idx_int]), 6),
            }
        )

    return {
        "descripteur": desc_clean,
        "distance": dist_clean,
        "k": k_effectif,
        "temps_ms": temps_ms,
        "resultats": resultats,
    }


@app.get("/images/{index}", summary="Récupérer le fichier image original par son index")
def get_image(index: int):
    """Renvoie le fichier image correspondant à l'index dans metadata_images.pickle."""
    if index not in ETAT_API["metadata"]:
        raise HTTPException(
            status_code=404,
            detail=f"Aucune image trouvée pour l'index {index}.",
        )

    chemin_image = Path(ETAT_API["metadata"][index]["chemin"])
    if not chemin_image.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Le fichier image '{chemin_image}' est introuvable sur le disque.",
        )

    return FileResponse(chemin_image)