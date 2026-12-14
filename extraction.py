"""Extraction hors ligne des descripteurs pour les 4 jeux de données."""
from pathlib import Path
import cv2
import numpy as np
from descriptor import (
    fct_Bitdesc,
    fct_couleur,
    fct_fusion,
    fct_glcm,
    fct_haralick,
    fct_lbp,
)

EXTENSIONS_IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
JEUX = ["textures", "iris", "animals", "wildfire"]
MAX_PAR_CLASSE = 300
SEED = 42


def lister_images_classe(dossier_classe: Path, rng: np.random.Generator) -> list[Path]:
    fichiers = sorted(
        [f for f in dossier_classe.iterdir() if f.is_file() and f.suffix.lower() in EXTENSIONS_IMAGES]
    )
    if len(fichiers) > MAX_PAR_CLASSE:
        indices = sorted(rng.choice(len(fichiers), size=MAX_PAR_CLASSE, replace=False))
        fichiers = [fichiers[i] for i in indices]
    return fichiers


def extraire_jeu(jeu: str, dossier_data: Path = Path("data"), dossier_features: Path = Path("features")):
    chemin_jeu = dossier_data / jeu
    if not chemin_jeu.exists():
        print(f"[ATTENTION] Dossier introuvable : {chemin_jeu}")
        return

    rng = np.random.default_rng(SEED)
    classes = sorted([d.name for d in chemin_jeu.iterdir() if d.is_dir()])

    listes = {
        "glcm": [],
        "haralick": [],
        "lbp": [],
        "bitdesc": [],
        "fusion": [],
        "couleur": [],
        "couleur_lbp": [],
    }
    labels = []

    print(f"\n=== Extraction du jeu '{jeu}' ({len(classes)} classes) ===")
    for nom_classe in classes:
        fichiers = lister_images_classe(chemin_jeu / nom_classe, rng)
        print(f"  - Classe '{nom_classe}' : {len(fichiers)} images")

        for chemin_img in fichiers:
            img_bgr = cv2.imread(str(chemin_img), cv2.IMREAD_COLOR)
            img_gris = cv2.imread(str(chemin_img), cv2.IMREAD_GRAYSCALE)
            if img_bgr is None or img_gris is None:
                continue

            img_bgr_256 = cv2.resize(img_bgr, (256, 256))
            img_gris_256 = cv2.resize(img_gris, (256, 256))

            v_glcm = fct_glcm(img_gris_256)
            v_haralick = fct_haralick(img_gris_256)
            v_lbp = fct_lbp(img_gris_256)
            v_bit = fct_Bitdesc(img_gris_256)
            v_couleur = fct_couleur(img_bgr_256)

            listes["glcm"].append(v_glcm)
            listes["haralick"].append(v_haralick)
            listes["lbp"].append(v_lbp)
            listes["bitdesc"].append(v_bit)
            listes["fusion"].append(v_glcm + v_haralick + v_lbp + v_bit)
            listes["couleur"].append(v_couleur)
            listes["couleur_lbp"].append(v_couleur + v_lbp)
            labels.append(nom_classe)

    dossier_features.mkdir(parents=True, exist_ok=True)
    for nom_desc, vecteurs in listes.items():
        mat = np.nan_to_num(np.array(vecteurs, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        np.save(dossier_features / f"{jeu}_{nom_desc}.npy", mat)

    np.save(dossier_features / f"{jeu}_labels.npy", np.array(labels))
    print(f"-> Sauvegarde terminée pour '{jeu}' ({len(labels)} images au total).")


if __name__ == "__main__":
    for nom_jeu in JEUX:
        extraire_jeu(nom_jeu)
    print("\nExtraction complète terminée dans le dossier 'features/' !")