import os
import pickle
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from descriptor import fct_Bitdesc, fct_glcm, fct_haralick

DOSSIER_DATASET = "dataset"
DOSSIER_SIGNATURES = Path("signatures")


def indexer_dataset(dossier_racine, descripteur):
    """Parcourt les sous-dossiers par ordre alphabétique, extrait les signatures et construit les métadonnées."""
    signatures = []
    metadata_images = {}
    extensions_valides = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
    index_courant = 0

    for racine, sous_dossiers, fichiers in os.walk(dossier_racine):
        # Ordre garanti indépendant du système d'exploitation (section 6.1)
        sous_dossiers.sort()

        for fichier in sorted(fichiers):
            if fichier.lower().endswith(extensions_valides):
                chemin_complet = os.path.join(racine, fichier)
                nom_dossier_parent = os.path.basename(racine)

                image = cv2.imread(chemin_complet, cv2.IMREAD_GRAYSCALE)
                if image is None:
                    print(f"[AVERTISSEMENT] Impossible de lire l'image : {chemin_complet}")
                    continue

                desc_lower = descripteur.lower()
                if desc_lower == "glcm":
                    vecteur = fct_glcm(image)
                elif desc_lower == "haralick":
                    vecteur = fct_haralick(image)
                elif desc_lower == "bitdesc":
                    vecteur = fct_Bitdesc(image)
                else:
                    raise ValueError(f"Descripteur non défini : {descripteur}")

                if vecteur is not None:
                    # Nettoyage des éventuels NaN/inf (division par zéro sur image uniforme dans BiT)
                    vecteur_propre = np.nan_to_num(
                        np.array(vecteur, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
                    )
                    signatures.append(vecteur_propre)
                    metadata_images[index_courant] = {
                        "nom": fichier,
                        "desc": nom_dossier_parent,
                        "chemin": chemin_complet.replace("\\", "/"),
                    }
                    index_courant += 1

    database_signatures = np.array(signatures, dtype=np.float64)
    return database_signatures, metadata_images


def construire_combinaison(nom_a, nom_b):
    """Concatène deux bases déjà indexées, nettoie les NaN/inf, normalise (StandardScaler) et sauvegarde."""
    # Chargement des deux bases déjà enregistrées dans signatures/
    base_a = np.nan_to_num(np.load(DOSSIER_SIGNATURES / f"signature_{nom_a}.npy"), nan=0.0, posinf=0.0, neginf=0.0)
    base_b = np.nan_to_num(np.load(DOSSIER_SIGNATURES / f"signature_{nom_b}.npy"), nan=0.0, posinf=0.0, neginf=0.0)

    # Sauvegarde propre de base_a si elle contenait des NaN/inf (cas de bitdesc sur image uniforme)
    np.save(DOSSIER_SIGNATURES / f"signature_{nom_a}.npy", base_a)

    # Concaténation horizontale (ex: 14 + 13 = 27 colonnes)
    X = np.hstack([base_a, base_b])

    # Centrage et réduction de chaque colonne
    scaler = StandardScaler().fit(X)
    X_norm = scaler.transform(X)

    # Sauvegarde de la base combinée et de son normaliseur
    np.save(DOSSIER_SIGNATURES / f"signature_{nom_a}_{nom_b}.npy", X_norm)
    joblib.dump(scaler, DOSSIER_SIGNATURES / f"scaler_{nom_a}_{nom_b}.joblib")
    return X_norm


def charger_base(signatures, metadata):
    """Charge une matrice de signatures et le dictionnaire de métadonnées depuis le disque."""
    database = np.load(signatures)
    with open(metadata, "rb") as f:
        metadata_images = pickle.load(f)
    return database, metadata_images


if __name__ == "__main__":
    DOSSIER_SIGNATURES.mkdir(parents=True, exist_ok=True)
    descripteurs_simples = ["glcm", "haralick", "bitdesc"]

    # Si les 3 bases simples et metadata_images.pickle existent déjà, on ne les recalcule pas !
    deja_extrait = (DOSSIER_SIGNATURES / "metadata_images.pickle").exists() and all(
        (DOSSIER_SIGNATURES / f"signature_{d}.npy").exists() for d in descripteurs_simples
    )

    if not deja_extrait:
        print("=== 1. EXTRACTION DES 3 BASES SIMPLES ===")
        metadata_reference = None
        for desc in descripteurs_simples:
            print(f"Extraction de '{desc}' en cours...")
            database, metadata = indexer_dataset(DOSSIER_DATASET, desc)
            np.save(DOSSIER_SIGNATURES / f"signature_{desc}.npy", database)

            if metadata_reference is None:
                metadata_reference = metadata
                with open(DOSSIER_SIGNATURES / "metadata_images.pickle", "wb") as f:
                    pickle.dump(metadata_reference, f)
            else:
                assert len(metadata) == len(metadata_reference)
    else:
        print("=== 1. LES 3 BASES SIMPLES SONT DÉJÀ PRÉSENTES (CHARGEMENT RAPIDE) ===")
        with open(DOSSIER_SIGNATURES / "metadata_images.pickle", "rb") as f:
            metadata_reference = pickle.load(f)

    print("\n=== 2. CONSTRUCTION DES 2 BASES COMBINÉES NORMALISÉES ===")
    construire_combinaison("bitdesc", "haralick")
    print(" - Combinaison 'bitdesc_haralick' construite et normalisée.")
    construire_combinaison("bitdesc", "glcm")
    print(" - Combinaison 'bitdesc_glcm' construite et normalisée.")

    print("\n=== 3. VÉRIFICATION DES DIMENSIONS ET DE L'ALIGNEMENT ===")
    nb_images = len(metadata_reference)
    print(f"Nombre d'entrées dans metadata_images.pickle : {nb_images}")

    toutes_les_bases = ["glcm", "haralick", "bitdesc", "bitdesc_haralick", "bitdesc_glcm"]
    for nom_base in toutes_les_bases:
        matrice = np.load(DOSSIER_SIGNATURES / f"signature_{nom_base}.npy")
        assert matrice.shape[0] == nb_images, f"Erreur sur {nom_base} : {matrice.shape[0]} vs {nb_images}"
        assert np.isfinite(matrice).all(), f"Valeurs non finies détectées dans {nom_base}"
        print(f" - signature_{nom_base}.npy : shape = {matrice.shape} -> OK")

    print("\nIndexation terminée avec succès dans le dossier 'signatures/' !")