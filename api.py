import json
import cv2
import joblib
import numpy as np
import pandas as pd
import time
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from descriptor import fct_Bitdesc, fct_glcm, fct_haralick, fct_lbp
from vote import vote_majoritaire

DESCRIPTEURS = {
    "glcm": fct_glcm,
    "haralick": fct_haralick,
    "lbp": fct_lbp,
    "bitdesc": fct_Bitdesc,
}

# Chargement unique au démarrage : models/<jeu>/<descripteur>/<algorithme>.joblib
with open("models/metadata.json", encoding="utf-8") as f:
    META = json.load(f)

RESULTATS_DF = pd.read_csv("resultats/resultats.csv")

MODELES, ENCODEURS = {}, {}
for jeu, info in META.items():
    ENCODEURS[jeu] = joblib.load(f"models/{jeu}/labels.joblib")
    for desc, algos in info["descripteurs"].items():
        for algo in algos:
            MODELES[(jeu, desc, algo)] = joblib.load(f"models/{jeu}/{desc}/{algo}.joblib")

app = FastAPI(title="Classification d'images — 9 modèles et vote majoritaire")


@app.get("/health")
def health():
    return {"statut": "ok", "modeles_charges": len(MODELES)}


@app.get("/modeles")
def modeles():
    return META


@app.get("/resultats/{jeu}")
def resultats_jeu(jeu: str):
    if jeu not in META:
        raise HTTPException(422, f"Jeu inconnu. Choix : {list(META)}")
    lignes = RESULTATS_DF[RESULTATS_DF["jeu"] == jeu].to_dict(orient="records")
    return {"jeu": jeu, "resultats": lignes}


@app.post("/predire")
async def predire(
    fichier: UploadFile = File(...),
    jeu: str = Form(...),
    descripteur: str = Form(...),
):
    if jeu not in META:
        raise HTTPException(422, f"Jeu inconnu. Choix : {list(META)}")
    if descripteur not in DESCRIPTEURS:
        raise HTTPException(422, f"Descripteur inconnu. Choix : {list(DESCRIPTEURS)}")

    gris = cv2.imdecode(np.frombuffer(await fichier.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if gris is None:
        raise HTTPException(400, "Le fichier envoyé n'est pas une image lisible.")

    debut = time.perf_counter()
    gris = cv2.resize(gris, (256, 256))
    vecteur = np.nan_to_num(np.array([DESCRIPTEURS[descripteur](gris)], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    classes = ENCODEURS[jeu].classes_

    predictions = []
    for algo, f1 in META[jeu]["descripteurs"][descripteur].items():
        probas = MODELES[(jeu, descripteur, algo)].predict_proba(vecteur)[0]
        i = int(np.argmax(probas))
        predictions.append({
            "algorithme": algo,
            "classe": str(classes[i]),
            "probabilite": round(float(probas[i]), 4),
            "f1_test": f1,
        })

    return {
        "jeu": jeu,
        "descripteur": descripteur,
        "predictions": predictions,
        "vote": vote_majoritaire(predictions),
        "temps_ms": round((time.perf_counter() - debut) * 1000, 1),
    }