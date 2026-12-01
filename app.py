from collections import Counter
from io import BytesIO

import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Moteur de recherche d'images par le contenu",
    page_icon="🖼️",
    layout="wide",
)

LABELS_DESCRIPTEURS = {
    "glcm": "GLCM (6 dim.)",
    "haralick": "Haralick (13 dim.)",
    "bitdesc": "Bitdesc (14 dim.)",
    "bitdesc_haralick": "Bitdesc + Haralick (27 dim.)",
    "bitdesc_glcm": "Bitdesc + GLCM (20 dim.)",
}

LABELS_DISTANCES = {
    "euclidean": "Euclidienne (euclidean)",
    "cityblock": "Manhattan (cityblock)",
    "chebyshev": "Chebyshev (chebyshev)",
    "canberra": "Canberra (canberra)",
}


@st.cache_data(ttl=10)
def verifier_api(api_url: str):
    # vérifie l'état de l'api et récupère les options
    resp_health = requests.get(f"{api_url}/health", timeout=5)
    resp_health.raise_for_status()
    resp_options = requests.get(f"{api_url}/options", timeout=5)
    resp_options.raise_for_status()
    return resp_health.json(), resp_options.json()


@st.cache_data(show_spinner=False)
def charger_image_api(api_url: str, index_image: int) -> bytes:
    # télécharge l'image originale depuis l'api
    resp = requests.get(f"{api_url}/images/{index_image}", timeout=10)
    resp.raise_for_status()
    return resp.content


# barre latérale de configuration
st.sidebar.header("⚙️ Configuration")

api_url = st.sidebar.text_input(
    "Adresse de l'API",
    value="http://localhost:8000",
).rstrip("/")

try:
    infos_health, infos_options = verifier_api(api_url)
    api_disponible = True
except requests.exceptions.ConnectionError:
    api_disponible = False
    st.sidebar.error("API inaccessible. Vérifiez qu'uvicorn est démarré sur le port 8000.")
except requests.exceptions.Timeout:
    api_disponible = False
    st.sidebar.error("Délai d'attente dépassé lors de la connexion à l'API.")
except requests.exceptions.HTTPError as e:
    api_disponible = False
    st.sidebar.error(f"Erreur HTTP de l'API : {e}")

if api_disponible:
    liste_desc = [d["nom"] for d in infos_options["descripteurs"]]
    liste_dist = infos_options["distances"]
else:
    liste_desc = list(LABELS_DESCRIPTEURS.keys())
    liste_dist = list(LABELS_DISTANCES.keys())

descripteur_choisi = st.sidebar.selectbox(
    "Descripteur",
    options=liste_desc,
    index=liste_desc.index("bitdesc_haralick") if "bitdesc_haralick" in liste_desc else 0,
    format_func=lambda d: LABELS_DESCRIPTEURS.get(d, d),
)

distance_choisie = st.sidebar.selectbox(
    "Distance",
    options=liste_dist,
    index=liste_dist.index("canberra") if "canberra" in liste_dist else 0,
    format_func=lambda m: LABELS_DISTANCES.get(m, m),
)

k_choisi = st.sidebar.slider(
    "Nombre de résultats (k)",
    min_value=5,
    max_value=30,
    value=10,
    step=1,
)

st.sidebar.divider()
if api_disponible:
    st.sidebar.success(f"🟢 {infos_health['nb_images']} images indexées")
else:
    st.sidebar.warning("🔴 API hors ligne")


# zone principale de recherche
st.title("🖼️ Moteur de recherche d'images par le contenu")

fichier_televerse = st.file_uploader(
    "Image requête",
    type=["jpg", "jpeg", "png", "bmp", "tiff"],
)

if not api_disponible:
    st.error("Démarrez d'abord l'API avec `uvicorn api:app --reload --port 8000`.")
    st.stop()

if fichier_televerse is not None:
    octets_requete = fichier_televerse.getvalue()

    # conversion en niveaux de gris pour l'aperçu
    tableau_np = np.frombuffer(octets_requete, dtype=np.uint8)
    img_gris_np = cv2.imdecode(tableau_np, cv2.IMREAD_GRAYSCALE)

    if img_gris_np is None:
        st.error("Le fichier déposé n'est pas une image valide.")
        st.stop()

    # envoi de l'image à l'api
    with st.spinner("Recherche en cours..."):
        try:
            reponse = requests.post(
                f"{api_url}/recherche",
                files={"fichier": (fichier_televerse.name, octets_requete, fichier_televerse.type or "image/jpeg")},
                data={
                    "descripteur": descripteur_choisi,
                    "distance": distance_choisie,
                    "k": k_choisi,
                },
                timeout=15,
            )

            if reponse.status_code != 200:
                try:
                    detail_err = reponse.json().get("detail", reponse.text)
                except Exception:
                    detail_err = reponse.text
                st.error(f"Erreur API ({reponse.status_code}) : {detail_err}")
                st.stop()

            donnees = reponse.json()

        except requests.exceptions.ConnectionError:
            st.error("Connexion perdue avec l'API FastAPI.")
            st.stop()
        except requests.exceptions.Timeout:
            st.error("La requête vers l'API a expiré.")
            st.stop()
        except Exception as e:
            st.error(f"Erreur inattendue : {e}")
            st.stop()

    resultats = donnees["resultats"]
    temps_ms = donnees["temps_ms"]

    # affichage de la requête et de la synthèse
    col_orig, col_gris, col_synthese = st.columns([1, 1, 2])

    with col_orig:
        st.image(
            Image.open(BytesIO(octets_requete)),
            caption="Requête",
            use_container_width=True,
        )

    with col_gris:
        st.image(
            img_gris_np,
            caption="Niveaux de gris (entrée des descripteurs)",
            use_container_width=True,
        )

    with col_synthese:
        st.subheader("Synthèse")
        st.caption(
            f"**{LABELS_DESCRIPTEURS.get(descripteur_choisi, descripteur_choisi)}** "
            f"— distance **{distance_choisie}** — top **{k_choisi}**"
        )

        compteur_classes = Counter(r["classe"] for r in resultats)
        classe_majoritaire, _ = compteur_classes.most_common(1)[0]

        m1, m2 = st.columns(2)
        m1.metric("Classe majoritaire", classe_majoritaire)
        m2.metric("Temps de recherche", f"{temps_ms:.1f} ms")

        df_classes = pd.DataFrame(
            [{"Classe": cls, "Résultats": cnt} for cls, cnt in compteur_classes.most_common()]
        )
        st.dataframe(df_classes, hide_index=True, use_container_width=True)

    st.divider()

    # grille des résultats
    st.subheader(f"Les {len(resultats)} images les plus proches")

    nb_colonnes = 5
    for debut_ligne in range(0, len(resultats), nb_colonnes):
        cols = st.columns(nb_colonnes)
        tranche = resultats[debut_ligne : debut_ligne + nb_colonnes]

        for col, item in zip(cols, tranche):
            with col:
                try:
                    octets_img = charger_image_api(api_url, item["index"])
                    st.image(Image.open(BytesIO(octets_img)), use_container_width=True)
                except Exception:
                    st.warning("Image indisponible")

                st.markdown(f"**#{item['rang']} · {item['classe']}**")
                st.caption(f"{item['nom']}\nd = {item['distance']:.4f}")
else:
    st.info("Déposez une image ci-dessus pour lancer une recherche.")