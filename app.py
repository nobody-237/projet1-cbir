"""Interface Streamlit du Projet 2 : client HTTP de l'API FastAPI."""
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="Classification d'images", layout="wide", initial_sidebar_state="collapsed")
API = st.sidebar.text_input("Adresse de l'API", "http://localhost:8000")
NOMS_DESC = {"glcm": "GLCM", "haralick": "Haralick", "lbp": "LBP", "bitdesc": "BiT (Bitdesc)"}
ORDRE_DESC = ["glcm", "haralick", "lbp", "bitdesc"]

try:
    meta = requests.get(f"{API}/modeles", timeout=5).json()
except requests.RequestException:
    st.error("L'API ne répond pas. Lancez-la avec : uvicorn api:app --port 8000")
    st.stop()

st.title("Classification d'images par descripteurs de texture")

onglet_predire, onglet_dashboard = st.tabs(["Prédire", "Tableau de bord"])

# ==================== ONGLET 1 : PRÉDIRE ====================
with onglet_predire:
    c1, c2, c3 = st.columns([2, 1, 1])
    fichier = c1.file_uploader("1. Téléversez une image", type=["png", "jpg", "jpeg", "bmp"])
    jeu = c2.selectbox("2. Jeu de données", list(meta), format_func=lambda j: j.capitalize())
    descripteur = c3.selectbox("3. Descripteur", ORDRE_DESC, index=1, format_func=NOMS_DESC.get)
    c3.write("")
    lancer = c3.button("4. Prédire", type="primary", use_container_width=True)
    c2.caption("Classes : " + ", ".join(meta[jeu]["classes"]))

    if fichier is None or not lancer:
        st.info("Téléversez une image, choisissez le jeu et le descripteur, puis cliquez sur Prédire.")
    else:
        octets = fichier.getvalue()
        try:
            rep = requests.post(
                f"{API}/predire",
                files={"fichier": (fichier.name, octets)},
                data={"jeu": jeu, "descripteur": descripteur},
                timeout=15,
            )
            if rep.status_code != 200:
                st.error(rep.json().get("detail", "Erreur de l'API"))
            else:
                res = rep.json()
                vote = res["vote"]

                st.divider()
                g1, g2, g3 = st.columns([1.2, 2.5, 1.3])
                image = cv2.imdecode(np.frombuffer(octets, np.uint8), cv2.IMREAD_COLOR)
                g1.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Image requête", use_container_width=True)
                g1.image(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), caption="Entrée du descripteur (gris)", use_container_width=True)

                with g2:
                    st.subheader(f"Prédictions des 9 modèles · {NOMS_DESC[descripteur]}")
                    df = pd.DataFrame(res["predictions"]).rename(columns={
                        "algorithme": "Algorithme",
                        "classe": "Classe prédite",
                        "probabilite": "Probabilité",
                        "f1_test": "F1 macro (test)",
                    })
                    st.dataframe(
                        df,
                        hide_index=True,
                        use_container_width=True,
                        height=360,
                        column_config={
                            "Algorithme": st.column_config.TextColumn(width="medium"),
                            "Probabilité": st.column_config.ProgressColumn(
                                "Probabilité", format="%.2f", min_value=0, max_value=1, width="medium"
                            ),
                            "F1 macro (test)": st.column_config.NumberColumn("F1 test", format="%.2f", width="small"),
                        },
                    )

                with g3:
                    st.subheader("Vote majoritaire")
                    st.metric("Classe retenue", vote["classe"])
                    st.markdown(f"**{vote['votes']} votes sur {vote['total']}** modèles")
                    votes = df["Classe prédite"].value_counts()
                    fig_v, ax_v = plt.subplots(figsize=(4, 2.6))
                    ax_v.bar(votes.index, votes.values, color="#1f77b4")
                    ax_v.set_ylabel("Votes")
                    ax_v.set_ylim(0, vote["total"] + 0.5)
                    plt.xticks(rotation=25, ha="right")
                    plt.tight_layout()
                    st.pyplot(fig_v)
                    plt.close(fig_v)
                    st.caption(f"Temps de traitement : {res['temps_ms']} ms")
        except requests.RequestException as e:
            st.error(f"Erreur de communication avec l'API : {e}")

# ==================== ONGLET 2 : TABLEAU DE BORD ====================
with onglet_dashboard:
    jeu_dash = st.selectbox("Choisir un jeu de données", list(meta), format_func=lambda j: j.capitalize(), key="dash_jeu")
    df_jeu = None

    try:
        rep_res = requests.get(f"{API}/resultats/{jeu_dash}", timeout=5)
        if rep_res.status_code == 200:
            df_jeu = pd.DataFrame(rep_res.json()["resultats"])
    except requests.RequestException:
        pass

    # Repli automatique sur le CSV local si l'API n'a pas encore été redémarrée avec /resultats/{jeu}
    if df_jeu is None and Path("resultats/resultats.csv").exists():
        df_all = pd.read_csv("resultats/resultats.csv")
        df_jeu = df_all[df_all["jeu"] == jeu_dash]

    if df_jeu is None or df_jeu.empty:
        st.error("Aucune donnée disponible. Vérifiez que resultats/resultats.csv existe et redémarrez uvicorn.")
    else:
        pivot_f1 = df_jeu.pivot(index="classificateur", columns="descripteur", values="f1_macro")[ORDRE_DESC] * 100

        col_hm, col_tbl = st.columns([1.3, 1])
        with col_hm:
            st.subheader(f"Carte de chaleur F1 macro (%) — {jeu_dash.capitalize()}")
            fig, ax = plt.subplots(figsize=(7, 5))
            sns.heatmap(pivot_f1, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=100, ax=ax)
            ax.set_xlabel("Descripteur")
            ax.set_ylabel("Algorithme")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_tbl:
            st.subheader("Détail des 36 expériences")
            st.dataframe(
                df_jeu[["descripteur", "classificateur", "f1_macro", "exactitude", "t_prediction_ms"]].sort_values(
                    by="f1_macro", ascending=False
                ),
                hide_index=True,
                use_container_width=True,
                height=420,
            )