from collections import Counter
import numpy as np


def vote_majoritaire(predictions):
    """Une entrée par modèle : {"algorithme", "classe", "probabilite"}."""
    votes = Counter(p["classe"] for p in predictions)
    maximum = max(votes.values())
    ex_aequo = [c for c, n in votes.items() if n == maximum]
    if len(ex_aequo) == 1:
        gagnante = ex_aequo[0]
    else:  # égalité : on retient la classe dont la probabilité moyenne est la plus élevée
        moyennes = {
            c: np.mean([p["probabilite"] for p in predictions if p["classe"] == c])
            for c in ex_aequo
        }
        gagnante = max(moyennes, key=moyennes.get)
    return {"classe": gagnante, "votes": votes[gagnante], "total": len(predictions)}