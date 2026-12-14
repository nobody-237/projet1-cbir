import cv2
import mahotas.features as ft
import numpy as np
from BiT import bio_taxo
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern


def fct_haralick(data):
    """13 statistiques de Haralick moyennées sur 4 directions."""
    stats = ft.haralick(data).mean(0).tolist()
    return [float(x) for x in stats]


def fct_Bitdesc(data):
    """14 descripteurs BiT (7 indices de biodiversité + 7 taxonomiques)."""
    stats = bio_taxo(data)
    return [float(x) for x in stats]


def fct_glcm(data):
    """6 propriétés de la matrice de cooccurrence (distance 1, angle 0)."""
    glcm = graycomatrix(data, [1], [0], 256, symmetric=True, normed=True)
    diss = graycoprops(glcm, "dissimilarity")[0, 0]
    cont = graycoprops(glcm, "contrast")[0, 0]
    corr = graycoprops(glcm, "correlation")[0, 0]
    ener = graycoprops(glcm, "energy")[0, 0]
    homo = graycoprops(glcm, "homogeneity")[0, 0]
    asm = graycoprops(glcm, "ASM")[0, 0]
    return [float(x) for x in [diss, cont, corr, ener, homo, asm]]


def fct_lbp(data, P=8, R=1):
    """Histogramme normalisé des motifs binaires locaux uniformes (P + 2 = 10 valeurs)."""
    codes = local_binary_pattern(data, P, R, method="uniform")
    hist, _ = np.histogram(codes, bins=P + 2, range=(0, P + 2), density=True)
    return [float(x) for x in hist]


def fct_fusion(data):
    """Bonus 1 : Concaténation des 4 descripteurs de texture (6 + 13 + 10 + 14 = 43 valeurs)."""
    return fct_glcm(data) + fct_haralick(data) + fct_lbp(data) + fct_Bitdesc(data)


def fct_couleur(img_bgr):
    """Bonus 2 : Histogramme HSV normalisé (8 x 4 x 4 = 128 cases) sur image BGR."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    return [float(x) for x in hist.flatten()]