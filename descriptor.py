import cv2 # Opencv
from skimage.feature import graycomatrix, graycoprops #scikit-image -> GLCM
from BiT import bio_taxo # Bitdesc
import mahotas.features as ft
import numpy as np

# Haralick

def fct_haralick(data):
    '''
    data: Matrix
    '''
    stats = ft.haralick(data).mean(0).tolist()
    return stats

# Bitdesc
def fct_Bitdesc(data):
    '''
    data: Matrix
    '''
    stats = bio_taxo(data)
    stats = [float(x) for x in stats]
    return stats

# GLCM
def fct_glcm(data):
    glcm = graycomatrix(data, [1], [0], 256, symmetric=True, normed=True)
    diss = graycoprops(glcm, 'dissimilarity')[0,0]
    cont = graycoprops(glcm, 'contrast')[0,0]
    corr = graycoprops(glcm, 'correlation')[0,0]
    ener = graycoprops(glcm, 'energy')[0,0]
    homo = graycoprops(glcm, 'homogeneity')[0,0]
    asm = graycoprops(glcm, 'ASM')[0,0]
    stats = [diss, cont, corr, ener, homo, asm]
    stats = [float(x) for x in stats]
    return stats
    
# All in one
def fct_all(data):
    return fct_haralick(data) + fct_Bitdesc(data) + fct_glcm(data)
    

# import cv2

# path1 = './images/babouin.png'
# path2 = './images/chat.png'

# img1 = cv2.imread(path1)
# img2 = cv2.imread(path2)
# img1_rgb = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
# img1_hsv = cv2.cvtColor(img1, cv2.COLOR_BGR2HSV)
# img1_lab = cv2.cvtColor(img1, cv2.COLOR_BGR2LAB)
# img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
# cv2.imshow('Image RGB', img1)
# cv2.imshow('Image BGR', img1_rgb)
# cv2.imshow('Image HSV', img1_hsv)
# cv2.imshow('Image LAB', img1_lab)
# cv2.imshow('Image GRAY', img1_gray)
# cv2.waitKey(0)