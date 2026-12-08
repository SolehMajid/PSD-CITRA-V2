import cv2
import numpy as np
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops

FEATURE_COLUMNS = [
    "R_mean",
    "G_mean",
    "B_mean",
    "R_std",
    "G_std",
    "B_std",
    "R_skew",
    "G_skew",
    "B_skew",
    "gray_skew",
    "glcm_contrast",
    "glcm_dissimilarity",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
    "glcm_asm",
]
EXPECTED_FEATURE_COUNT = len(FEATURE_COLUMNS)


def extract_features_from_rgb(rgb_arr):
    """Extract 16 visual features matching klasifikasi_gambar_klasik.ipynb.

    10 Color Moments (RGB mean/std/skew + gray_skew) + 6 GLCM Haralick Textures.
    """
    if rgb_arr is None or rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
        raise ValueError("Gambar harus berupa array RGB dengan tiga kanal.")

    resized = cv2.resize(rgb_arr, (256, 256), interpolation=cv2.INTER_AREA)
    r_vals = resized[:, :, 0].astype(np.float64).ravel()
    g_vals = resized[:, :, 1].astype(np.float64).ravel()
    b_vals = resized[:, :, 2].astype(np.float64).ravel()

    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    gray_vals = gray.astype(np.float64).ravel()

    features = {
        "R_mean": float(np.mean(r_vals)),
        "G_mean": float(np.mean(g_vals)),
        "B_mean": float(np.mean(b_vals)),
        "R_std": float(np.std(r_vals)),
        "G_std": float(np.std(g_vals)),
        "B_std": float(np.std(b_vals)),
        "R_skew": float(np.nan_to_num(skew(r_vals, bias=False))),
        "G_skew": float(np.nan_to_num(skew(g_vals, bias=False))),
        "B_skew": float(np.nan_to_num(skew(b_vals, bias=False))),
        "gray_skew": float(np.nan_to_num(skew(gray_vals, bias=False))),
    }

    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=256,
        symmetric=True,
        normed=True,
    )
    features["glcm_contrast"] = float(np.mean(graycoprops(glcm, "contrast")))
    features["glcm_dissimilarity"] = float(np.mean(graycoprops(glcm, "dissimilarity")))
    features["glcm_homogeneity"] = float(np.mean(graycoprops(glcm, "homogeneity")))
    features["glcm_energy"] = float(np.mean(graycoprops(glcm, "energy")))
    features["glcm_correlation"] = float(np.mean(graycoprops(glcm, "correlation")))
    features["glcm_asm"] = float(np.mean(graycoprops(glcm, "ASM")))

    if len(features) != EXPECTED_FEATURE_COUNT:
        raise RuntimeError(
            f"Jumlah fitur hasil ekstraksi tidak sesuai: {len(features)} (seharusnya {EXPECTED_FEATURE_COUNT})."
        )
    return features
