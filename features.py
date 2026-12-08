import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

EXPECTED_FEATURE_COUNT = 36
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def _glcm_features(gray_img, prefix=""):
    """Extract 14 multi-distance GLCM features from a grayscale image."""
    glcm = graycomatrix(
        gray_img,
        distances=[1, 4],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=256,
        symmetric=True,
        normed=True,
    )
    feats = {}
    for distance_index, distance_name in enumerate(("d1", "d4")):
        for prop in (
            "contrast",
            "dissimilarity",
            "homogeneity",
            "ASM",
            "energy",
            "correlation",
        ):
            values = graycoprops(glcm, prop)[distance_index]
            feats[f"{prefix}{prop}_{distance_name}"] = float(np.mean(values))

        entropies = []
        for angle_index in range(4):
            probabilities = glcm[:, :, distance_index, angle_index]
            nonzero = probabilities[probabilities > 0]
            entropies.append(-np.sum(nonzero * np.log2(nonzero)))
        feats[f"{prefix}entropy_{distance_name}"] = float(np.mean(entropies))
    return feats


def extract_features_from_rgb(rgb_arr):
    """Extract 36 color-invariant tabular features (GLCM, HOG/edge, spatial grid, floor blobs)."""
    if rgb_arr is None or rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
        raise ValueError("Gambar harus berupa array RGB dengan tiga kanal.")

    resized = cv2.resize(rgb_arr, (256, 256), interpolation=cv2.INTER_AREA)
    gray_raw = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    gray = _CLAHE.apply(gray_raw)
    gray_smooth = cv2.GaussianBlur(gray, (5, 5), 0)

    features = {}

    # 1. Multi-Distance GLCM pada gambar penuh (14 fitur)
    features.update(_glcm_features(gray, prefix=""))

    # 2. Fitur Tepi & Gradien Global (6 fitur)
    edges = cv2.Canny(gray_smooth, 70, 160)
    edge_mask = edges > 0
    edge_count = int(np.count_nonzero(edge_mask))
    center_count = int(np.count_nonzero(edge_mask[48:208, 48:208]))
    features["edge_density_total"] = float(np.mean(edge_mask))
    features["edge_center_ratio"] = float(center_count / (edge_count + 1e-6))

    grad_x = cv2.Sobel(gray_smooth, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_smooth, cv2.CV_64F, 0, 1, ksize=3)
    magnitude, orientation = cv2.cartToPolar(grad_x, grad_y, angleInDegrees=True)

    magnitude_threshold = np.percentile(magnitude, 75)
    selected = magnitude > magnitude_threshold
    angles = orientation[selected] % 180
    if angles.size == 0:
        orientation_entropy = 0.0
        orientation_max_bin = 0.0
    else:
        counts, _ = np.histogram(angles, bins=9, range=(0, 180))
        probs = counts.astype(np.float64) / (np.sum(counts) + 1e-12)
        orientation_max_bin = float(np.max(probs))
        probs_nz = probs[probs > 0]
        orientation_entropy = float(-np.sum(probs_nz * np.log2(probs_nz)))

    features["edge_orientation_entropy"] = orientation_entropy
    features["edge_orientation_max_bin"] = orientation_max_bin
    features["gradient_mag_mean"] = float(np.mean(magnitude))
    features["gradient_mag_std"] = float(np.std(magnitude))

    # 3. Fitur Sebaran Orientasi Lokal (Grid 4x4) - mengukur keteraturan arah per area (4 fitur)
    cell_entropies = []
    cell_anisotropies = []
    step_4 = 64  # 256 / 4
    for r in range(4):
        for c in range(4):
            r0, r1 = r * step_4, (r + 1) * step_4
            c0, c1 = c * step_4, (c + 1) * step_4
            cell_mag = magnitude[r0:r1, c0:c1]
            cell_ang = orientation[r0:r1, c0:c1] % 180
            hist, _ = np.histogram(cell_ang, bins=9, range=(0, 180), weights=cell_mag)
            total_w = float(np.sum(hist))
            if total_w <= 1e-9:
                cell_entropies.append(0.0)
                cell_anisotropies.append(0.0)
            else:
                p = hist / total_w
                p_nz = p[p > 0]
                cell_entropies.append(float(-np.sum(p_nz * np.log2(p_nz))))
                cell_anisotropies.append(float(np.max(p)))

    features["local_orient_entropy_mean"] = float(np.mean(cell_entropies))
    features["local_orient_entropy_std"] = float(np.std(cell_entropies))
    features["local_anisotropy_mean"] = float(np.mean(cell_anisotropies))
    features["local_anisotropy_std"] = float(np.std(cell_anisotropies))

    # 4. Fitur Spasial Grid 3x3 & Distribusi Vertikal (6 fitur)
    cell_densities = []
    step_3 = 256 // 3
    for r in range(3):
        for c in range(3):
            r0, r1 = r * step_3, (r + 1) * step_3 if r < 2 else 256
            c0, c1 = c * step_3, (c + 1) * step_3 if c < 2 else 256
            cell_densities.append(float(np.mean(edge_mask[r0:r1, c0:c1])))

    cell_arr = np.asarray(cell_densities, dtype=np.float64)
    features["grid_edge_std"] = float(np.std(cell_arr))
    features["grid_edge_max"] = float(np.max(cell_arr))
    features["grid_edge_range"] = float(np.max(cell_arr) - np.min(cell_arr))
    features["grid_edge_active_ratio"] = float(np.mean(cell_arr > 0.03))
    features["edge_bottom_ratio"] = float(
        np.count_nonzero(edge_mask[128:256, :]) / (edge_count + 1e-6)
    )
    features["edge_middle_band_ratio"] = float(
        np.count_nonzero(edge_mask[64:192, :]) / (edge_count + 1e-6)
    )

    # 5. Fitur Kluster/Blob pada Area Lantai (65% bagian bawah gambar) (6 fitur)
    roi_gray = gray_smooth[90:256, :]
    roi_area = float(roi_gray.shape[0] * roi_gray.shape[1])
    thresh = cv2.adaptiveThreshold(
        roi_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 8
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(cleaned)
    min_blob = roi_area * 0.0025
    max_blob = roi_area * 0.18
    valid_areas = []
    valid_cx = []
    valid_cy = []
    for idx in range(1, num_labels):
        area = float(stats[idx, cv2.CC_STAT_AREA])
        if min_blob <= area <= max_blob:
            valid_areas.append(area / roi_area)
            valid_cx.append(float(centroids[idx][0]) / 256.0)
            valid_cy.append(float(centroids[idx][1]) / float(roi_gray.shape[0]))

    features["floor_blob_count"] = float(len(valid_areas))
    if valid_areas:
        features["floor_blob_area_mean"] = float(np.mean(valid_areas))
        features["floor_blob_area_total"] = float(np.sum(valid_areas))
        features["floor_blob_spread_x"] = float(np.std(valid_cx))
        features["floor_blob_spread_y"] = float(np.std(valid_cy))
        features["floor_blob_density_std"] = float(np.std(valid_areas))
    else:
        features["floor_blob_area_mean"] = 0.0
        features["floor_blob_area_total"] = 0.0
        features["floor_blob_spread_x"] = 0.0
        features["floor_blob_spread_y"] = 0.0
        features["floor_blob_density_std"] = 0.0

    if len(features) != EXPECTED_FEATURE_COUNT:
        raise RuntimeError(
            f"Jumlah fitur hasil ekstraksi tidak sesuai: {len(features)} (seharusnya {EXPECTED_FEATURE_COUNT})."
        )
    return features
