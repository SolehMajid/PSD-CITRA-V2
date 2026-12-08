import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import pillow_heif
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops

pillow_heif.register_heif_opener()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Sesuaikan path folder gambar mentah jika disimpan di lokal laptop
RAW_IMAGE_DIR = os.path.join(BASE_DIR, 'dataset', 'raw_images')
OUTPUT_CSV_V2 = os.path.join(BASE_DIR, 'dataset', 'ekstraksi_fitur_sepatu_v2.csv')

valid_extensions = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.heic', '.heif')

def extract_rich_features(image_path):
    img = Image.open(image_path)
    img = ImageOps.exif_transpose(img).convert('RGB')
    img_resized = img.resize((256, 256), Image.Resampling.LANCZOS)
    rgb_arr = np.array(img_resized, dtype=np.uint8)
    
    fitur = {}
    
    # 1. Fitur Warna RGB & HSV
    hsv_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2HSV)
    for space_name, arr in [('RGB', rgb_arr), ('HSV', hsv_arr)]:
        for idx, ch in enumerate(space_name):
            vals = arr[:, :, idx].astype(np.float64).flatten()
            fitur[f'{ch}_mean'] = float(np.mean(vals))
            fitur[f'{ch}_std'] = float(np.std(vals))
            fitur[f'{ch}_skew'] = float(np.nan_to_num(skew(vals, bias=False)))
            
    # 2. Multi-Distance GLCM (Jarak 1 dan 4 piksel)
    gray_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm = graycomatrix(
        gray_arr, distances=[1, 4], angles=angles,
        levels=256, symmetric=True, normed=True
    )
    
    for d_idx, dist in enumerate([1, 4]):
        for prop in ['contrast', 'dissimilarity', 'homogeneity', 'ASM', 'energy', 'correlation']:
            fitur[f'{prop}_d{dist}'] = float(np.mean(graycoprops(glcm, prop)[d_idx]))
            
        entropies = []
        for a in range(len(angles)):
            p = glcm[:, :, d_idx, a]
            p_nz = p[p > 0]
            entropies.append(-np.sum(p_nz * np.log2(p_nz)))
        fitur[f'entropy_d{dist}'] = float(np.mean(entropies))

    # 3. Fitur Geometri & Orientasi Tepi
    edges = cv2.Canny(gray_arr, 80, 180)
    fitur['edge_density_total'] = float(np.mean(edges > 0))
    
    center_edges = edges[48:208, 48:208]
    fitur['edge_center_ratio'] = float(np.sum(center_edges > 0) / (np.sum(edges > 0) + 1e-6))
    
    gx = cv2.Sobel(gray_arr, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_arr, cv2.CV_64F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    
    strong_mask = mag > np.percentile(mag, 75)
    strong_angles = ang[strong_mask] % 180
    hist_ang, _ = np.histogram(strong_angles, bins=8, range=(0, 180), density=True)
    hist_ang = hist_ang[hist_ang > 0]
    fitur['edge_orientation_entropy'] = float(-np.sum(hist_ang * np.log2(hist_ang)))
    fitur['gradient_mag_mean'] = float(np.mean(mag))
    fitur['gradient_mag_std'] = float(np.std(mag))
    
    return fitur

if __name__ == '__main__':
    hasil = []
    for label_folder in ['RAPI', 'BERANTAKAN']:
        root_label = os.path.join(RAW_IMAGE_DIR, label_folder)
        if not os.path.exists(root_label):
            continue
        for kelompok in sorted(os.listdir(root_label)):
            kelompok_path = os.path.join(root_label, kelompok)
            if not os.path.isdir(kelompok_path):
                continue
            for fname in sorted(os.listdir(kelompok_path)):
                if fname.lower().endswith(valid_extensions):
                    fpath = os.path.join(kelompok_path, fname)
                    fitur = extract_rich_features(fpath)
                    hasil.append({'filename': fname, 'kelompok': kelompok, 'label': label_folder.lower(), **fitur})

    df = pd.DataFrame(hasil)
    df.to_csv(OUTPUT_CSV_V2, index=False)
    print(f"✅ Selesai! {len(df)} data diekstrak ke {OUTPUT_CSV_V2}")