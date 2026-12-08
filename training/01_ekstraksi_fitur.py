import os
import sys
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import pillow_heif

pillow_heif.register_heif_opener()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from features import extract_features_from_rgb

# Sesuaikan path folder gambar mentah jika disimpan di lokal laptop
RAW_IMAGE_DIR = os.path.join(BASE_DIR, 'dataset', 'raw_images')
OUTPUT_CSV_V2 = os.path.join(BASE_DIR, 'dataset', 'ekstraksi_fitur_sepatu_v2.csv')

valid_extensions = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.heic', '.heif')


def extract_rich_features(image_path):
    with Image.open(image_path) as img:
        rgb_img = ImageOps.exif_transpose(img).convert('RGB')
        rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
    return extract_features_from_rgb(rgb_arr)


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
