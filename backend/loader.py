import os
import cv2
import numpy as np
import pandas as pd


# ==============================
# DIGITS DATASET LOADER
# ==============================
def load_digits_dataset(base_path, limit_per_class=50, img_size=(28, 28)):
    data = []
    labels = []

    for label_idx, folder in enumerate(os.listdir(base_path)):
        folder_path = os.path.join(base_path, folder)

        if not os.path.isdir(folder_path):
            continue

        count = 0

        for img_name in os.listdir(folder_path):
            if count >= limit_per_class:
                break

            img_path = os.path.join(folder_path, img_name)

            try:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                if img is None:
                    continue

                img = cv2.resize(img, img_size)
                img = img / 255.0
                img = img.flatten()

                data.append(img)
                labels.append(label_idx)
                count += 1

            except:
                continue

    return np.array(data), np.array(labels)


# ==============================
# SKIN DATASET (HAM10000) LOADER
# ==============================
def load_skin_dataset(base_path, limit=200, img_size=(28, 28)):
    """
    FAST VERSION:
    - Uses only first 'limit' rows
    - Avoids scanning full dataset
    """

    metadata_path = os.path.join(base_path, "HAM10000_metadata.csv")

    if not os.path.exists(metadata_path):
        raise Exception("HAM10000_metadata.csv not found")

    metadata = pd.read_csv(metadata_path)

    # 🔥 LIMIT DATA FOR SPEED
    metadata = metadata.head(limit)

    # Create label mapping
    unique_labels = metadata['dx'].unique()
    label_map = {label: idx for idx, label in enumerate(unique_labels)}

    data = []
    labels = []

    img_dir1 = os.path.join(base_path, "HAM10000_images_part_1")
    img_dir2 = os.path.join(base_path, "HAM10000_images_part_2")

    for _, row in metadata.iterrows():

        img_name = row['image_id'] + ".jpg"
        label = label_map[row['dx']]

        # Try part 1 first
        img_path = os.path.join(img_dir1, img_name)

        # If not found, try part 2
        if not os.path.exists(img_path):
            img_path = os.path.join(img_dir2, img_name)

        if not os.path.exists(img_path):
            continue

        try:
            img = cv2.imread(img_path)

            if img is None:
                continue

            img = cv2.resize(img, img_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = img / 255.0
            img = img.flatten()

            data.append(img)
            labels.append(label)

        except:
            continue

    return np.array(data), np.array(labels)