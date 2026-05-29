from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "dataset_with_images.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

LABEL_COL = "time_of_day"
IMAGE_COL = "image_path"

# Image feature settings for the KNN baseline
IMG_SIZE = (64, 64)
USE_GRAYSCALE = True

RANDOM_STATE = 42
TEST_SIZE = 0.20


def clean_time_of_day(series):
    # Normalize label text and merge similar labels
    series = (
        series.astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.lower()
    )

    series = series.replace({
        "daytime": "afternoon",
        "sunset": "evening",
    })

    return series.str.title()


def load_image_feature(image_path):
    # Load an image, resize it, convert it to a feature vector, and normalize pixels
    image_path = Path(str(image_path))

    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path

    if not image_path.exists():
        return None

    try:
        image = Image.open(image_path).convert("RGB")
        image = image.resize(IMG_SIZE)

        if USE_GRAYSCALE:
            image = image.convert("L")

        arr = np.array(image, dtype=np.float32) / 255.0
        return arr.flatten()

    except Exception:
        return None


def prepare_features(df):
    # Convert all valid images into flattened feature vectors
    X_list = []
    y_list = []
    missing_images = 0

    for _, row in df.iterrows():
        feature = load_image_feature(row[IMAGE_COL])

        if feature is None:
            missing_images += 1
            continue

        X_list.append(feature)
        y_list.append(row[LABEL_COL])

    if len(X_list) == 0:
        raise RuntimeError(
            "No images were loaded. Make sure you ran download_images.py first "
            "and that the images folder exists."
        )

    X = np.stack(X_list, axis=0)
    y = np.array(y_list)

    return X, y, missing_images


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset was not found: {DATA_PATH}\n"
            "Run this command first:\n"
            "python src/download_images.py"
        )

    df = pd.read_csv(DATA_PATH)

    if LABEL_COL not in df.columns:
        raise ValueError(f"Column '{LABEL_COL}' was not found in the dataset.")

    if IMAGE_COL not in df.columns:
        raise ValueError(
            f"Column '{IMAGE_COL}' was not found in the dataset. "
            "Run download_images.py first."
        )

    # Clean labels
    df[LABEL_COL] = clean_time_of_day(df[LABEL_COL])

    # Keep only the main classes used in this project
    allowed_labels = {"Morning", "Afternoon", "Evening", "Night"}
    df = df[df[LABEL_COL].isin(allowed_labels)].copy()

    # Remove rows without image paths or labels
    df = df.dropna(subset=[IMAGE_COL, LABEL_COL]).copy()

    print("\nCleaned label counts:")
    print(df[LABEL_COL].value_counts())

    X, y, missing_images = prepare_features(df)

    print(f"\nLoaded features: {X.shape}")
    print(f"Missing or failed images: {missing_images}")

    # Encode labels into numeric values
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    print("\nClasses:")
    print(list(label_encoder.classes_))

    # Split data while keeping class ratios close to the original distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_encoded
    )

    results_text = []

    # Required baseline models: k = 1 and k = 3
    for k in [1, 3]:
        knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
        knn.fit(X_train, y_train)

        y_pred = knn.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        report = classification_report(
            y_test,
            y_pred,
            target_names=label_encoder.classes_,
            digits=4,
            zero_division=0
        )

        matrix = confusion_matrix(y_test, y_pred)

        output = (
            "=" * 60 + "\n"
            f"KNN Baseline (k={k})\n"
            f"Accuracy: {accuracy:.4f}\n\n"
            "Classification report:\n"
            f"{report}\n"
            "Confusion matrix (rows=true, columns=predicted):\n"
            f"{matrix}\n"
        )

        print("\n" + output)
        results_text.append(output)

    results_path = OUTPUT_DIR / "knn_results.txt"

    with open(results_path, "w", encoding="utf-8") as file:
        file.write("\n".join(results_text))

    print(f"\nKNN results saved in: {results_path}")
    print("Done")


if __name__ == "__main__":
    main()