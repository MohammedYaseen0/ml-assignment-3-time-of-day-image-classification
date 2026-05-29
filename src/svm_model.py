from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "dataset_with_images.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

LABEL_COL = "time_of_day"
IMAGE_COL = "image_path"

IMG_SIZE = (64, 64)
USE_GRAYSCALE = True

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Maximum number of PCA components.
# The actual value is adjusted automatically based on the training data size.
PCA_NCOMP = 100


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
    # Load image, resize it, convert it to a feature vector, and normalize pixels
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
    # Convert valid images into flattened feature vectors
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

    # Keep only the main classes used in this task
    allowed_labels = {"Morning", "Afternoon", "Evening", "Night"}
    df = df[df[LABEL_COL].isin(allowed_labels)].copy()

    # Remove rows without image paths or labels
    df = df.dropna(subset=[IMAGE_COL, LABEL_COL]).copy()

    print("\nCleaned label counts:")
    print(df[LABEL_COL].value_counts())

    X, y, missing_images = prepare_features(df)

    print(f"\nLoaded features: {X.shape}")
    print(f"Missing or failed images: {missing_images}")

    # Encode class labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    print("\nClasses:")
    print(list(label_encoder.classes_))

    # Split data while keeping class proportions close to the original distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_encoded
    )

    # Standardization is important before PCA and SVM
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # PCA component count must not exceed the number of training samples or features
    n_components = min(PCA_NCOMP, X_train_scaled.shape[0] - 1, X_train_scaled.shape[1])

    if n_components < 1:
        raise RuntimeError("Not enough training samples to apply PCA.")

    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    print(f"\nPCA reduced dimensions: {X_train_pca.shape[1]}")

    # Hyperparameter tuning using four C values
    C_values = [0.1, 1, 10, 100]

    best_c = None
    best_accuracy = -1
    results_text = []

    for C in C_values:
        svm = SVC(
            kernel="rbf",
            C=C,
            gamma="scale",
            class_weight="balanced"
        )

        svm.fit(X_train_pca, y_train)
        y_pred = svm.predict(X_test_pca)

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
            f"SVM Model with RBF Kernel | C = {C}\n"
            f"Accuracy: {accuracy:.4f}\n\n"
            "Classification report:\n"
            f"{report}\n"
            "Confusion matrix (rows=true, columns=predicted):\n"
            f"{matrix}\n"
        )

        print("\n" + output)
        results_text.append(output)

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_c = C

    summary = (
        "=" * 60 + "\n"
        "Best SVM Configuration\n"
        f"C = {best_c}\n"
        f"Accuracy = {best_accuracy:.4f}\n"
    )

    print("\n" + summary)
    results_text.append(summary)

    results_path = OUTPUT_DIR / "svm_results.txt"

    with open(results_path, "w", encoding="utf-8") as file:
        file.write("\n".join(results_text))

    print(f"\nSVM results saved in: {results_path}")
    print("Done")


if __name__ == "__main__":
    main()