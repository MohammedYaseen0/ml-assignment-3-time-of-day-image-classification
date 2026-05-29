from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "dataset_with_images.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

LABEL_COL = "time_of_day"
IMAGE_COL = "image_path"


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


def show_sample_images(df, n_show=10):
    # Display a small random sample of images to check data quality
    samples = df.sample(min(n_show, len(df)), random_state=42)

    for i, (_, row) in enumerate(samples.iterrows(), start=1):
        img_path = Path(str(row[IMAGE_COL]))

        if not img_path.is_absolute():
            img_path = PROJECT_ROOT / img_path

        try:
            img = Image.open(img_path).convert("RGB")
        except FileNotFoundError:
            print(f"Image not found: {img_path}")
            continue
        except Exception as error:
            print(f"Could not open image {img_path}: {error}")
            continue

        plt.figure()
        plt.imshow(img)
        plt.title(f"{row[LABEL_COL]} ({i}/{min(n_show, len(df))})")
        plt.axis("off")
        plt.show(block=False)
        plt.pause(1)
        plt.close()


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

    # Clean target labels
    df[LABEL_COL] = clean_time_of_day(df[LABEL_COL])

    allowed_labels = {"Morning", "Afternoon", "Evening", "Night"}
    df = df[df[LABEL_COL].isin(allowed_labels)].copy()

    print("\nCleaned label counts:")
    print(df[LABEL_COL].value_counts())

    # Plot class distribution
    plt.figure(figsize=(8, 5))
    df[LABEL_COL].value_counts().plot(kind="bar")
    plt.title("Time of Day Class Distribution")
    plt.xlabel("Time of Day")
    plt.ylabel("Number of Images")
    plt.tight_layout()

    output_path = OUTPUT_DIR / "time_of_day_distribution.png"
    plt.savefig(output_path, dpi=300)
    plt.show()

    print(f"\nClass distribution plot saved in: {output_path}")

    # Show 10 sample images
    show_sample_images(df, n_show=10)


if __name__ == "__main__":
    main()