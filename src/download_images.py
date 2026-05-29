from pathlib import Path
from io import BytesIO

import pandas as pd
import requests
from PIL import Image


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = PROJECT_ROOT / "images"

INPUT_CSV = DATA_DIR / "all_student_final_data.csv"
OUTPUT_CSV = DATA_DIR / "dataset_with_images.csv"

# Create required folders if they do not exist
DATA_DIR.mkdir(exist_ok=True)
IMAGES_DIR.mkdir(exist_ok=True)


def download_image(url, output_path):
    # Download one image from a URL and save it as a JPG file
    response = requests.get(
        url,
        timeout=15,
        headers={"User-Agent": "Mozilla/5.0"}
    )

    response.raise_for_status()

    image = Image.open(BytesIO(response.content)).convert("RGB")
    image.save(output_path, format="JPEG", quality=95)


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Input CSV file was not found: {INPUT_CSV}\n"
            "Make sure all_student_final_data.csv is inside the data folder."
        )

    df = pd.read_csv(INPUT_CSV)

    if "image_url" not in df.columns:
        raise ValueError("The CSV file must contain a column named 'image_url'.")

    valid_rows = []
    downloaded = 0
    skipped = 0
    failed = 0

    for idx, row in df.iterrows():
        url = str(row.get("image_url", "")).strip()

        if not url or url.lower() == "nan":
            failed += 1
            print(f"Missing image URL at row {idx}")
            continue

        img_name = f"img_{idx:06d}.jpg"
        img_path = IMAGES_DIR / img_name

        try:
            # Avoid downloading the same image again if it already exists
            if img_path.exists():
                skipped += 1
            else:
                download_image(url, img_path)
                downloaded += 1

            # Store the image path relative to the project root
            row["image_path"] = f"images/{img_name}"
            valid_rows.append(row)

        except Exception as error:
            failed += 1
            print(f"Failed to download image at row {idx}: {error}")

    df_out = pd.DataFrame(valid_rows)
    df_out.to_csv(OUTPUT_CSV, index=False)

    print("\nDone")
    print(f"Total rows: {len(df)}")
    print(f"Downloaded: {downloaded}")
    print(f"Skipped existing images: {skipped}")
    print(f"Failed: {failed}")
    print(f"Saved CSV: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()